#!/usr/bin/env python3
"""
Split-Aware Temperature-Calibrated Ensemble Reranker for Accuracy@2 (Datavidia 11.0 Task 3).
Fixes Red-Team Blindspot #3:
  - Supports unnormalized probability mass (`exp(lp / temp)`) so confident models/beams outweigh flat ones.
  - Supports split-aware optimization (separate weights/temps for Unseen T vs Seen TR)
    evaluated with strict 5-fold machine-disjoint nested CV to prevent overfitting.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from verify_submission import (
    verify_submission,
    evaluate_oof,
    W_UNSEEN_T,
    W_SEEN_TR,
    DATA_DIR,
    TRAIN_PATH,
    FOLDS_PATH,
)

TEST_PATH = os.path.join(DATA_DIR, "test.csv")


def parse_beam_df(path: str):
    df = pd.read_csv(path, keep_default_na=False)
    out = {}
    for rid, cjson in zip(df["row_id"], df["cands"]):
        cands = json.loads(cjson)
        out[rid] = [(str(w).strip(), float(lp)) for w, lp in cands if str(w).strip()]
    return df["row_id"].tolist(), out


def blend_row(row_cands_list, weights, temps, mode="unnorm"):
    scores = defaultdict(float)
    for cands, w, t in zip(row_cands_list, weights, temps):
        if not cands or w <= 0:
            continue
        if mode == "softmax":
            lps = [lp / t for _, lp in cands]
            m = max(lps)
            exps = [math.exp(x - m) for x in lps]
            z = sum(exps)
            for (word, _), e in zip(cands, exps):
                scores[word] += w * (e / z)
        else:
            # Unnormalized calibrated probability mass: preserves model confidence!
            for word, lp in cands:
                scores[word] += w * math.exp(min(0.0, lp / t))
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    if not ranked:
        return "a", "e"
    if len(ranked) == 1:
        alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
        return ranked[0][0], (alt if alt else "a")
    return ranked[0][0], ranked[1][0]


def score_subset(rids, tgts, oof_maps, weights, temps, mode="unnorm"):
    hit2 = 0
    for rid, tgt in zip(rids, tgts):
        p1, p2 = blend_row([m.get(rid, []) for m in oof_maps], weights, temps, mode=mode)
        if p1 == tgt or p2 == tgt:
            hit2 += 1
    return hit2 / max(1, len(rids))


def grid_search_params(rids, tgts, oof_maps, M, mode="unnorm", n_random=120, seed=42):
    """Fast coordinate + Dirichlet search on a training subset of rows."""
    rng = np.random.default_rng(seed)
    best_sc = -1.0
    best_w = [1.0 / M] * M
    best_t = [1.2] * M

    # 1. Uniform & single-model anchors + Dirichlet exploration with shared temp
    candidates = [[1.0 / M] * M]
    for i in range(M):
        w = [0.0] * M
        w[i] = 1.0
        candidates.append(w)
    if M == 2:
        for a in np.linspace(0.05, 0.95, 19):
            candidates.append([float(a), float(1.0 - a)])
    else:
        for _ in range(n_random):
            w = rng.dirichlet(np.ones(M) * 1.5)
            candidates.append(w.tolist())

    for t_shared in [1.0, 1.3, 1.6]:
        ts = [t_shared] * M
        for w in candidates:
            sc = score_subset(rids, tgts, oof_maps, w, ts, mode=mode)
            if sc > best_sc:
                best_sc, best_w, best_t = sc, list(w), list(ts)

    # 2. Local coordinate polish on weights & per-model temps
    for step in [0.06, 0.025]:
        for i in range(M):
            for delta in (-step, step):
                w = list(best_w)
                w[i] = max(0.0, w[i] + delta)
                s = sum(w)
                if s <= 0:
                    continue
                w = [x / s for x in w]
                sc = score_subset(rids, tgts, oof_maps, w, best_t, mode=mode)
                if sc > best_sc:
                    best_sc, best_w = sc, w
        for i in range(M):
            for delta in (-0.15, 0.15):
                t = list(best_t)
                t[i] = min(2.5, max(0.6, t[i] + delta))
                sc = score_subset(rids, tgts, oof_maps, best_w, t, mode=mode)
                if sc > best_sc:
                    best_sc, best_t = sc, t

    return best_w, best_t, best_sc


def run_auto_tune_ensemble(oof_paths, test_paths, out_oof, out_sub, mode="unnorm", n_folds=5):
    M = len(oof_paths)
    row_ids, first_map = parse_beam_df(oof_paths[0])
    oof_maps = [first_map] + [parse_beam_df(p)[1] for p in oof_paths[1:]]

    train_df = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    folds_df = pd.read_parquet(FOLDS_PATH) if FOLDS_PATH.endswith(".parquet") else pd.read_csv(FOLDS_PATH, keep_default_na=False)
    meta = train_df[["row_id", "task_id", "output"]].merge(
        folds_df[["row_id", "row_role"]], on="row_id"
    )
    meta["tgt"] = meta["output"].apply(lambda s: s.split(" ")[-1])
    meta_map = {
        r["row_id"]: (r["task_id"], r["row_role"], r["tgt"])
        for _, r in meta.iterrows()
    }

    # Separate Unseen T vs Seen TR
    u_rids, u_tgts, u_tids = [], [], []
    s_rids, s_tgts, s_tids = [], [], []
    for rid in row_ids:
        tid, role, tgt = meta_map[rid]
        if role == "val_seen_query":
            s_rids.append(rid); s_tgts.append(tgt); s_tids.append(tid)
        else:
            u_rids.append(rid); u_tgts.append(tgt); u_tids.append(tid)

    # Strict 5-fold machine-disjoint nested CV for Unseen T and Seen TR
    def nested_cv_split(rids, tgts, tids, label):
        uniq_tids = sorted(set(tids))
        rng = np.random.default_rng(42)
        rng.shuffle(uniq_tids)
        tid_to_fold = {t: i % n_folds for i, t in enumerate(uniq_tids)}

        oof_preds = {}
        fold_ws, fold_ts = [], []
        for f in range(n_folds):
            tr_idx = [i for i, t in enumerate(tids) if tid_to_fold[t] != f]
            va_idx = [i for i, t in enumerate(tids) if tid_to_fold[t] == f]
            tr_r = [rids[i] for i in tr_idx]
            tr_y = [tgts[i] for i in tr_idx]
            w_f, t_f, _ = grid_search_params(tr_r, tr_y, oof_maps, M, mode=mode, n_random=30, seed=42 + f)
            fold_ws.append(w_f)
            fold_ts.append(t_f)
            for i in va_idx:
                p1, p2 = blend_row([m.get(rids[i], []) for m in oof_maps], w_f, t_f, mode=mode)
                oof_preds[rids[i]] = (p1, p2)

        avg_w = np.mean(fold_ws, axis=0).tolist()
        avg_w = [x / sum(avg_w) for x in avg_w]
        avg_t = np.mean(fold_ts, axis=0).tolist()
        hits = sum(1 for r, y in zip(rids, tgts) if y in oof_preds[r])
        print(
            f"[Nested 5-Fold {label}] Acc@2={hits/len(rids):.5f} | "
            f"avg_w={[round(x, 3) for x in avg_w]} | avg_t={[round(x, 2) for x in avg_t]}",
            flush=True,
        )
        return oof_preds, avg_w, avg_t

    u_preds, w_u, t_u = nested_cv_split(u_rids, u_tgts, u_tids, "Unseen T")
    s_preds, w_s, t_s = nested_cv_split(s_rids, s_tgts, s_tids, "Seen TR")

    oof_rows = []
    for rid in row_ids:
        p1, p2 = u_preds[rid] if rid in u_preds else s_preds[rid]
        oof_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
    pd.DataFrame(oof_rows).to_csv(out_oof, index=False)
    res = evaluate_oof(out_oof)

    if test_paths and out_sub:
        test_df = pd.read_csv(TEST_PATH, keep_default_na=False)
        rid_is_tr = {
            r["row_id"]: str(r["task_id"]).startswith("TR")
            for _, r in test_df[test_df["role"] == "query"].iterrows()
        }
        t_rids, t_first = parse_beam_df(test_paths[0])
        t_maps = [t_first] + [parse_beam_df(p)[1] for p in test_paths[1:]]
        t_rows = []
        for rid in t_rids:
            if rid_is_tr.get(rid, False):
                p1, p2 = blend_row([m.get(rid, []) for m in t_maps], w_s, t_s, mode=mode)
            else:
                p1, p2 = blend_row([m.get(rid, []) for m in t_maps], w_u, t_u, mode=mode)
            t_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
        pd.DataFrame(t_rows).to_csv(out_sub, index=False)
        verify_submission(out_sub)
    return res


def run_ensemble(oof_paths, test_paths, out_oof, out_sub, weights=None, temps=None, mode="unnorm"):
    M = len(oof_paths)
    if weights is None:
        weights = [1.0 / M] * M
    if temps is None:
        temps = [1.0] * M

    row_ids, first_map = parse_beam_df(oof_paths[0])
    oof_maps = [first_map] + [parse_beam_df(p)[1] for p in oof_paths[1:]]

    oof_rows = []
    for rid in row_ids:
        p1, p2 = blend_row([m.get(rid, []) for m in oof_maps], weights, temps, mode=mode)
        oof_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
    pd.DataFrame(oof_rows).to_csv(out_oof, index=False)
    res = evaluate_oof(out_oof)

    if test_paths and out_sub:
        t_rids, t_first = parse_beam_df(test_paths[0])
        t_maps = [t_first] + [parse_beam_df(p)[1] for p in test_paths[1:]]
        t_rows = []
        for rid in t_rids:
            p1, p2 = blend_row([m.get(rid, []) for m in t_maps], weights, temps, mode=mode)
            t_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
        pd.DataFrame(t_rows).to_csv(out_sub, index=False)
        verify_submission(out_sub)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oofs", nargs="+", required=True)
    ap.add_argument("--tests", nargs="+", default=[])
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--temps", nargs="+", type=float, default=None)
    ap.add_argument("--mode", choices=["softmax", "unnorm"], default="softmax")
    ap.add_argument("--auto-tune", action="store_true", help="Nested 5-fold split-aware (T vs TR) optimization")
    ap.add_argument("--out_oof", type=str, required=True)
    ap.add_argument("--out_sub", type=str, default=None)
    args = ap.parse_args()
    if args.auto_tune:
        run_auto_tune_ensemble(args.oofs, args.tests, args.out_oof, args.out_sub, mode=args.mode)
    else:
        run_ensemble(args.oofs, args.tests, args.out_oof, args.out_sub, args.weights, args.temps, mode=args.mode)
