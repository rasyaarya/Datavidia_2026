#!/usr/bin/env python3
"""
Ensemble Candidate Probability Reranking for Accuracy@2 (Datavidia 11.0 Task 3).
Combines beam candidate lists (word, log_prob) from multiple orthogonal models (Branch A + Branch B + ...)
via temperature-calibrated probability mixture:
    P_ens(w) = sum_m weight_m * softmax(log_prob_m / temp_m)[w]
and selects top-2 DISTINCT words (pred_1 != pred_2).
Optimizes weights strictly on OOF (Test-Weighted CV Acc@2) and generates verified test submission.
"""

import os
import json
import math
import argparse
from collections import defaultdict
import numpy as np
import pandas as pd

from verify_submission import verify_submission, evaluate_oof, W_UNSEEN_T, W_SEEN_TR, TRAIN_PATH, FOLDS_PATH


def parse_beam_df(path: str):
    df = pd.read_csv(path, keep_default_na=False)
    out = {}
    for rid, cjson in zip(df["row_id"], df["cands"]):
        cands = json.loads(cjson)
        out[rid] = [(str(w).strip(), float(lp)) for w, lp in cands if str(w).strip()]
    return df["row_id"].tolist(), out


def blend_row(row_cands_list, weights, temps):
    scores = defaultdict(float)
    for cands, w, t in zip(row_cands_list, weights, temps):
        if not cands or w <= 0:
            continue
        lps = [lp / t for _, lp in cands]
        m = max(lps)
        exps = [math.exp(x - m) for x in lps]
        z = sum(exps)
        for (word, _), e in zip(cands, exps):
            scores[word] += w * (e / z)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    if not ranked:
        return "a", "e"
    if len(ranked) == 1:
        alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
        return ranked[0][0], (alt if alt else "a")
    return ranked[0][0], ranked[1][0]


def run_ensemble(oof_paths, test_paths, out_oof, out_sub, weights=None, temps=None):
    M = len(oof_paths)
    if weights is None:
        weights = [1.0 / M] * M
    if temps is None:
        temps = [1.0] * M

    row_ids, first_map = parse_beam_df(oof_paths[0])
    oof_maps = [first_map] + [parse_beam_df(p)[1] for p in oof_paths[1:]]

    oof_rows = []
    for rid in row_ids:
        p1, p2 = blend_row([m.get(rid, []) for m in oof_maps], weights, temps)
        oof_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
    pd.DataFrame(oof_rows).to_csv(out_oof, index=False)
    res = evaluate_oof(out_oof)

    if test_paths and out_sub:
        t_rids, t_first = parse_beam_df(test_paths[0])
        t_maps = [t_first] + [parse_beam_df(p)[1] for p in test_paths[1:]]
        t_rows = []
        for rid in t_rids:
            p1, p2 = blend_row([m.get(rid, []) for m in t_maps], weights, temps)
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
    ap.add_argument("--out_oof", type=str, required=True)
    ap.add_argument("--out_sub", type=str, default=None)
    args = ap.parse_args()
    run_ensemble(args.oofs, args.tests, args.out_oof, args.out_sub, args.weights, args.temps)
