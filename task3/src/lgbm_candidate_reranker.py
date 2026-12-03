#!/usr/bin/env python3
"""
100% Legal FAQ #18 Multi-Family GBDT Candidate Reranker v3 (ZERO Decoder, ZERO GPU!)
Blends 4 diverse GBDT families on strict 5-fold machine-disjoint CV (folds_seed42.parquet):
  1. LightGBM Binary Classifier (leaf-wise logloss)
  2. LightGBM LambdaRank (directly optimizes Top-2 NDCG ranking)
  3. CatBoost Binary Classifier (symmetric oblivious trees)
  4. XGBoost Binary Classifier (depth-wise regularized hist trees)

Upgrades in v3:
  - Conditional State-Trigger Support Profile (100% automated FAQ #18):
    computes empirical support distributions (len_diff, end1, start1, first-char shift)
    CONDITIONED on the exact state of the query word:
      (pos % 3, pos % 4, len(in_last) % 2, first_char_is_vowel, prev_word_last_is_vowel)
  - Scale-invariant per-query z-score blending across all 4 GBDT families
  - Unclipped TTA mass + Reciprocal Rank Fusion + query-group relative diffs + Top-16 union
"""

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

SEED = 42
W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0
VOWELS = frozenset("aeiou")


def edit_dist_norm(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    dp = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i]
        for j, cb in enumerate(b, 1):
            ndp.append(min(dp[j] + 1, ndp[-1] + 1, dp[j - 1] + (ca != cb)))
        dp = ndp
    return 1.0 - dp[-1] / float(max(la, lb))


def char_rep_rate(w: str) -> float:
    if len(w) <= 1:
        return 0.0
    return sum(1 for i in range(1, len(w)) if w[i] == w[i - 1]) / float(len(w) - 1)


def word_state_keys(idx: int, a: str, prev_a: str):
    return (
        ("p3", idx % 3),
        ("p4", idx % 4),
        ("lp", len(a) % 2),
        ("fv", 1 if (a and a[0] in VOWELS) else 0),
        ("pv", (1 if (prev_a and prev_a[-1] in VOWELS) else 0) if idx > 0 else 2),
    )


def build_support_profile(sup_pairs):
    """Extract 100% legal FAQ #18 machine profile + conditional state profiles from support pairs."""
    ldiffs = Counter()
    ldiffs_pos0 = Counter()
    ldiffs_last = Counter()
    ldiffs_mod2 = [Counter(), Counter()]
    tot_mod2 = [0, 0]
    end1, end2, start1, start2 = Counter(), Counter(), Counter(), Counter()
    out_chars = Counter()
    out_bigrams = Counter()
    out_words = set()
    shifts_fwd = Counter()
    shifts_end = Counter()
    shifts_rev = Counter()

    # Conditional state-trigger counters (FAQ #18)
    cond_tot = Counter()
    cond_ld = defaultdict(Counter)
    cond_e1 = defaultdict(Counter)
    cond_s1 = defaultdict(Counter)
    cond_sh0 = defaultdict(Counter)

    tot_words = 0
    tot_pos0 = 0
    tot_last = 0
    tot_fwd = 0
    tot_end = 0
    tot_rev = 0
    copy_fwd_sum = 0.0
    copy_rev_sum = 0.0
    exact_copy_cnt = 0
    v_ratios = []
    io_eds = []
    rep_rates = []
    ld_list = []

    for sin, sout in sup_pairs:
        wi, wo = sin.split(" "), sout.split(" ")
        n_w = min(len(wi), len(wo))
        for idx in range(n_w):
            a, b = wi[idx], wo[idx]
            prev_a = wi[idx - 1] if idx > 0 else ""
            tot_words += 1
            ld = len(b) - len(a)
            ldiffs[ld] += 1
            ld_list.append(ld)
            ldiffs_mod2[idx % 2][ld] += 1
            tot_mod2[idx % 2] += 1
            if idx == 0:
                tot_pos0 += 1
                ldiffs_pos0[ld] += 1
            if idx == n_w - 1:
                tot_last += 1
                ldiffs_last[ld] += 1
            out_words.add(b)
            if a == b:
                exact_copy_cnt += 1
            if len(b) >= 1:
                end1[b[-1]] += 1
                start1[b[0]] += 1
            if len(b) >= 2:
                end2[b[-2:]] += 1
                start2[b[:2]] += 1
                for j in range(len(b) - 1):
                    out_bigrams[b[j:j + 2]] += 1
            for c in b:
                out_chars[c] += 1
            v_ratios.append(sum(c in VOWELS for c in b) / max(1, len(b)))
            io_eds.append(edit_dist_norm(a, b))
            rep_rates.append(char_rep_rate(b))

            sh0 = (ord(b[0]) - ord(a[0])) % 26 if (a and b) else -1
            for sk in word_state_keys(idx, a, prev_a):
                cond_tot[sk] += 1
                cond_ld[sk][ld] += 1
                if b:
                    cond_e1[sk][b[-1]] += 1
                    cond_s1[sk][b[0]] += 1
                if sh0 >= 0:
                    cond_sh0[sk][sh0] += 1

            Lmin = min(len(a), len(b))
            if Lmin > 0:
                cf = cr = 0
                for j in range(Lmin):
                    shifts_fwd[(ord(b[j]) - ord(a[j])) % 26] += 1
                    tot_fwd += 1
                    if b[j] == a[j]:
                        cf += 1
                    shifts_end[(ord(b[len(b) - 1 - j]) - ord(a[len(a) - 1 - j])) % 26] += 1
                    tot_end += 1
                    shifts_rev[(ord(b[j]) - ord(a[len(a) - 1 - j])) % 26] += 1
                    tot_rev += 1
                    if b[j] == a[len(a) - 1 - j]:
                        cr += 1
                copy_fwd_sum += cf / Lmin
                copy_rev_sum += cr / Lmin

    return {
        "tot_words": max(1, tot_words),
        "tot_pos0": max(1, tot_pos0),
        "tot_last": max(1, tot_last),
        "tot_mod2": [max(1, tot_mod2[0]), max(1, tot_mod2[1])],
        "ldiffs": ldiffs,
        "ldiffs_pos0": ldiffs_pos0,
        "ldiffs_last": ldiffs_last,
        "ldiffs_mod2": ldiffs_mod2,
        "ld_mean": float(np.mean(ld_list)) if ld_list else 0.0,
        "ld_std": float(np.std(ld_list)) if ld_list else 1.0,
        "end1": end1, "end2": end2, "start1": start1, "start2": start2,
        "out_chars": out_chars,
        "out_bigrams": out_bigrams,
        "out_words": out_words,
        "shifts_fwd": shifts_fwd, "tot_fwd": max(1, tot_fwd),
        "shifts_end": shifts_end, "tot_end": max(1, tot_end),
        "shifts_rev": shifts_rev, "tot_rev": max(1, tot_rev),
        "copy_fwd_rate": copy_fwd_sum / max(1, tot_words),
        "copy_rev_rate": copy_rev_sum / max(1, tot_words),
        "exact_copy_rate": exact_copy_cnt / max(1, tot_words),
        "v_ratio_mean": float(np.mean(v_ratios)) if v_ratios else 0.4,
        "io_ed_mean": float(np.mean(io_eds)) if io_eds else 0.5,
        "rep_rate_mean": float(np.mean(rep_rates)) if rep_rates else 0.05,
        "cond_tot": cond_tot,
        "cond_ld": cond_ld,
        "cond_e1": cond_e1,
        "cond_s1": cond_s1,
        "cond_sh0": cond_sh0,
    }


def extract_rows_and_features(items, model_cand_maps, n_models, max_cands=16):
    X_rows = []
    y_rows = []
    groups = []
    meta = []

    for rid, tid, q_in, prof, tgt, is_tr in items:
        wi = q_in.split(" ")
        nw = len(wi)
        in_last = wi[-1]
        prev_in = wi[-2] if nw >= 2 else ""
        in_len = len(in_last)
        pos_mod2 = (nw - 1) % 2
        q_state_keys = word_state_keys(nw - 1, in_last, prev_in)

        per_m_prob = []
        per_m_unnorm = []
        per_m_lp = []
        per_m_rank = []
        per_m_ent = []
        per_m_margin = []
        union_words = {}

        for m_i in range(n_models):
            cands = model_cand_maps[m_i].get(rid, [])
            if not cands:
                per_m_prob.append({})
                per_m_unnorm.append({})
                per_m_lp.append({})
                per_m_rank.append({})
                per_m_ent.append(2.0)
                per_m_margin.append(0.0)
                continue
            mx = max(sc for _, sc in cands)
            exps = [(w, math.exp(max(-20.0, sc - mx))) for w, sc in cands]
            z = sum(e for _, e in exps) + 1e-12
            pmap, umap, lpmap, rmap = {}, {}, {}, {}
            probs_sorted = []
            for rank_idx, ((w, sc), (_, e)) in enumerate(zip(cands, exps)):
                p = e / z
                u = math.exp(min(5.0, max(-20.0, sc)))
                pmap[w] = p
                umap[w] = u
                lpmap[w] = sc
                rmap[w] = rank_idx
                probs_sorted.append(p)
                union_words[w] = union_words.get(w, 0.0) + p + 0.15 * u
            ent = -sum(p * math.log(max(p, 1e-12)) for p in probs_sorted)
            marg = probs_sorted[0] - (probs_sorted[1] if len(probs_sorted) > 1 else 0.0)
            per_m_prob.append(pmap)
            per_m_unnorm.append(umap)
            per_m_lp.append(lpmap)
            per_m_rank.append(rmap)
            per_m_ent.append(ent)
            per_m_margin.append(marg)

        cand_list = [w for w, _ in sorted(union_words.items(), key=lambda x: -x[1])[:max_cands]]
        if not cand_list:
            cand_list = ["a", "e"]

        cand_w_prob = [union_words.get(w, 0.0) for w in cand_list]
        z_mbr = sum(cand_w_prob) + 1e-12
        cand_w_prob = [p / z_mbr for p in cand_w_prob]

        q_feats = []
        q_mean_p = []
        q_sum_u = []
        q_mean_lp = []
        q_mbr = []

        for w in cand_list:
            lw = len(w)
            ld = lw - in_len

            m_probs, m_unnorms, m_lps, m_ranks = [], [], [], []
            n_agree = 0
            rrf = 0.0
            f = []
            for m_i in range(n_models):
                p = per_m_prob[m_i].get(w, 0.0)
                u = per_m_unnorm[m_i].get(w, 0.0)
                lp = per_m_lp[m_i].get(w, -15.0)
                rk = per_m_rank[m_i].get(w, max_cands)
                if p > 0.0:
                    n_agree += 1
                    rrf += 1.0 / (2.0 + rk)
                m_probs.append(p)
                m_unnorms.append(u)
                m_lps.append(lp)
                m_ranks.append(rk)
                f.extend([p, u, lp, rk / float(max_cands), per_m_ent[m_i], per_m_margin[m_i]])

            mean_p = float(np.mean(m_probs))
            sum_u = float(np.sum(m_unnorms))
            mean_lp = float(np.mean(m_lps))

            f.extend([
                float(n_agree),
                rrf,
                mean_p,
                float(np.max(m_probs)),
                float(np.min(m_probs)),
                float(np.std(m_probs)),
                sum_u,
                float(np.max(m_unnorms)),
                mean_lp,
                float(np.max(m_lps)),
                float(min(m_ranks)),
                float(nw),
                1.0 if nw == 1 else 0.0,
                float(is_tr),
                float(in_len),
                float(lw),
                float(ld),
                (ld - prof["ld_mean"]) / (prof["ld_std"] + 0.1),
            ])

            # 2. Global Support Length-Diff Consistency
            ld_freq = prof["ldiffs"].get(ld, 0) / prof["tot_words"]
            ld_pos0_freq = prof["ldiffs_pos0"].get(ld, 0) / prof["tot_pos0"]
            ld_last_freq = prof["ldiffs_last"].get(ld, 0) / prof["tot_last"]
            ld_mod2_freq = prof["ldiffs_mod2"][pos_mod2].get(ld, 0) / prof["tot_mod2"][pos_mod2]
            ld_seen = 1.0 if ld in prof["ldiffs"] else 0.0
            f.extend([ld_freq, ld_pos0_freq, ld_last_freq, ld_mod2_freq, ld_seen])

            # 3. Prefix/Suffix, Alphabet, Bigram & Repetition Consistency
            e1 = prof["end1"].get(w[-1], 0) / prof["tot_words"] if lw >= 1 else 0.0
            e2 = prof["end2"].get(w[-2:], 0) / prof["tot_words"] if lw >= 2 else 0.0
            s1 = prof["start1"].get(w[0], 0) / prof["tot_words"] if lw >= 1 else 0.0
            s2 = prof["start2"].get(w[:2], 0) / prof["tot_words"] if lw >= 2 else 0.0
            unseen_ch = sum(1 for c in w if c not in prof["out_chars"]) / max(1, lw)
            bg_seen = (sum(1 for j in range(lw - 1) if w[j:j + 2] in prof["out_bigrams"]) / float(lw - 1)) if lw >= 2 else 0.0
            vr = sum(c in VOWELS for c in w) / max(1, lw)
            vr_diff = abs(vr - prof["v_ratio_mean"])
            rep_diff = abs(char_rep_rate(w) - prof["rep_rate_mean"])
            in_sup_vocab = 1.0 if w in prof["out_words"] else 0.0
            exact_copy = 1.0 if w == in_last else 0.0
            exact_copy_match = abs(exact_copy - prof["exact_copy_rate"])
            io_ed = edit_dist_norm(in_last, w)
            io_ed_diff = abs(io_ed - prof["io_ed_mean"])
            f.extend([
                e1, e2, s1, s2, unseen_ch, bg_seen, vr, vr_diff, rep_diff,
                in_sup_vocab, exact_copy, exact_copy_match, io_ed, io_ed_diff,
            ])

            # 4. Aligned Shift (Forward, End-Aligned, Reverse) & Copy Consistency
            Lmin = min(in_len, lw)
            if Lmin > 0:
                sf_score = sum(prof["shifts_fwd"].get((ord(w[j]) - ord(in_last[j])) % 26, 0) / prof["tot_fwd"] for j in range(Lmin)) / Lmin
                se_score = sum(prof["shifts_end"].get((ord(w[lw - 1 - j]) - ord(in_last[in_len - 1 - j])) % 26, 0) / prof["tot_end"] for j in range(Lmin)) / Lmin
                sr_score = sum(prof["shifts_rev"].get((ord(w[j]) - ord(in_last[in_len - 1 - j])) % 26, 0) / prof["tot_rev"] for j in range(Lmin)) / Lmin
                cf = sum(1 for j in range(Lmin) if w[j] == in_last[j]) / Lmin
                cr = sum(1 for j in range(Lmin) if w[j] == in_last[in_len - 1 - j]) / Lmin
            else:
                sf_score = se_score = sr_score = cf = cr = 0.0
            f.extend([sf_score, se_score, sr_score, abs(cf - prof["copy_fwd_rate"]), abs(cr - prof["copy_rev_rate"])])

            # 5. Conditional State-Trigger Support Consistency (20 features, 100% FAQ #18)
            sh0 = (ord(w[0]) - ord(in_last[0])) % 26 if (in_last and w) else -1
            for sk in q_state_keys:
                ct = prof["cond_tot"].get(sk, 0)
                if ct > 0:
                    inv_ct = 1.0 / float(ct)
                    c_ld = prof["cond_ld"][sk].get(ld, 0) * inv_ct
                    c_e1 = prof["cond_e1"][sk].get(w[-1], 0) * inv_ct if lw >= 1 else 0.0
                    c_s1 = prof["cond_s1"][sk].get(w[0], 0) * inv_ct if lw >= 1 else 0.0
                    c_sh = prof["cond_sh0"][sk].get(sh0, 0) * inv_ct if sh0 >= 0 else 0.0
                else:
                    c_ld = c_e1 = c_s1 = c_sh = -0.1
                f.extend([c_ld, c_e1, c_s1, c_sh])

            # 6. Minimum Bayes Risk (MBR) Consensus Similarity
            mbr_sim = sum(cand_w_prob[cj] * edit_dist_norm(w, w2) for cj, w2 in enumerate(cand_list))
            f.append(mbr_sim)

            q_feats.append(f)
            q_mean_p.append(mean_p)
            q_sum_u.append(sum_u)
            q_mean_lp.append(mean_lp)
            q_mbr.append(mbr_sim)

        max_mp = max(q_mean_p)
        max_su = max(q_sum_u)
        max_mlp = max(q_mean_lp)
        max_mbr = max(q_mbr)
        groups.append(len(cand_list))
        for ci, (w, f) in enumerate(zip(cand_list, q_feats)):
            f.extend([
                q_mean_p[ci] - max_mp,
                q_sum_u[ci] - max_su,
                q_mean_lp[ci] - max_mlp,
                q_mbr[ci] - max_mbr,
                float(ci) / float(max(1, len(cand_list))),
            ])
            X_rows.append(f)
            y_rows.append(1 if (tgt and w == tgt) else 0)
            meta.append((rid, w, tgt, is_tr))

    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32), groups, meta


def per_query_zscore(scores, groups):
    out = np.zeros_like(scores, dtype=np.float64)
    ptr = 0
    for g in groups:
        sl = slice(ptr, ptr + g)
        s = scores[sl]
        out[sl] = (s - np.mean(s)) / (np.std(s) + 1e-6)
        ptr += g
    return out


def logit_clip(p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def eval_scores(scores, groups, meta):
    u_h1 = u_h2 = u_tot = 0
    s_h1 = s_h2 = s_tot = 0
    ptr = 0
    for g in groups:
        sl = slice(ptr, ptr + g)
        order = np.argsort(-scores[sl])
        _, p1, tgt, is_tr = meta[ptr + order[0]]
        p2 = meta[ptr + order[1]][1] if g > 1 else p1 + "a"
        if is_tr == 0:
            u_tot += 1
            if p1 == tgt:
                u_h1 += 1
            if p1 == tgt or p2 == tgt:
                u_h2 += 1
        else:
            s_tot += 1
            if p1 == tgt:
                s_h1 += 1
            if p1 == tgt or p2 == tgt:
                s_h2 += 1
        ptr += g
    u1, u2 = u_h1 / max(1, u_tot), u_h2 / max(1, u_tot)
    s1, s2 = s_h1 / max(1, s_tot), s_h2 / max(1, s_tot)
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    return tw2, tw1, u2, u1, s2, s1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oofs", nargs="+", required=True)
    parser.add_argument("--tests", nargs="*", default=[])
    parser.add_argument("--out_sub", type=str, default="")
    parser.add_argument("--out_oof", type=str, default="")
    parser.add_argument("--max_cands", type=int, default=16)
    parser.add_argument("--no_catboost", action="store_true")
    parser.add_argument("--no_xgb", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
    train = pd.read_csv(os.path.join(base_dir, "train.csv"), keep_default_na=False)
    test = pd.read_csv(os.path.join(base_dir, "test.csv"), keep_default_na=False)
    folds = pd.read_parquet(os.path.join(base_dir, "folds_seed42.parquet"))
    sub_sample = pd.read_csv(os.path.join(base_dir, "sample_submission.csv"), keep_default_na=False)

    m = train.merge(folds[["row_id", "row_role"]], on="row_id")

    vu_sup = defaultdict(list)
    for tid, inp, out in zip(
        m.loc[m["row_role"] == "val_support", "task_id"],
        m.loc[m["row_role"] == "val_support", "input"],
        m.loc[m["row_role"] == "val_support", "output"],
    ):
        vu_sup[tid].append((inp, out))
    vu_prof = {tid: build_support_profile(pairs) for tid, pairs in vu_sup.items()}

    vs_sup = defaultdict(list)
    for tid, inp, out in zip(
        m.loc[m["row_role"] == "train_and_val_seen_support", "task_id"],
        m.loc[m["row_role"] == "train_and_val_seen_support", "input"],
        m.loc[m["row_role"] == "train_and_val_seen_support", "output"],
    ):
        vs_sup[tid].append((inp, out))
    vs_prof = {tid: build_support_profile(pairs) for tid, pairs in vs_sup.items()}

    val_items = []
    for _, r in m[m["row_role"] == "val_query"].iterrows():
        val_items.append((r["row_id"], r["task_id"], r["input"], vu_prof[r["task_id"]], r["output"].split(" ")[-1], 0))
    for _, r in m[m["row_role"] == "val_seen_query"].iterrows():
        val_items.append((r["row_id"], r["task_id"], r["input"], vs_prof[r["task_id"]], r["output"].split(" ")[-1], 1))

    oof_maps = []
    for p in args.oofs:
        df = pd.read_csv(p, keep_default_na=False)
        oof_maps.append({rid: json.loads(c) for rid, c in zip(df["row_id"], df["cands"])})

    print(f"Extracting FAQ #18 v3 features for {len(val_items)} val queries across {len(oof_maps)} models...", flush=True)
    X_val, y_val, grp_val, meta_val = extract_rows_and_features(val_items, oof_maps, len(oof_maps), max_cands=args.max_cands)
    print(f"Built X_val={X_val.shape} in {time.time()-t0:.1f}s", flush=True)

    unique_tids = sorted({x[1] for x in val_items})
    rng = np.random.RandomState(SEED)
    rng.shuffle(unique_tids)
    tid2fold = {t: i % 5 for i, t in enumerate(unique_tids)}

    q_folds = np.asarray([tid2fold[item[1]] for item in val_items])
    row_folds = np.repeat(q_folds, grp_val)
    grp_arr = np.asarray(grp_val)

    oof_lgb_bin = np.zeros(len(X_val), dtype=np.float64)
    oof_lgb_rnk = np.zeros(len(X_val), dtype=np.float64)
    oof_cat_bin = np.zeros(len(X_val), dtype=np.float64)
    oof_xgb_bin = np.zeros(len(X_val), dtype=np.float64)
    use_cat = HAS_CATBOOST and (not args.no_catboost)
    use_xgb = HAS_XGB and (not args.no_xgb)

    lgb_bins, lgb_rnks, cat_bins, xgb_bins = [], [], [], []
    for f_idx in range(5):
        tr_m = row_folds != f_idx
        va_m = row_folds == f_idx
        tr_grp = grp_arr[q_folds != f_idx]
        va_grp = grp_arr[q_folds == f_idx]

        # 1. LightGBM Binary Classifier
        clf = lgb.LGBMClassifier(
            n_estimators=700,
            learning_rate=0.025,
            num_leaves=31,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=40,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=SEED + f_idx,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X_val[tr_m], y_val[tr_m],
            eval_set=[(X_val[va_m], y_val[va_m])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_bin[va_m] = clf.predict_proba(X_val[va_m])[:, 1]
        lgb_bins.append(clf)

        # 2. LightGBM LambdaRank (Top-2 NDCG)
        rnk = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 2],
            n_estimators=700,
            learning_rate=0.025,
            num_leaves=31,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=40,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=SEED + 100 + f_idx,
            n_jobs=-1,
            verbose=-1,
        )
        rnk.fit(
            X_val[tr_m], y_val[tr_m],
            group=tr_grp,
            eval_set=[(X_val[va_m], y_val[va_m])],
            eval_group=[va_grp],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_rnk[va_m] = rnk.predict(X_val[va_m])
        lgb_rnks.append(rnk)

        # 3. CatBoost Binary Classifier
        if use_cat:
            cat = CatBoostClassifier(
                iterations=900,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=SEED + 200 + f_idx,
                allow_writing_files=False,
                thread_count=-1,
                verbose=0,
            )
            cat.fit(X_val[tr_m], y_val[tr_m], eval_set=(X_val[va_m], y_val[va_m]), early_stopping_rounds=60, verbose=False)
            oof_cat_bin[va_m] = cat.predict_proba(X_val[va_m])[:, 1]
            cat_bins.append(cat)

        # 4. XGBoost Binary Classifier
        if use_xgb:
            xm = xgb.XGBClassifier(
                n_estimators=700,
                learning_rate=0.025,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.75,
                min_child_weight=10,
                reg_alpha=1.5,
                reg_lambda=5.0,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=50,
                random_state=SEED + 300 + f_idx,
                n_jobs=-1,
            )
            xm.fit(X_val[tr_m], y_val[tr_m], eval_set=[(X_val[va_m], y_val[va_m])], verbose=False)
            oof_xgb_bin[va_m] = xm.predict_proba(X_val[va_m])[:, 1]
            xgb_bins.append(xm)

    # Scale-invariant per-query z-score blending across all active families
    z_lb = per_query_zscore(logit_clip(oof_lgb_bin), grp_val)
    z_lr = per_query_zscore(oof_lgb_rnk, grp_val)
    z_cb = per_query_zscore(logit_clip(oof_cat_bin), grp_val) if use_cat else None
    z_xb = per_query_zscore(logit_clip(oof_xgb_bin), grp_val) if use_xgb else None

    print("\n=== 5-FOLD MACHINE-DISJOINT OOF: FAQ #18 META-RERANKER v3 ===", flush=True)
    active = [("LGBM-Binary", oof_lgb_bin), ("LGBM-LambdaRank", oof_lgb_rnk)]
    if use_cat:
        active.append(("CatBoost-Binary", oof_cat_bin))
    if use_xgb:
        active.append(("XGBoost-Binary", oof_xgb_bin))
    for name, sc in active:
        tw2, tw1, u2, u1, s2, s1 = eval_scores(sc, grp_val, meta_val)
        print(f"  {name:18s} | TW-Acc@2={tw2:.5f} (Acc@1={tw1:.5f}) | UnseenT={u2:.5f} | SeenTR={s2:.5f}", flush=True)

    # Balanced 4-family z-score blend emphasizing the 3 strongest calibrated classifiers
    parts = [(0.30, z_lb), (0.10, z_lr)]
    if use_cat:
        parts.append((0.30, z_cb))
    if use_xgb:
        parts.append((0.30, z_xb))
    w_tot = sum(w for w, _ in parts)
    oof_blend = sum((w / w_tot) * z for w, z in parts)

    tw2, tw1, u2, u1, s2, s1 = eval_scores(oof_blend, grp_val, meta_val)
    print(f"  {'4-FAMILY BLEND':18s} | TW-Acc@2={tw2:.5f} (Acc@1={tw1:.5f}) | UnseenT={u2:.5f} | SeenTR={s2:.5f}", flush=True)
    print(f"  Elapsed: {time.time()-t0:.1f}s", flush=True)

    if args.out_oof:
        rows = []
        ptr = 0
        for g_len in grp_val:
            sl = slice(ptr, ptr + g_len)
            order = np.argsort(-oof_blend[sl])
            rid, p1, _, _ = meta_val[ptr + order[0]]
            p2 = next((meta_val[ptr + oi][1] for oi in order[1:] if meta_val[ptr + oi][1] != p1), p1 + "a")
            rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
            ptr += g_len
        pd.DataFrame(rows).to_csv(args.out_oof, index=False)
        print(f"Saved OOF predictions -> {args.out_oof}", flush=True)

    if args.tests and args.out_sub:
        test_sup = defaultdict(list)
        for _, r in test[test["role"] == "support"].iterrows():
            test_sup[r["task_id"]].append((r["input"], r["output"]))
        tr_ids = set(test.loc[test["task_id"].str.startswith("TR"), "task_id"].unique())
        for _, r in train[train["task_id"].isin(tr_ids)].iterrows():
            test_sup[r["task_id"]].append((r["input"], r["output"]))
        te_prof = {tid: build_support_profile(pairs) for tid, pairs in test_sup.items()}
        tq_map = {
            r["row_id"]: (r["row_id"], r["task_id"], r["input"], te_prof[r["task_id"]], "", 1 if r["task_id"].startswith("TR") else 0)
            for _, r in test[test["role"] == "query"].iterrows()
        }
        test_items = [tq_map[rid] for rid in sub_sample["row_id"]]

        te_maps = []
        for p in args.tests:
            df = pd.read_csv(p, keep_default_na=False)
            te_maps.append({rid: json.loads(c) for rid, c in zip(df["row_id"], df["cands"])})
        X_te, _, grp_te, meta_te = extract_rows_and_features(test_items, te_maps, len(te_maps), max_cands=args.max_cands)

        zt_lb = per_query_zscore(logit_clip(np.mean([clf.predict_proba(X_te)[:, 1] for clf in lgb_bins], axis=0)), grp_te)
        zt_lr = per_query_zscore(np.mean([rnk.predict(X_te) for rnk in lgb_rnks], axis=0), grp_te)
        te_parts = [(0.30, zt_lb), (0.10, zt_lr)]
        if use_cat:
            zt_cb = per_query_zscore(logit_clip(np.mean([cat.predict_proba(X_te)[:, 1] for cat in cat_bins], axis=0)), grp_te)
            te_parts.append((0.30, zt_cb))
        if use_xgb:
            zt_xb = per_query_zscore(logit_clip(np.mean([xm.predict_proba(X_te)[:, 1] for xm in xgb_bins], axis=0)), grp_te)
            te_parts.append((0.30, zt_xb))
        te_scores = sum((w / w_tot) * z for w, z in te_parts)

        rows = []
        ptr = 0
        for g_len in grp_te:
            sl = slice(ptr, ptr + g_len)
            order = np.argsort(-te_scores[sl])
            rid, p1, _, _ = meta_te[ptr + order[0]]
            p2 = next((meta_te[ptr + oi][1] for oi in order[1:] if meta_te[ptr + oi][1] != p1), p1 + "a")
            rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
            ptr += g_len
        pd.DataFrame(rows).to_csv(args.out_sub, index=False)
        md5 = hashlib.md5(open(args.out_sub, "rb").read()).hexdigest()
        print(f"Saved {args.out_sub} | rows={len(rows)} | MD5={md5}", flush=True)


if __name__ == "__main__":
    main()
