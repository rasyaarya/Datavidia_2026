#!/usr/bin/env python3
"""
Deep Per-Machine & Failure-Mode Forensics on EXP-04-CleanInfer (CV 0.66606).
Answers:
1. Per-machine accuracy distribution (how many machines are 5/5 solved vs 0/5 unsolved?)
2. What characterizes the 0/5 hardest machines vs 5/5 easiest machines?
   (e.g., # distinct outputs of frequent words = # states, length-diff variance, reversal, unseen chars)
3. Print 5 completely unsolved (0/5) machines with their full 6 support + 5 query ground truth vs predictions!
4. Check if beam_size=6 + M=4 TTA oracle recall (target in top-8 candidates) has headroom for reranking/ensemble.
"""

import os
import json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), keep_default_na=False)
folds = pd.read_parquet(os.path.join(DATA_DIR, "folds_seed42.parquet"))
oof = pd.read_csv("/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/oof/exp04_clean_val_oof.csv", keep_default_na=False)

df = oof.merge(train[["row_id", "task_id", "input", "output"]], on="row_id")
df = df.merge(folds[["row_id", "split_group", "row_role"]], on="row_id")
df["in_last"] = df["input"].str.split(" ").str[-1]
df["target"] = df["output"].str.split(" ").str[-1]
df["n_words"] = df["input"].str.split(" ").str.len()
df["hit1"] = (df["pred_1"] == df["target"]).astype(int)
df["hit2"] = ((df["pred_1"] == df["target"]) | (df["pred_2"] == df["target"])).astype(int)
df["in_top8"] = [
    int(t in [x[0] for x in json.loads(cj)])
    for cj, t in zip(df["cands"], df["target"])
]
df["is_fb"] = (df["pred_2"] == df["pred_1"] + "a").astype(int)

vu = df[df["row_role"] == "val_query"].copy()
print(f"=== 1. OVERALL UNSEEN T (10,000 queries / 2,000 machines) ===")
print(f"Acc@1={vu['hit1'].mean():.5f} | Acc@2={vu['hit2'].mean():.5f} | Top8-Oracle={vu['in_top8'].mean():.5f} | Fallback={vu['is_fb'].mean()*100:.2f}%")
print(f"Acc@2 on Fallback rows (n={vu['is_fb'].sum()}): {vu[vu['is_fb']==1]['hit2'].mean():.5f} (Acc@1={vu[vu['is_fb']==1]['hit1'].mean():.5f})")
print(f"Acc@2 on Non-FB   rows (n={(vu['is_fb']==0).sum()}): {vu[vu['is_fb']==0]['hit2'].mean():.5f} (Acc@1={vu[vu['is_fb']==0]['hit1'].mean():.5f})")

print("\n=== 2. PER-MACHINE SOLVE DISTRIBUTION (0/5 .. 5/5) ===")
task_hits = vu.groupby("task_id")["hit2"].sum()
dist = task_hits.value_counts().sort_index()
for k, v in dist.items():
    print(f"  {k}/5 solved: {v:4d} machines ({100*v/len(task_hits):5.2f}%)")

# Compute machine complexity features from all 13 rows of each val_unseen machine
vu_all = train[train["task_id"].isin(task_hits.index)].copy()
task_feats = []
for tid, g in vu_all.groupby("task_id"):
    w_outs = defaultdict(set)
    len_diffs = []
    tot_w = 0
    same_len = 0
    for inp, out in zip(g["input"], g["output"]):
        for a, b in zip(inp.split(" "), out.split(" ")):
            w_outs[a].add(b)
            len_diffs.append(len(b) - len(a))
            tot_w += 1
            if len(a) == len(b):
                same_len += 1
    max_states = max(len(v) for v in w_outs.values())
    mean_mult = np.mean([len(v) for v in w_outs.values() if len(v) > 0])
    task_feats.append({
        "task_id": tid,
        "hits": int(task_hits[tid]),
        "max_states": max_states,
        "len_diff_std": float(np.std(len_diffs)),
        "len_diff_mean": float(np.mean(len_diffs)),
        "same_len_rate": same_len / max(1, tot_w),
    })
tf = pd.DataFrame(task_feats)

print("\n=== 3. ACCURACY BY ESTIMATED # OF HIDDEN STATES (max_states) ===")
for ms, g in tf.groupby(tf["max_states"].clip(upper=6)):
    lbl = f"{ms}+" if ms == 6 else str(ms)
    print(f"  max_states={lbl:2s} (n={len(g):4d} machines): mean Acc@2 = {g['hits'].mean()/5.0:.4f}")

print("\n=== 4. ACCURACY BY LENGTH-DIFF VARIANCE (len_diff_std quartiles) ===")
tf["std_bin"] = pd.qcut(tf["len_diff_std"].rank(method="first"), 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
for sb, g in tf.groupby("std_bin", observed=False):
    print(f"  {str(sb):14s} (mean std={g['len_diff_std'].mean():.2f}): mean Acc@2 = {g['hits'].mean()/5.0:.4f}")

print("\n=== 5. INSPECT 4 COMPLETELY UNSOLVED (0/5) MACHINES ===")
zero_tids = tf[tf["hits"] == 0].sort_values("task_id")["task_id"].head(4).tolist()
for tid in zero_tids:
    print(f"\n--- UNSOLVED 0/5 MACHINE: {tid} (max_states={tf.loc[tf.task_id==tid, 'max_states'].values[0]}) ---")
    sub_q = vu[vu["task_id"] == tid]
    for _, r in sub_q.iterrows():
        print(f"  Q [{r['row_id']}] nw={r['n_words']} in_last={r['in_last']:10s} | tgt={r['target']:12s} | p1={r['pred_1']:12s} | p2={r['pred_2']:12s}")
    sup_rows = train.merge(folds[["row_id", "row_role"]], on="row_id")
    sup_rows = sup_rows[(sup_rows["task_id"] == tid) & (sup_rows["row_role"] == "val_support")].head(2)
    for _, r in sup_rows.iterrows():
        pairs = " | ".join(f"{a}->{b}" for a, b in zip(r["input"].split(" "), r["output"].split(" ")))
        print(f"  S [{r['row_id']}] {pairs}")
