#!/usr/bin/env python3
"""
Deep DGP Reverse-Engineering Forensics (CPU, 10s).
Investigates how Krocoilo reached 0.95744 LB within 6 hours:
1. Within a single machine, track EVERY occurrence of the most frequent words ('ora', 'nobelatde', 'nipu')
   and inspect the EXACT preceding characters/words when their output changes vs stays identical!
2. Check if identical machines (or shared rule components) exist across train/test.
3. Measure exact character-level alignment & state transition periodicity within a sentence.
"""

import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), keep_default_na=False)

print("=== 1. DEEP TRACE OF 'ora' & 'nobelatde' IN 3 MACHINES (TR00000, TR00001, TR00002) ===")
for tid in ["TR00000", "TR00001", "TR00002"]:
    g = train[train["task_id"] == tid]
    print(f"\n--- {tid} ---")
    for target_w in ["ora", "nobelatde"]:
        occs = []
        for _, r in g.iterrows():
            wi = r["input"].split(" ")
            wo = r["output"].split(" ")
            char_pos = 0
            for idx, (a, b) in enumerate(zip(wi, wo)):
                if a == target_w:
                    prev_str = " ".join(wi[:idx])
                    occs.append((r["row_id"], idx, char_pos, len(prev_str), prev_str[-15:], b))
                char_pos += len(a) + 1
        if occs:
            print(f"  Word '{target_w}' ({len(occs)} occs, {len(set(x[-1] for x in occs))} distinct outputs):")
            for row_id, idx, cpos, plen, ptail, out_w in occs[:12]:
                print(f"    {row_id} w_idx={idx} c_pos={cpos:2d} prev_tail='{ptail:>15s}' -> {out_w}")

print("\n=== 2. CHECK IF MACHINES HAVE EXACT WORD-LEVEL OR CHAR-LEVEL STATE TRIGGERS ===")
# Test over 500 machines: if a word appears at pos i and pos j in the SAME or DIFFERENT sentences,
# check correlation of output equality with:
# - sum of ASCII / char counts / specific trigger chars in prefix
# - number of vowels / consonants in prefix
# - number of spaces (word_idx)
sample_tids = sorted(train["task_id"].unique())[:1000]
df1k = train[train["task_id"].isin(sample_tids)]

# Check if output of word_i EVER depends on words AFTER word_i (causality check: should be 0%)
# Already proven 100% causal (exact_prefix = 100%).
# Now check: for a given machine, how many distinct outputs does 'ora' take across all 13 rows?
ora_mult = Counter()
for tid, g in df1k.groupby("task_id"):
    outs = set()
    cnt = 0
    for inp, out in zip(g["input"], g["output"]):
        for a, b in zip(inp.split(" "), out.split(" ")):
            if a == "ora":
                outs.add(b)
                cnt += 1
    if cnt >= 5:
        ora_mult[len(outs)] += 1
print("\nDistinct outputs of 'ora' (when appearing >=5 times in a machine):")
print(" ", dict(sorted(ora_mult.items())))

# Check if consecutive words in a sentence share the SAME transformation mode!
# Proxy: len(out) - len(in) correlation between word[i] and word[i+1]
same_diff_adj = [0, 0]
same_diff_rand = [0, 0]
for tid, g in df1k.head(3000).groupby("task_id"):
    all_diffs = []
    for inp, out in zip(g["input"], g["output"]):
        ds = [len(b) - len(a) for a, b in zip(inp.split(" "), out.split(" "))]
        all_diffs.extend(ds)
        for i in range(len(ds) - 1):
            same_diff_adj[1] += 1
            if ds[i] == ds[i + 1]:
                same_diff_adj[0] += 1
    # random pair within same task
    if len(all_diffs) >= 2:
        for i in range(0, len(all_diffs) - 1, 2):
            same_diff_rand[1] += 1
            if all_diffs[i] == all_diffs[-1 - i]:
                same_diff_rand[0] += 1
print(f"\nSame len_diff(out-in) for ADJACENT words vs RANDOM words in same task:")
print(f"  Adjacent: {same_diff_adj[0]}/{same_diff_adj[1]} ({100*same_diff_adj[0]/max(1,same_diff_adj[1]):.2f}%)")
print(f"  Random  : {same_diff_rand[0]}/{same_diff_rand[1]} ({100*same_diff_rand[0]/max(1,same_diff_rand[1]):.2f}%)")
