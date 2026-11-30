#!/usr/bin/env python3
"""
Parallel CPU Forensics: Rule Taxonomy & State Transition Analysis
Analyzes 5,000 training machines to discover:
1. Distribution of transformation families (same-length, suffixing, prefixing, reversal, reduplication)
2. Within-sentence state persistence vs switching rate
3. Character-level vs Word-level state clues
4. Difficulty stratification of validation queries (by n_words, word_len, support diversity)
"""

import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), keep_default_na=False)
folds = pd.read_parquet(os.path.join(DATA_DIR, "folds_seed42.parquet"))

sample_tids = sorted(train["task_id"].unique())[:5000]
df = train[train["task_id"].isin(sample_tids)]

def lcs_len(a, b):
    # fast length check for reversal similarity
    return sum(1 for x, y in zip(a, b) if x == y)

tax = Counter()
task_len_diff_std = []
task_identity_rate = []
task_rev_rate = []
task_suffix_const = 0
task_prefix_const = 0

for tid, g in df.groupby("task_id"):
    diffs = []
    id_hits = 0
    rev_hits = 0
    tot = 0
    end2 = Counter()
    start2 = Counter()
    for inp, out in zip(g["input"], g["output"]):
        for a, b in zip(inp.split(" "), out.split(" ")):
            tot += 1
            diffs.append(len(b) - len(a))
            if a == b:
                id_hits += 1
            # Check if b looks like reversed a (at least 40% positional match with a[::-1] when similar len)
            if abs(len(a) - len(b)) <= 1 and len(a) >= 4:
                if lcs_len(a[::-1], b) >= max(2, int(0.5 * min(len(a), len(b)))):
                    rev_hits += 1
            if len(b) >= 2:
                end2[b[-2:]] += 1
                start2[b[:2]] += 1
    task_len_diff_std.append(np.std(diffs))
    task_identity_rate.append(id_hits / max(1, tot))
    task_rev_rate.append(rev_hits / max(1, tot))

    if all(d == 0 for d in diffs):
        tax["strictly_same_len"] += 1
    elif all(d >= 0 for d in diffs) and any(d > 0 for d in diffs):
        tax["non_shrinking_expanding"] += 1
    elif all(d <= 0 for d in diffs) and any(d < 0 for d in diffs):
        tax["non_expanding_shrinking"] += 1
    else:
        tax["mixed_expand_shrink"] += 1

    if end2.most_common(1)[0][1] / max(1, tot) >= 0.7:
        task_suffix_const += 1
    if start2.most_common(1)[0][1] / max(1, tot) >= 0.7:
        task_prefix_const += 1

print("=== 1. MACHINE LENGTH-CHANGE TAXONOMY (5,000 MACHINES) ===")
for k, v in tax.most_common():
    print(f"  {k:28s}: {v:4d} ({100*v/5000:.2f}%)")
print(f"  Dominant constant 2-char suffix (>=70% words): {task_suffix_const} ({100*task_suffix_const/5000:.2f}%)")
print(f"  Dominant constant 2-char prefix (>=70% words): {task_prefix_const} ({100*task_prefix_const/5000:.2f}%)")
print(f"  Machines with >=10% identity words (a==b)    : {sum(r>=0.1 for r in task_identity_rate)} ({100*sum(r>=0.1 for r in task_identity_rate)/5000:.2f}%)")
print(f"  Machines with >=10% reversed-like words      : {sum(r>=0.1 for r in task_rev_rate)} ({100*sum(r>=0.1 for r in task_rev_rate)/5000:.2f}%)")

print("\n=== 2. WORD-TO-CHAR STATE CLUE: DOES OUTPUT OF WORD_0 DETERMINE WORD_1? ===")
# Test if two sentences in the SAME task that share the EXACT SAME first word w0
# also share the same state for word 1 (i.e. if w1 is also the same -> 100% already proven by exact_prefix).
# Better test: if two sentences have DIFFERENT w0, how often does w1 produce the SAME output?
diff_w0_same_w1 = [0, 0]
same_len_w0_same_w1 = [0, 0]
same_lastch_w0_same_w1 = [0, 0]
for tid, g in df.groupby("task_id"):
    pairs = []
    for inp, out in zip(g["input"], g["output"]):
        wi = inp.split(" ")
        wo = out.split(" ")
        if len(wi) >= 2:
            pairs.append((wi[0], wi[1], wo[0], wo[1]))
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            w0a, w1a, o0a, o1a = pairs[i]
            w0b, w1b, o0b, o1b = pairs[j]
            if w1a == w1b and w0a != w0b:
                diff_w0_same_w1[1] += 1
                if o1a == o1b:
                    diff_w0_same_w1[0] += 1
                if len(w0a) == len(w0b):
                    same_len_w0_same_w1[1] += 1
                    if o1a == o1b:
                        same_len_w0_same_w1[0] += 1
                if w0a[-1] == w0b[-1]:
                    same_lastch_w0_same_w1[1] += 1
                    if o1a == o1b:
                        same_lastch_w0_same_w1[0] += 1

print(f"  Different w0, same w1 -> same o1             : {diff_w0_same_w1[0]}/{diff_w0_same_w1[1]} ({100*diff_w0_same_w1[0]/max(1,diff_w0_same_w1[1]):.2f}%)")
print(f"  Different w0 (same len), same w1 -> same o1  : {same_len_w0_same_w1[0]}/{same_len_w0_same_w1[1]} ({100*same_len_w0_same_w1[0]/max(1,same_len_w0_same_w1[1]):.2f}%)")
print(f"  Different w0 (same lastch), same w1 -> same o1: {same_lastch_w0_same_w1[0]}/{same_lastch_w0_same_w1[1]} ({100*same_lastch_w0_same_w1[0]/max(1,same_lastch_w0_same_w1[1]):.2f}%)")

print("\n=== 3. VALIDATION SET BREAKDOWN (folds_seed42.parquet) ===")
m = train.merge(folds[["row_id", "split_group", "row_role"]], on="row_id")
vu_q = m[m["row_role"] == "val_query"].copy()
vu_q["n_words"] = vu_q["input"].str.split(" ").str.len()
vu_q["target_len"] = vu_q["output"].str.split(" ").str[-1].str.len()
print("val_unseen_T query n_words distribution:", vu_q["n_words"].value_counts().sort_index().to_dict())
print(f"val_unseen_T target word len: mean={vu_q['target_len'].mean():.2f}, p50={vu_q['target_len'].median():.0f}, max={vu_q['target_len'].max()}")
