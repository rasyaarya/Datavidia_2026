#!/usr/bin/env python3
"""
Deep-Dive DGP Forensics for Datavidia 11.0 Task 3.
Investigates:
1. Row structure within each train task (_00.._12) vs test task (_s0.._s5, _q0.._q4, _x0.._x2)
2. Distinct output multiplicity per word within a task (estimates number of hidden states K!)
3. Exact prefix / previous-word / position / char-offset / parity / cumulative-trigger determinism
4. Rule taxonomy across 30,600 tasks (edit ops, length changes, character mappings, reduplication, reversal)
5. Test query difficulty breakdown (1-word vs multi-word, word seen in support vs unseen, T vs TR)
6. Exact character-level sequence lengths (to size Transformer/RNN context windows accurately)
"""

import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), keep_default_na=False)
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), keep_default_na=False)

print("=== 1. ROW INDEX STRUCTURE IN TRAIN (_00.._12) ===")
train["row_idx"] = train["row_id"].str.split("_").str[-1].astype(int)
train["n_words"] = train["input"].str.split(" ").str.len()
for idx, g in train.groupby("row_idx"):
    dist = g["n_words"].value_counts().sort_index().to_dict()
    print(f"  row _{idx:02d}: mean_words={g['n_words'].mean():.2f}, min={g['n_words'].min()}, max={g['n_words'].max()}, dist={dist}")

print("\n=== 2. TEST SUPPORT VS QUERY STRUCTURE ===")
test["n_words"] = test["input"].str.split(" ").str.len()
test["is_TR"] = test["task_id"].str.startswith("TR")
for (is_tr, role), g in test.groupby(["is_TR", "role"]):
    dist = g["n_words"].value_counts().sort_index().to_dict()
    print(f"  TR={is_tr}, role={role:7s} (n={len(g):4d}): mean_words={g['n_words'].mean():.2f}, dist={dist}")

print("\n=== 3. DISTINCT OUTPUTS PER WORD WITHIN A MACHINE (ESTIMATING # STATES) ===")
# Sample 2000 tasks from train
sample_tids = sorted(train["task_id"].unique())[:2000]
df2k = train[train["task_id"].isin(sample_tids)]

max_distinct_per_task = []
word_distinct_counts = Counter()
# Also test determinism conditioned on various context keys:
# K1: word_idx (0..7)
# K2: prev_word
# K3: prev_word_last_char
# K4: total_char_offset_before_word (including spaces)
# K5: parity of word_idx (idx % 2)
# K6: parity of char_offset (offset % 2)
# K7: exact prefix string (all prev words)
# K8: prev_word_len
# K9: set of prev words / prev output last char
cond_stats = {k: [0, 0] for k in [
    "word_only", "pos0_only", "word_idx", "word_idx_mod2", "word_idx_mod3",
    "prev_word", "prev_word_last_char", "prev_out_last_char",
    "char_offset", "char_offset_mod2", "exact_prefix"
]}

def update_cond(maps, key_name, key, val):
    m = maps[key_name]
    if key in m:
        cond_stats[key_name][1] += 1
        if m[key] == val:
            cond_stats[key_name][0] += 1
    else:
        m[key] = val

for tid, g in df2k.groupby("task_id"):
    w_outs = defaultdict(set)
    maps = {k: {} for k in cond_stats}
    for inp, out in zip(g["input"], g["output"]):
        wi = inp.split(" ")
        wo = out.split(" ")
        char_off = 0
        for idx, (a, b) in enumerate(zip(wi, wo)):
            w_outs[a].add(b)
            prev_w = wi[idx - 1] if idx > 0 else "<BOS>"
            prev_o = wo[idx - 1] if idx > 0 else "<BOS>"
            prefix = " ".join(wi[:idx])
            update_cond(maps, "word_only", a, b)
            if idx == 0:
                update_cond(maps, "pos0_only", a, b)
            update_cond(maps, "word_idx", (idx, a), b)
            update_cond(maps, "word_idx_mod2", (idx % 2, a), b)
            update_cond(maps, "word_idx_mod3", (idx % 3, a), b)
            update_cond(maps, "prev_word", (prev_w, a), b)
            update_cond(maps, "prev_word_last_char", (prev_w[-1], a), b)
            update_cond(maps, "prev_out_last_char", (prev_o[-1], a), b)
            update_cond(maps, "char_offset", (char_off, a), b)
            update_cond(maps, "char_offset_mod2", (char_off % 2, a), b)
            update_cond(maps, "exact_prefix", (prefix, a), b)
            char_off += len(a) + 1
    mx = max(len(v) for v in w_outs.values())
    max_distinct_per_task.append(mx)
    for w, outs in w_outs.items():
        if len(outs) > 0:
            word_distinct_counts[len(outs)] += 1

print("Max distinct outputs for ANY word in a single task (over 2000 tasks):")
print(" ", Counter(max_distinct_per_task).most_common(15))
print("Distribution of distinct outputs per (task, word):")
print(" ", dict(sorted(word_distinct_counts.items())))

print("\nConditional Determinism Rates (same key -> same output word):")
for k, (match, total) in cond_stats.items():
    rate = 100.0 * match / max(1, total)
    print(f"  {k:22s}: {match:6d}/{total:6d} ({rate:6.2f}%)")

print("\n=== 4. WITHIN-WORD REPEATED APPEARANCES IN SAME SENTENCE ===")
# Check if same word appears twice in same sentence (adjacent vs non-adjacent)
adj_same = [0, 0]
nonadj_same = [0, 0]
for inp, out in zip(df2k["input"], df2k["output"]):
    wi = inp.split(" ")
    wo = out.split(" ")
    for i in range(len(wi)):
        for j in range(i + 1, len(wi)):
            if wi[i] == wi[j]:
                if j == i + 1:
                    adj_same[1] += 1
                    if wo[i] == wo[j]:
                        adj_same[0] += 1
                else:
                    nonadj_same[1] += 1
                    if wo[i] == wo[j]:
                        nonadj_same[0] += 1
print(f"Adjacent same input word -> same output    : {adj_same[0]}/{adj_same[1]} ({100.0*adj_same[0]/max(1,adj_same[1]):.2f}%)")
print(f"Non-adjacent same input word -> same output: {nonadj_same[0]}/{nonadj_same[1]} ({100.0*nonadj_same[0]/max(1,nonadj_same[1]):.2f}%)")

print("\n=== 5. TEST QUERY COVERAGE BY SUPPORT SET ===")
sup_words = defaultdict(Counter)
sup_pos0 = defaultdict(dict)
for _, r in test[test["role"] == "support"].iterrows():
    wi = r["input"].split(" ")
    wo = r["output"].split(" ")
    for i, (a, b) in enumerate(zip(wi, wo)):
        sup_words[r["task_id"]][a] += 1
        if i == 0:
            sup_pos0[r["task_id"]][a] = b

tr_ids = set(test[test["is_TR"]]["task_id"])
for _, r in train[train["task_id"].isin(tr_ids)].iterrows():
    wi = r["input"].split(" ")
    wo = r["output"].split(" ")
    for i, (a, b) in enumerate(zip(wi, wo)):
        sup_words[r["task_id"]][a] += 1
        if i == 0:
            sup_pos0[r["task_id"]][a] = b

for is_tr in [False, True]:
    qdf = test[(test["role"] == "query") & (test["is_TR"] == is_tr)]
    in_sup = 0
    pos0_q = 0
    pos0_exact = 0
    for _, r in qdf.iterrows():
        wi = r["input"].split(" ")
        last_w = wi[-1]
        if sup_words[r["task_id"]][last_w] > 0:
            in_sup += 1
        if len(wi) == 1:
            pos0_q += 1
            if last_w in sup_pos0[r["task_id"]]:
                pos0_exact += 1
    label = "TR (13-shot)" if is_tr else "T  ( 6-shot)"
    print(f"  {label}: total={len(qdf)}, last_word_in_support={in_sup} ({100*in_sup/len(qdf):.2f}%), "
          f"1-word_queries={pos0_q} ({100*pos0_q/len(qdf):.2f}%), 1-word_exact_pos0_hit={pos0_exact}")

print("\n=== 6. SEQUENCE LENGTH STATS FOR MODEL CONTEXT SIZING ===")
# If we serialize 6 support pairs + 1 query in character-level format:
# e.g. "in1>out1\nin2>out2\n...in6>out6\nquery>"
t_sup = test[(test["role"] == "support") & (~test["is_TR"])]
char_lens_per_t = t_sup.groupby("task_id").apply(
    lambda g: sum(len(a) + len(b) + 2 for a, b in zip(g["input"], g["output"]))
)
q_lens = test[test["role"] == "query"]["input"].str.len()
print(f"6-shot T support total chars (in+out+sep): min={char_lens_per_t.min()}, p50={char_lens_per_t.median():.0f}, "
      f"p95={char_lens_per_t.quantile(0.95):.0f}, max={char_lens_per_t.max()}")
print(f"Query input chars: min={q_lens.min()}, p50={q_lens.median():.0f}, p95={q_lens.quantile(0.95):.0f}, max={q_lens.max()}")
tr_sup = train[train["task_id"].isin(tr_ids)]
char_lens_per_tr = tr_sup.groupby("task_id").apply(
    lambda g: sum(len(a) + len(b) + 2 for a, b in zip(g["input"], g["output"]))
)
print(f"13-shot TR support total chars (in+out+sep): min={char_lens_per_tr.min()}, p50={char_lens_per_tr.median():.0f}, "
      f"p95={char_lens_per_tr.quantile(0.95):.0f}, max={char_lens_per_tr.max()}")
