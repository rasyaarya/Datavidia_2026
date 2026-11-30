#!/usr/bin/env python3
"""
Second-level DGP Mechanics Forensics for Datavidia 11.0 Task 3.
1. Conditional determinism EXCLUDING pos0 (idx >= 1) to avoid Simpson's paradox!
2. Does train rows _08.._12 hold out last word from _00.._07 (mirroring test)?
3. Inspect how identical prefixes / suffixes / words behave across positions in a single task.
4. Check if machines have a finite number of word-level states or character-level running state.
5. Check query prefix words: do query PREFIX words (words 0..-2) appear in support?
"""

import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), keep_default_na=False)
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), keep_default_na=False)

train["row_idx"] = train["row_id"].str.split("_").str[-1].astype(int)

print("=== 1. TRAIN _00.._07 (SUPPORT-LIKE) vs _08.._12 (QUERY-LIKE) LAST WORD OVERLAP ===")
sample_tids = sorted(train["task_id"].unique())[:2000]
df2k = train[train["task_id"].isin(sample_tids)]

last_in_0_7 = 0
tot_8_12 = 0
prefix_words_in_0_7 = 0
tot_prefix_words = 0
for tid, g in df2k.groupby("task_id"):
    s_words = set()
    for inp in g[g["row_idx"] <= 7]["input"]:
        s_words.update(inp.split(" "))
    for inp in g[g["row_idx"] >= 8]["input"]:
        wi = inp.split(" ")
        tot_8_12 += 1
        if wi[-1] in s_words:
            last_in_0_7 += 1
        for pw in wi[:-1]:
            tot_prefix_words += 1
            if pw in s_words:
                prefix_words_in_0_7 += 1

print(f"Train _08.._12 last word in _00.._07: {last_in_0_7}/{tot_8_12} ({100*last_in_0_7/tot_8_12:.2f}%)")
print(f"Train _08.._12 prefix words in _00.._07: {prefix_words_in_0_7}/{tot_prefix_words} ({100*prefix_words_in_0_7/tot_prefix_words:.2f}%)")

# Also check test query prefix words in support!
sup_words = defaultdict(set)
for _, r in test[test["role"] == "support"].iterrows():
    sup_words[r["task_id"]].update(r["input"].split(" "))
tr_ids = set(test[test["task_id"].str.startswith("TR")]["task_id"])
for _, r in train[train["task_id"].isin(tr_ids)].iterrows():
    sup_words[r["task_id"]].update(r["input"].split(" "))

te_pw_hit = 0
te_pw_tot = 0
for _, r in test[test["role"] == "query"].iterrows():
    wi = r["input"].split(" ")
    for pw in wi[:-1]:
        te_pw_tot += 1
        if pw in sup_words[r["task_id"]]:
            te_pw_hit += 1
print(f"Test query prefix words in support: {te_pw_hit}/{te_pw_tot} ({100*te_pw_hit/max(1,te_pw_tot):.2f}%)")

print("\n=== 2. CONDITIONAL DETERMINISM EXCLUDING POS0 (idx >= 1 ONLY) ===")
cond_names = [
    "word_only", "word_idx", "word_idx_mod2", "word_idx_mod3", "word_idx_mod4",
    "prev_word", "prev_word_last_char", "prev_word_first_char", "prev_word_len",
    "prev_out_last_char", "prev_out_first_char",
    "char_offset", "char_offset_mod2", "char_offset_mod3", "char_offset_mod4",
    "n_vowels_before_mod2", "n_chars_no_space_mod2", "exact_prefix"
]
cond_stats = {k: [0, 0] for k in cond_names}
VOWELS = set("aeiou")

for tid, g in df2k.groupby("task_id"):
    maps = {k: {} for k in cond_names}
    for inp, out in zip(g["input"], g["output"]):
        wi = inp.split(" ")
        wo = out.split(" ")
        char_off = 0
        v_cnt = 0
        c_no_sp = 0
        for idx, (a, b) in enumerate(zip(wi, wo)):
            if idx >= 1:
                prev_w = wi[idx - 1]
                prev_o = wo[idx - 1]
                prefix = " ".join(wi[:idx])
                keys = {
                    "word_only": a,
                    "word_idx": (idx, a),
                    "word_idx_mod2": (idx % 2, a),
                    "word_idx_mod3": (idx % 3, a),
                    "word_idx_mod4": (idx % 4, a),
                    "prev_word": (prev_w, a),
                    "prev_word_last_char": (prev_w[-1], a),
                    "prev_word_first_char": (prev_w[0], a),
                    "prev_word_len": (len(prev_w), a),
                    "prev_out_last_char": (prev_o[-1], a),
                    "prev_out_first_char": (prev_o[0], a),
                    "char_offset": (char_off, a),
                    "char_offset_mod2": (char_off % 2, a),
                    "char_offset_mod3": (char_off % 3, a),
                    "char_offset_mod4": (char_off % 4, a),
                    "n_vowels_before_mod2": (v_cnt % 2, a),
                    "n_chars_no_space_mod2": (c_no_sp % 2, a),
                    "exact_prefix": (prefix, a),
                }
                for kn, kv in keys.items():
                    m = maps[kn]
                    if kv in m:
                        cond_stats[kn][1] += 1
                        if m[kv] == b:
                            cond_stats[kn][0] += 1
                    else:
                        m[kv] = b
            char_off += len(a) + 1
            c_no_sp += len(a)
            v_cnt += sum(1 for ch in a if ch in VOWELS)

for kn in cond_names:
    m, t = cond_stats[kn]
    print(f"  {kn:24s}: {m:6d}/{t:6d} ({100.0*m/max(1,t):6.2f}%)")

print("\n=== 3. PER-TASK DETERMINISM PROFILE (ARE SOME TASKS STATELESS OR PURELY POS/PREV-WORD?) ===")
stateless_tasks = 0
pos_tasks = 0
prev_word_tasks = 0
for tid, g in df2k.groupby("task_id"):
    m_w, m_idx, m_pw = {}, {}, {}
    ok_w = ok_idx = ok_pw = True
    n_w = n_idx = n_pw = 0
    for inp, out in zip(g["input"], g["output"]):
        wi = inp.split(" ")
        wo = out.split(" ")
        for idx, (a, b) in enumerate(zip(wi, wo)):
            if a in m_w:
                n_w += 1
                if m_w[a] != b: ok_w = False
            else: m_w[a] = b
            if idx >= 1:
                if (idx, a) in m_idx:
                    n_idx += 1
                    if m_idx[(idx, a)] != b: ok_idx = False
                else: m_idx[(idx, a)] = b
                if (wi[idx-1], a) in m_pw:
                    n_pw += 1
                    if m_pw[(wi[idx-1], a)] != b: ok_pw = False
                else: m_pw[(wi[idx-1], a)] = b
    if ok_w and n_w >= 5: stateless_tasks += 1
    if ok_idx and n_idx >= 3: pos_tasks += 1
    if ok_pw and n_pw >= 2: prev_word_tasks += 1
print(f"Over 2000 tasks: stateless={stateless_tasks}, word_idx_det={pos_tasks}, prev_word_det={prev_word_tasks}")

print("\n=== 4. CHECK 5 MORE DIVERSE TASKS (TR00003..TR00007, 4 ROWS EACH) ===")
for tid in ["TR00003", "TR00004", "TR00005", "TR00006", "TR00007"]:
    print(f"\n--- {tid} ---")
    for _, r in train[train["task_id"] == tid].head(4).iterrows():
        wi = r["input"].split(" ")
        wo = r["output"].split(" ")
        print("  " + " | ".join(f"{a}->{b}" for a, b in zip(wi, wo)))
