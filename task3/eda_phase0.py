#!/usr/bin/env python3
"""
Phase 0 Forensics & Raw Sample Inspection for Datavidia 11.0 Task 3.
Inspects 30-50 raw samples and tests structural hypotheses about the cipher machines:
- Word count preservation (space preservation)
- Character length preservation vs insertion/deletion (edit distance / Levenshtein alignment)
- Alphabet coverage (input 19 chars vs output 26 chars, case sensitivity)
- Determinism / repeatability of identical sentences or identical prefixes
- Context dependency: does word_i's cipher depend on:
  (a) position of word_i in sentence?
  (b) character offset from start of sentence?
  (c) previous word(s) / cumulative state (FST / Mealy machine / rotor / running key / Markov)?
  (d) length / hash / last char / vowel-consonant count of previous words?
- Vocabulary overlap across machines and between support & query
- Train vs Test distribution (sentence length, word length, TR overlap, T unseen)
"""

import os
import sys
import random
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")


def main():
    for p in [TRAIN_PATH, TEST_PATH, SUB_PATH]:
        if not os.path.exists(p):
            print(f"[ERROR] Missing file: {p}")
            sys.exit(1)

    train = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    test = pd.read_csv(TEST_PATH, keep_default_na=False)
    sub = pd.read_csv(SUB_PATH, keep_default_na=False)

    print("=== 1. BASIC SHAPES & COLUMNS ===")
    print(f"train: {train.shape}, cols={list(train.columns)}")
    print(f"test : {test.shape}, cols={list(test.columns)}")
    print(f"sub  : {sub.shape}, cols={list(sub.columns)}")
    print(f"train unique task_id: {train['task_id'].nunique()}")
    print(f"test  unique task_id: {test['task_id'].nunique()}")
    print("test role value counts:\n", test["role"].value_counts().to_dict())

    test_t = test[test["task_id"].str.startswith("T") & ~test["task_id"].str.startswith("TR")]
    test_tr = test[test["task_id"].str.startswith("TR")]
    print(f"test T  tasks: {test_t['task_id'].nunique()}, rows={len(test_t)}, roles={test_t['role'].value_counts().to_dict()}")
    print(f"test TR tasks: {test_tr['task_id'].nunique()}, rows={len(test_tr)}, roles={test_tr['role'].value_counts().to_dict()}")
    tr_overlap = set(test_tr["task_id"]).intersection(set(train["task_id"]))
    print(f"TR tasks found in train.csv: {len(tr_overlap)} / {test_tr['task_id'].nunique()}")

    # Check row_id alignment with sample_submission
    test_queries = test[test["role"] == "query"]
    print(f"test query count: {len(test_queries)} vs sub rows: {len(sub)}")
    print(f"Exact row_id set match: {set(test_queries['row_id']) == set(sub['row_id'])}")

    print("\n=== 2. ALPHABET, CASE, WHITESPACE, EMPTY CHECKS ===")
    in_chars_tr = Counter("".join(train["input"]))
    out_chars_tr = Counter("".join(train["output"]))
    in_chars_te = Counter("".join(test["input"]))
    out_chars_te = Counter("".join(test[test["role"] == "support"]["output"]))
    print(f"Train input chars ({len(in_chars_tr)}): {''.join(sorted(in_chars_tr.keys()))}")
    print(f"Train output chars ({len(out_chars_tr)}): {''.join(sorted(out_chars_tr.keys()))}")
    print(f"Test  input chars ({len(in_chars_te)}): {''.join(sorted(in_chars_te.keys()))}")
    print(f"Test  support output chars ({len(out_chars_te)}): {''.join(sorted(out_chars_te.keys()))}")
    print(f"Any uppercase in train output: {any(c.isupper() for c in out_chars_tr)}")
    print(f"Any leading/trailing spaces in train input/output: "
          f"{(train['input'] != train['input'].str.strip()).sum()} / {(train['output'] != train['output'].str.strip()).sum()}")

    print("\n=== 3. WORD COUNT & WORD LENGTH ALIGNMENT ===")
    n_words_in = train["input"].str.split(" ").str.len()
    n_words_out = train["output"].str.split(" ").str.len()
    print(f"Word count exact match rate (train): {(n_words_in == n_words_out).mean():.6f}")
    print(f"Sentence word count dist (train): min={n_words_in.min()}, max={n_words_in.max()}, median={n_words_in.median()}, counts={n_words_in.value_counts().sort_index().to_dict()}")

    n_words_te_s = test[test["role"] == "support"]["input"].str.split(" ").str.len()
    n_words_te_q = test[test["role"] == "query"]["input"].str.split(" ").str.len()
    print(f"Sentence word count (test support): {n_words_te_s.value_counts().sort_index().to_dict()}")
    print(f"Sentence word count (test query)  : {n_words_te_q.value_counts().sort_index().to_dict()}")

    # Sample 5000 rows to check word-level length difference
    samp = train.sample(5000, random_state=SEED)
    len_diffs = Counter()
    word_in_lens = Counter()
    word_out_lens = Counter()
    for inp, out in zip(samp["input"], samp["output"]):
        wi = inp.split(" ")
        wo = out.split(" ")
        if len(wi) != len(wo):
            continue
        for a, b in zip(wi, wo):
            len_diffs[len(b) - len(a)] += 1
            word_in_lens[len(a)] += 1
            word_out_lens[len(b)] += 1
    total_w = sum(len_diffs.values())
    print(f"Word length diff (len(out) - len(in)) over {total_w} words:")
    for k in sorted(len_diffs.keys()):
        print(f"  diff={k:+d}: {len_diffs[k]} ({100.0*len_diffs[k]/total_w:.2f}%)")
    print(f"Input word length range : min={min(word_in_lens)}, max={max(word_in_lens)}, top={word_in_lens.most_common(6)}")
    print(f"Output word length range: min={min(word_out_lens)}, max={max(word_out_lens)}, top={word_out_lens.most_common(6)}")

    print("\n=== 4. VOCABULARY & REPETITION STRUCTURE ===")
    tr_vocab = Counter(w for s in train["input"] for w in s.split(" "))
    te_vocab = Counter(w for s in test["input"] for w in s.split(" "))
    print(f"Train unique input words: {len(tr_vocab)}, Test unique input words: {len(te_vocab)}")
    print(f"Test words seen in train: {len(set(te_vocab) & set(tr_vocab))} / {len(te_vocab)} ({100.0*len(set(te_vocab)&set(tr_vocab))/max(1,len(te_vocab)):.2f}%)")
    print(f"Top 15 train input words: {tr_vocab.most_common(15)}")

    # Check how often the query's last word appears in that task's support sentences
    support_by_task = defaultdict(set)
    for tid, inp in zip(test[test["role"] == "support"]["task_id"], test[test["role"] == "support"]["input"]):
        support_by_task[tid].update(inp.split(" "))
    for tid, inp in zip(train[train["task_id"].isin(tr_overlap)]["task_id"], train[train["task_id"].isin(tr_overlap)]["input"]):
        support_by_task[tid].update(inp.split(" "))

    q_last_in_sup = []
    for tid, inp in zip(test_queries["task_id"], test_queries["input"]):
        last_w = inp.split(" ")[-1]
        q_last_in_sup.append(last_w in support_by_task[tid])
    print(f"Test query last word present in task's support set: {np.mean(q_last_in_sup)*100:.2f}%")

    print("\n=== 5. RAW SAMPLE INSPECTION (40 SAMPLES ACROSS 4 TASKS) ===")
    sample_tasks = sorted(train["task_id"].unique())[:3] + [sorted(train["task_id"].unique())[15000]]
    for tid in sample_tasks:
        sub_df = train[train["task_id"] == tid].head(10)
        print(f"\n--- TASK {tid} (showing 10/13 rows) ---")
        for _, r in sub_df.iterrows():
            wi = r["input"].split(" ")
            wo = r["output"].split(" ")
            pairs = " | ".join(f"{a}->{b}" for a, b in zip(wi, wo))
            print(f"  [{r['row_id']}] {pairs}")

    print("\n=== 6. CONTEXT-DEPENDENCY & STATE MECHANICS DIAGNOSTICS (500 TASKS) ===")
    # Check per task:
    # (a) If same word appears at word position 0 (start of sentence), does it ALWAYS map to the same output?
    # (b) If same word appears anywhere, how often does it map to different outputs?
    # (c) If same (prev_word, curr_word) appears, is output identical?
    # (d) If same (char_offset, curr_word) appears, is output identical?
    # (e) Does length(out) == length(in) hold for SOME machines (100% of their words) vs others?
    tasks_500 = sorted(train["task_id"].unique())[:500]
    df_500 = train[train["task_id"].isin(tasks_500)]

    pos0_consistent = 0
    pos0_total_pairs = 0
    any_consistent = 0
    any_total_pairs = 0
    len_preserving_tasks = 0
    same_len_within_task_rates = []

    for tid, g in df_500.groupby("task_id"):
        pos0_map = {}
        any_map = {}
        same_len_cnt = 0
        tot_w = 0
        for inp, out in zip(g["input"], g["output"]):
            wi = inp.split(" ")
            wo = out.split(" ")
            if len(wi) != len(wo):
                continue
            for idx, (a, b) in enumerate(zip(wi, wo)):
                tot_w += 1
                if len(a) == len(b):
                    same_len_cnt += 1
                if idx == 0:
                    if a in pos0_map:
                        pos0_total_pairs += 1
                        if pos0_map[a] == b:
                            pos0_consistent += 1
                    else:
                        pos0_map[a] = b
                if a in any_map:
                    any_total_pairs += 1
                    if any_map[a] == b:
                        any_consistent += 1
                else:
                    any_map[a] = b
        rate = same_len_cnt / max(1, tot_w)
        same_len_within_task_rates.append(rate)
        if rate == 1.0:
            len_preserving_tasks += 1

    print(f"Position-0 word determinism: {pos0_consistent}/{pos0_total_pairs} "
          f"({100.0*pos0_consistent/max(1,pos0_total_pairs):.2f}%)")
    print(f"Any-position word determinism: {any_consistent}/{any_total_pairs} "
          f"({100.0*any_consistent/max(1,any_total_pairs):.2f}%)")
    print(f"Strictly length-preserving tasks (100% of words): {len_preserving_tasks}/500 "
          f"(mean same-len rate={np.mean(same_len_within_task_rates)*100:.2f}%)")


if __name__ == "__main__":
    main()
