#!/usr/bin/env python3
"""
Deterministic Zero-Leakage Validation Split Generator (SEED = 42)
for Datavidia 11.0 Task 3 (task-3-datavidia-11-0).

Generates data/folds_seed42.parquet with exact test mirroring:
- 150 TR tasks in test.csv -> train_tr_test (all 13 rows in train; legal test support)
- 2,000 disjoint tasks -> val_unseen_T:
    * 6 deterministically sampled rows from _00.._07 -> val_support (12,000 rows)
    * 2 remaining rows from _00.._07 -> val_unused
    * 5 rows _08.._12 -> val_query (10,000 queries; 0.00% last-word overlap)
- 300 tasks -> val_seen_TR:
    * 10 rows _00.._09 -> train_and_val_seen_support (3,000 rows)
    * 3 rows _10.._12 -> val_seen_query (900 queries)
- 28,150 tasks -> train_full (all 13 rows)

Test-Weighted CV = 0.9043 * Unseen_T_6shot_Acc@2 + 0.0957 * Seen_TR_Acc@2
"""

import os
import hashlib
import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
OUT_PATH = os.path.join(DATA_DIR, "folds_seed42.parquet")


def build_folds(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    test_tr_tasks = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    all_train_tasks = sorted(train_df["task_id"].unique())
    assert len(all_train_tasks) == 30600, f"Expected 30600 train tasks, got {len(all_train_tasks)}"
    assert len(test_tr_tasks) == 150, f"Expected 150 TR test tasks, got {len(test_tr_tasks)}"
    assert test_tr_tasks.issubset(set(all_train_tasks)), "Missing TR tasks in train!"

    non_tr_tasks = np.array([t for t in all_train_tasks if t not in test_tr_tasks])
    rng.shuffle(non_tr_tasks)

    val_unseen_tasks = set(non_tr_tasks[:2000])
    val_seen_tasks = set(non_tr_tasks[2000:2300])
    train_full_tasks = set(non_tr_tasks[2300:])

    # Deterministic 6-of-8 support selection for each val_unseen_T task
    val_support_indices = {}
    for tid in sorted(val_unseen_tasks):
        chosen = set(rng.choice(8, size=6, replace=False).tolist())
        val_support_indices[tid] = chosen

    row_idx = train_df["row_id"].str.split("_").str[-1].astype(int).values
    task_ids = train_df["task_id"].values

    split_group = []
    row_role = []

    for tid, ridx in zip(task_ids, row_idx):
        if tid in test_tr_tasks:
            split_group.append("train_tr_test")
            row_role.append("train")
        elif tid in val_unseen_tasks:
            split_group.append("val_unseen_T")
            if ridx <= 7:
                if ridx in val_support_indices[tid]:
                    row_role.append("val_support")
                else:
                    row_role.append("val_unused")
            else:
                row_role.append("val_query")
        elif tid in val_seen_tasks:
            split_group.append("val_seen_TR")
            if ridx <= 9:
                row_role.append("train_and_val_seen_support")
            else:
                row_role.append("val_seen_query")
        else:
            split_group.append("train_full")
            row_role.append("train")

    folds = pd.DataFrame({
        "task_id": train_df["task_id"].values,
        "row_id": train_df["row_id"].values,
        "row_idx": row_idx,
        "split_group": split_group,
        "row_role": row_role,
    })

    # Zero-leakage assertions
    tr_tids = set(folds.loc[folds["row_role"].isin(["train", "train_and_val_seen_support"]), "task_id"])
    vu_tids = set(folds.loc[folds["split_group"] == "val_unseen_T", "task_id"])
    assert len(tr_tids & vu_tids) == 0, "LEAKAGE: val_unseen_T overlaps with train tasks!"
    assert len(test_tr_tasks & vu_tids) == 0, "LEAKAGE: test TR tasks in val_unseen_T!"
    assert (folds["row_role"] == "val_query").sum() == 10000
    assert (folds["row_role"] == "val_support").sum() == 12000
    assert (folds["row_role"] == "val_seen_query").sum() == 900

    return folds


def main():
    train_df = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    test_df = pd.read_csv(TEST_PATH, keep_default_na=False)
    folds = build_folds(train_df, test_df, seed=SEED)
    folds.to_parquet(OUT_PATH, index=False)

    with open(OUT_PATH, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()

    print(f"Saved {OUT_PATH} (MD5: {md5})")
    print("\nSplit group x row_role counts:")
    print(folds.groupby(["split_group", "row_role"]).size())

    # Verify 0% last-word overlap on val_unseen_T
    merged = train_df.merge(folds[["row_id", "row_role"]], on="row_id")
    vu_sup = merged[merged["row_role"] == "val_support"].groupby("task_id")["input"].apply(
        lambda s: set(w for sent in s for w in sent.split(" "))
    ).to_dict()
    vu_q = merged[merged["row_role"] == "val_query"]
    hits = sum(r["input"].split(" ")[-1] in vu_sup[r["task_id"]] for _, r in vu_q.iterrows())
    print(f"\nval_unseen_T last-word overlap with 6-shot support: {hits}/{len(vu_q)} ({100*hits/len(vu_q):.4f}%)")


if __name__ == "__main__":
    main()
