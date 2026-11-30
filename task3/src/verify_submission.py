#!/usr/bin/env python3
"""
Universal Submission Verifier & Official Test-Weighted Accuracy@2 Evaluator
for Datavidia 11.0 Task 3.
"""

import os
import re
import sys
import hashlib
import argparse
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
SAMPLE_SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
FOLDS_PATH = os.path.join(DATA_DIR, "folds_seed42.parquet")

W_UNSEEN_T = 4250.0 / 4700.0  # 0.9042553...
W_SEEN_TR = 450.0 / 4700.0    # 0.0957446...
VALID_CHAR_RE = re.compile(r"^[a-z]+$")


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_submission(sub_path: str, sample_sub_path: str = SAMPLE_SUB_PATH) -> dict:
    assert os.path.exists(sub_path), f"Submission not found: {sub_path}"
    sub = pd.read_csv(sub_path, keep_default_na=False)
    sample = pd.read_csv(sample_sub_path, keep_default_na=False)

    assert list(sub.columns) == ["row_id", "pred_1", "pred_2"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == len(sample) == 4700, f"Bad row count: {len(sub)} != 4700"
    assert sub["row_id"].nunique() == 4700, "Duplicate row_id!"
    assert set(sub["row_id"]) == set(sample["row_id"]), "row_id mismatch!"

    p1 = sub["pred_1"].astype(str).str.strip()
    p2 = sub["pred_2"].astype(str).str.strip()
    empty_p1 = int((p1 == "").sum())
    empty_p2 = int((p2 == "").sum())
    assert empty_p1 == 0 and empty_p2 == 0, f"Empty predictions found: p1={empty_p1}, p2={empty_p2}"

    non_az_p1 = int((~p1.str.match(VALID_CHAR_RE)).sum())
    non_az_p2 = int((~p2.str.match(VALID_CHAR_RE)).sum())
    distinct_rate = float((p1 != p2).mean())
    md5 = file_md5(sub_path)

    stats = {
        "path": sub_path,
        "rows": len(sub),
        "empty_p1": empty_p1,
        "empty_p2": empty_p2,
        "non_az_p1": non_az_p1,
        "non_az_p2": non_az_p2,
        "distinct_p1_p2_rate": distinct_rate,
        "p1_len_mean": float(p1.str.len().mean()),
        "p1_len_min": int(p1.str.len().min()),
        "p1_len_max": int(p1.str.len().max()),
        "md5": md5,
    }
    print(f"[VERIFIED] {os.path.basename(sub_path)} | rows={stats['rows']} | "
          f"distinct(p1!=p2)={100*distinct_rate:.2f}% | non_az=({non_az_p1},{non_az_p2}) | "
          f"len={stats['p1_len_mean']:.2f} [{stats['p1_len_min']}..{stats['p1_len_max']}] | MD5={md5}")
    return stats


def evaluate_oof(oof_path: str, train_path: str = TRAIN_PATH, folds_path: str = FOLDS_PATH) -> dict:
    oof = pd.read_csv(oof_path, keep_default_na=False)
    train = pd.read_csv(train_path, keep_default_na=False)
    folds = pd.read_parquet(folds_path)

    df = oof.merge(train[["row_id", "input", "output"]], on="row_id", how="inner")
    df = df.merge(folds[["row_id", "split_group", "row_role"]], on="row_id", how="inner")
    df["target"] = df["output"].str.split(" ").str[-1].str.strip()
    df["n_words"] = df["input"].str.split(" ").str.len()
    df["p1"] = df["pred_1"].astype(str).str.strip()
    df["p2"] = df["pred_2"].astype(str).str.strip()
    df["hit1"] = (df["p1"] == df["target"]).astype(float)
    df["hit2"] = ((df["p1"] == df["target"]) | (df["p2"] == df["target"])).astype(float)

    vu = df[df["row_role"] == "val_query"]
    vs = df[df["row_role"] == "val_seen_query"]

    res = {}
    res["unseen_T_n"] = len(vu)
    res["unseen_T_acc1"] = float(vu["hit1"].mean()) if len(vu) else 0.0
    res["unseen_T_acc2"] = float(vu["hit2"].mean()) if len(vu) else 0.0
    res["unseen_T_1w_acc2"] = float(vu[vu["n_words"] == 1]["hit2"].mean()) if len(vu) else 0.0
    res["unseen_T_mw_acc2"] = float(vu[vu["n_words"] > 1]["hit2"].mean()) if len(vu) else 0.0

    res["seen_TR_n"] = len(vs)
    res["seen_TR_acc1"] = float(vs["hit1"].mean()) if len(vs) else 0.0
    res["seen_TR_acc2"] = float(vs["hit2"].mean()) if len(vs) else 0.0

    res["test_weighted_acc2"] = W_UNSEEN_T * res["unseen_T_acc2"] + W_SEEN_TR * res["seen_TR_acc2"]
    res["test_weighted_acc1"] = W_UNSEEN_T * res["unseen_T_acc1"] + W_SEEN_TR * res["seen_TR_acc1"]

    print(
        f"[OOF EVAL] {os.path.basename(oof_path)}\n"
        f"  Test-Weighted CV Acc@2 : {res['test_weighted_acc2']:.5f} (Acc@1: {res['test_weighted_acc1']:.5f})\n"
        f"  Unseen T (6-shot, n={res['unseen_T_n']:5d}): Acc@2={res['unseen_T_acc2']:.5f} | Acc@1={res['unseen_T_acc1']:.5f} "
        f"| 1-word={res['unseen_T_1w_acc2']:.5f} | Multi-word={res['unseen_T_mw_acc2']:.5f}\n"
        f"  Seen TR (10-shot, n={res['seen_TR_n']:4d}): Acc@2={res['seen_TR_acc2']:.5f} | Acc@1={res['seen_TR_acc1']:.5f}"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=str, default=None)
    ap.add_argument("--oof", type=str, default=None)
    args = ap.parse_args()
    if args.sub:
        verify_submission(args.sub)
    if args.oof:
        evaluate_oof(args.oof)


if __name__ == "__main__":
    main()
