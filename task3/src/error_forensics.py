#!/usr/bin/env python3
"""
Error Forensics for Datavidia 11.0 Task 3.
Analyzes OOF predictions to find weakest slices:
- Breakdown by n_words (1..7)
- Breakdown by target word length and length diff (len(out) - len(in))
- Breakdown by machine taxonomy (same-len vs expanding vs shrinking)
- Character edit distance of near-misses (1-char off vs totally wrong)
- Top worst failure examples with full support context
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

DATA_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
FOLDS_PATH = os.path.join(DATA_DIR, "folds_seed42.parquet")


def edit_dist(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def run_forensics(oof_path: str):
    oof = pd.read_csv(oof_path, keep_default_na=False)
    train = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    folds = pd.read_parquet(FOLDS_PATH)

    df = oof.merge(train[["row_id", "task_id", "input", "output"]], on="row_id", how="inner")
    df = df.merge(folds[["row_id", "split_group", "row_role"]], on="row_id", how="inner")
    df["in_last"] = df["input"].str.split(" ").str[-1]
    df["target"] = df["output"].str.split(" ").str[-1]
    df["n_words"] = df["input"].str.split(" ").str.len()
    df["len_diff"] = df["target"].str.len() - df["in_last"].str.len()
    df["hit1"] = (df["pred_1"].str.strip() == df["target"]).astype(int)
    df["hit2"] = ((df["pred_1"].str.strip() == df["target"]) | (df["pred_2"].str.strip() == df["target"])).astype(int)

    # Check if target appears in top-6 beams (oracle beam recall!)
    if "cands" in df.columns:
        hit_beam = []
        for cjson, tgt in zip(df["cands"], df["target"]):
            try:
                cands = [x[0] for x in json.loads(cjson)]
                hit_beam.append(int(tgt in cands))
            except Exception:
                hit_beam.append(0)
        df["hit_beam"] = hit_beam

    vu = df[df["row_role"] == "val_query"].copy()
    print(f"=== ERROR FORENSICS: {os.path.basename(oof_path)} (Unseen T n={len(vu)}) ===")
    print(f"Overall Unseen T: Acc@1={vu['hit1'].mean():.5f} | Acc@2={vu['hit2'].mean():.5f}" +
          (f" | Beam@6 Recall={vu['hit_beam'].mean():.5f}" if "hit_beam" in vu else ""))

    print("\n1. Breakdown by query sentence length (n_words):")
    for nw, g in vu.groupby("n_words"):
        extra = f" | Beam@6={g['hit_beam'].mean():.4f}" if "hit_beam" in g else ""
        print(f"  n_words={nw} (n={len(g):4d}): Acc@1={g['hit1'].mean():.4f} | Acc@2={g['hit2'].mean():.4f}{extra}")

    print("\n2. Breakdown by length diff (len(target) - len(in_last)):")
    vu["diff_bin"] = pd.cut(vu["len_diff"], bins=[-20, -1, 0, 1, 2, 20], labels=["shrink(<0)", "same(0)", "+1", "+2", "+3.."])
    for db, g in vu.groupby("diff_bin", observed=False):
        print(f"  diff={str(db):12s} (n={len(g):4d}): Acc@1={g['hit1'].mean():.4f} | Acc@2={g['hit2'].mean():.4f}")

    # Edit distance on misses
    misses = vu[vu["hit2"] == 0]
    if len(misses) > 0:
        eds = [min(edit_dist(p1, t), edit_dist(p2, t)) for p1, p2, t in zip(misses["pred_1"], misses["pred_2"], misses["target"])]
        ed_s = pd.Series(eds)
        print(f"\n3. Miss Analysis (n={len(misses)} misses): "
              f"1-char off={(ed_s==1).mean()*100:.1f}%, 2-char off={(ed_s==2).mean()*100:.1f}%, >=3-char off={(ed_s>=3).mean()*100:.1f}%")
        print("\n4. Sample Misses (first 15):")
        for _, r in misses.head(15).iterrows():
            print(f"  [{r['row_id']}] nw={r['n_words']} in_last={r['in_last']:10s} tgt={r['target']:12s} "
                  f"p1={r['pred_1']:12s} p2={r['pred_2']:12s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("oof_path", type=str)
    args = ap.parse_args()
    run_forensics(args.oof_path)
