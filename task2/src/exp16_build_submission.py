#!/usr/bin/env python3
"""
Apply FAQ #7 Human Cluster-Level Naming Dictionary to EXP-16 (C1_pure_chg_sat_reg, K=6)
and verify the resulting submission with verify_submission.py.

Mapping rationale (100% per-cluster, zero per-sample edits, zero LB probing):
  0 -> Volcano    (23.6%): Human visually confirmed lava/ash covering slopes & villages (5/8); highest ash_contrast (+0.034).
  1 -> Hurricane  (21.6%): Human observed forest/vegetation brown scars & storm defoliation; 2nd deepest exg_contrast (-0.012) + wet (+0.021).
  2 -> Explosion  ( 9.4%): Smallest remaining cluster (9.4%) after 5 stronger disaster classes assigned.
  3 -> Fire       (14.7%): Highest char_contrast (+0.038), deepest exg_contrast (-0.013), driest water_contrast (-0.003); human saw dark mass with reddish edge.
  4 -> Tsunami    (11.2%): Human visually confirmed coastal mud/destroyed buildings & debris near water; highest water_contrast (+0.035) & anomaly (0.655).
  5 -> Earthquake (19.4%): Human observed urban/village areas with blue refugee tents/tarps; 19.4% aligns with Gate 5 Earthquake prior (16%-28%).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from verify_submission import verify_submission

DATA = Path("/mnt/windows/datavidia_task2_data")
MOD_DIR = DATA / "models" / "exp16_cleancore_k6"
SUB_PATH = DATA / "submissions" / "exp16_cleancore_k6_faq7.csv"

CLUSTER_TO_CLASS = {
    0: "Volcano",
    1: "Hurricane",
    2: "Explosion",
    3: "Fire",
    4: "Tsunami",
    5: "Earthquake",
}


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    pred_df = pd.read_parquet(MOD_DIR / "exp16_k6_predictions.parquet")
    assert (ref["Id"].values == pred_df["Id"].values).all(), "ID order mismatch!"

    sub = pd.DataFrame({
        "Id": pred_df["Id"].values,
        "Phenomenon": [CLUSTER_TO_CLASS[int(c)] for c in pred_df["cluster"].values],
    })
    sub.to_csv(SUB_PATH, index=False)
    info = verify_submission(SUB_PATH)
    print(f"Verified submission: {SUB_PATH}")
    print(f"MD5: {info['md5']}")
    print("Class distribution:")
    vc = sub["Phenomenon"].value_counts()
    for cls, cnt in vc.items():
        print(f"  {cls:12s}: {cnt:4d} ({cnt/len(sub)*100:5.1f}%)")


if __name__ == "__main__":
    main()
