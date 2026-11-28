#!/usr/bin/env python3
"""
Apply explicit human-authored CLUSTER_TO_CLASS dictionary (FAQ #7 compliant)
to the frozen model-generated clusters in exp08_cca24_clusters.parquet.

Rules strictly enforced:
  - Mapping is strictly 1 class per cluster (zero per-sample overrides).
  - All 6 valid classes must be present.
  - Verifies 3,180 rows, 0 NaN, exact ID order, and prints MD5 hash.
"""

import sys
import json
import hashlib
from pathlib import Path
import pandas as pd

VALID_CLASSES = {"Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"}
DATA = Path("/mnt/windows/datavidia_task2_data")
CLU_PATH = DATA / "exp08_cca24_clusters.parquet"
REF_PATH = DATA / "raw_task2" / "sample_submission.csv"
OUT_PATH = DATA / "submissions" / "exp08_cca24_faq7_mapped.csv"


def apply_mapping(cluster_to_class: dict[int, str], out_path: Path = OUT_PATH):
    df = pd.read_parquet(CLU_PATH)
    ref = pd.read_csv(REF_PATH)
    assert (df["Id"].values == ref["Id"].values).all(), "ID order mismatch!"

    clusters = sorted(df["cluster"].unique().tolist())
    assert set(cluster_to_class.keys()) == set(clusters), f"Missing clusters: {set(clusters) - set(cluster_to_class.keys())}"
    bad = set(cluster_to_class.values()) - VALID_CLASSES
    assert not bad, f"Invalid class names: {bad}"

    sub = pd.DataFrame({
        "Id": df["Id"],
        "Phenomenon": df["cluster"].map(cluster_to_class),
    })
    assert len(sub) == 3180 and sub.isna().sum().sum() == 0
    sub.to_csv(out_path, index=False)
    md5_h = hashlib.md5(out_path.read_bytes()).hexdigest()
    pcts = (sub["Phenomenon"].value_counts(normalize=True) * 100).round(2).to_dict()
    print(f"[PASS] Saved {out_path} | rows=3180 | 0 NaN | ID-order=EXACT | MD5={md5_h}")
    print(f"       Class %: {pcts}")
    return out_path, md5_h


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python apply_cluster_map.py '<json_dict_or_path>'")
        sys.exit(1)
    arg = sys.argv[1]
    raw = json.loads(Path(arg).read_text()) if Path(arg).exists() else json.loads(arg)
    cmap = {int(k): str(v) for k, v in raw.items()}
    apply_mapping(cmap)
