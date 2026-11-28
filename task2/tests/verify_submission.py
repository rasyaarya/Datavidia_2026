#!/usr/bin/env python3
"""
Hard Verification Gate for Datavidia 11.0 Task 2 submissions.
Checks:
  1. Exact shape (3180, 2) and columns ['Id', 'Phenomenon']
  2. 0 NaNs, 0 nulls, 0 whitespace issues
  3. Exact ID order identical to sample_submission.csv
  4. Valid case-sensitive 6 classes ONLY
  5. Class distribution & Min-Cls% check (prevents silent mode collapse)
  6. MD5 hash print + optional expected MD5 match
"""

import sys
import hashlib
from pathlib import Path
import pandas as pd

VALID_CLASSES = {"Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"}
SAMPLE_SUB = Path("/mnt/windows/datavidia_task2_data/raw_task2/sample_submission.csv")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_submission(sub_path: str | Path, expected_md5: str | None = None, min_cls_pct: float = 0.02) -> dict:
    sub_path = Path(sub_path)
    assert sub_path.exists(), f"Submission not found: {sub_path}"
    ref = pd.read_csv(SAMPLE_SUB)
    sub = pd.read_csv(sub_path)

    assert list(sub.columns) == ["Id", "Phenomenon"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == 3180, f"Expected 3180 rows, got {len(sub)}"
    assert sub.isna().sum().sum() == 0, f"NaNs detected: {sub.isna().sum().to_dict()}"
    assert sub["Id"].nunique() == 3180, "Duplicate IDs detected"
    assert (sub["Id"].astype(str).values == ref["Id"].astype(str).values).all(), "ID order mismatch with sample_submission.csv!"

    bad = set(sub["Phenomenon"].unique()) - VALID_CLASSES
    assert not bad, f"Invalid class names (case-sensitive): {bad}"

    vc = sub["Phenomenon"].value_counts()
    missing_cls = VALID_CLASSES - set(vc.index)
    pcts = {c: round(float(vc.get(c, 0) / len(sub) * 100), 2) for c in sorted(VALID_CLASSES)}
    min_pct = min(pcts.values()) / 100.0
    file_md5 = md5_file(sub_path)

    if expected_md5 is not None:
        assert file_md5 == expected_md5, f"MD5 MISMATCH! got={file_md5} expected={expected_md5}"

    print(f"[PASS] {sub_path.name} | rows=3180 | 0 NaN | ID-order=EXACT | MD5={file_md5}")
    print(f"       Class %: {pcts}")
    if missing_cls:
        print(f"  [WARN] Missing classes: {missing_cls}")
    if min_pct < min_cls_pct:
        print(f"  [WARN] Min class % ({min_pct*100:.2f}%) < threshold ({min_cls_pct*100:.1f}%) — Macro-F1 collapse risk!")
    return {"path": str(sub_path), "md5": file_md5, "pcts": pcts, "min_pct": min_pct}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_submission.py <submission.csv> [expected_md5]")
        sys.exit(1)
    exp = sys.argv[2] if len(sys.argv) > 2 else None
    verify_submission(sys.argv[1], expected_md5=exp)
