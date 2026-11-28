#!/usr/bin/env python3
"""
Quota-Guarded Last-15-Minute Auto-Submit for Datavidia 11.0 Task 2.
STRICT SAFETY INVARIANTS:
  1. Only runs inside the exact 23:40 - 23:55 UTC window (06:40 - 06:55 WIB) of --target-utc-date.
     HARD ABORTS at >= 23:55 UTC or on any other UTC date so it can NEVER touch next day's quota!
  2. Queries live Kaggle submission history for --target-utc-date to compute exact remaining = max(0, 3 - used_today).
  3. Never submits more than `remaining` files, never exceeds 3/day, never re-submits an already-submitted file.
  4. Runs verify_submission.py before every submit.
"""

import io
import sys
import json
import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from verify_submission import verify_submission

KAGGLE_BIN = "/home/rasyaarya/.venvs/ml/bin/kaggle"
COMP = "task-2-datavidia-11-0"
SUB_DIR = Path("/mnt/windows/datavidia_task2_data/submissions")
LOG_PATH = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/logs/auto_submit_guard.log")

# Priority queue of verified candidate submissions (highest priority first)
# NOTE: exp12_coral_d4_sat_k12_balanced.csv REMOVED after 4-branch audit proved negative Sil in all 4 indep. backbones + 0.874 nonlinear noise AUC + 4.4x cloud dumping.
CANDIDATE_QUEUE = [
    ("exp18_v6_hybrid_sinkhorn_k6.csv", "EXP18 MODIFIKASI V6 VICReg + 4-BB Surgical Noise CORAL + Sinkhorn K=6"),
    ("exp16_cleancore_k6_faq7.csv", "EXP16 Clean-Core K=6 DINOv3-SAT+Reg4 Transductive + FAQ#7 Human Naming"),
    ("exp06d_structconsensus_hyb20_imp15.csv", "EXP06D Structural Consensus (4-BB + V3 Change-Attended + Same-Img Physics)"),
]


def log(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def get_submissions_df() -> pd.DataFrame:
    res = subprocess.run(
        [KAGGLE_BIN, "competitions", "submissions", "-c", COMP, "--csv"],
        capture_output=True, text=True, check=True,
    )
    return pd.read_csv(io.StringIO(res.stdout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-utc-date", required=True, help="Exact UTC date YYYY-MM-DD (e.g. 2026-11-27)")
    ap.add_argument("--dry-run", action="store_true", help="Check quota & queue without submitting")
    args = ap.parse_args()

    now_utc = datetime.now(timezone.utc)
    today_utc = now_utc.strftime("%Y-%m-%d")

    # Hard time-window guard (unless dry-run)
    in_window = (today_utc == args.target_utc_date) and (now_utc.hour == 23) and (40 <= now_utc.minute <= 54)
    if not args.dry_run and not in_window:
        log(f"ABORT: Outside strict pre-reset window (23:40-23:54 UTC on {args.target_utc_date}). Current={now_utc.isoformat()}")
        return

    df_sub = get_submissions_df()
    used_today = int(df_sub["date"].astype(str).str.startswith(args.target_utc_date).sum())
    already_files = set(df_sub["fileName"].astype(str).tolist())
    remaining = max(0, 3 - used_today)
    log(f"Live quota check ({args.target_utc_date} UTC): used={used_today}/3, remaining={remaining}, dry_run={args.dry_run}")

    if remaining == 0:
        log("No quota remaining today. Exiting cleanly.")
        return

    submitted_now = 0
    for fname, desc in CANDIDATE_QUEUE:
        if submitted_now >= remaining:
            break
        # Re-check UTC clock before every single submit to guarantee zero spillover past 23:55 UTC!
        now_check = datetime.now(timezone.utc)
        if not args.dry_run and not (now_check.strftime("%Y-%m-%d") == args.target_utc_date and now_check.hour == 23 and now_check.minute < 55):
            log(f"HARD STOP before submit: clock reached {now_check.isoformat()} (protecting next day's quota).")
            break

        fpath = SUB_DIR / fname
        if not fpath.exists():
            log(f"SKIP (not found): {fname}")
            continue
        if fname in already_files:
            log(f"SKIP (already submitted): {fname}")
            continue

        info = verify_submission(fpath)
        if args.dry_run:
            log(f"[DRY-RUN] Would submit #{submitted_now+1}/{remaining}: {fname} (MD5={info['md5'][:12]})")
            submitted_now += 1
            continue

        msg = f"{desc} | MD5={info['md5'][:12]} | Auto-submit last-15m quota guard"
        log(f"SUBMITTING #{submitted_now+1}/{remaining}: {fname} ...")
        res = subprocess.run(
            [KAGGLE_BIN, "competitions", "submit", "-c", COMP, "-f", str(fpath), "-m", msg],
            capture_output=True, text=True,
        )
        log(f"Submit exit={res.returncode} | stdout={res.stdout.strip()} | stderr={res.stderr.strip()}")
        if res.returncode == 0:
            submitted_now += 1
            already_files.add(fname)

    log(f"DONE: submitted_now={submitted_now} / remaining={remaining}.")


if __name__ == "__main__":
    main()
