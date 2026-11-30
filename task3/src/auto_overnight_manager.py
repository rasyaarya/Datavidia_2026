import os
import sys
import time
import json
import glob
import hashlib
import subprocess
import pandas as pd
from datetime import datetime
import zoneinfo

TZ = zoneinfo.ZoneInfo("Asia/Jakarta")

def log(msg):
    now_str = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S WIB")
    print(f"[{now_str}] {msg}", flush=True)

def run_cmd(cmd):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return res.returncode, res.stdout, res.stderr

def check_kaggle_infer():
    code, out, _ = run_cmd("/home/rasyaarya/.venvs/ml/bin/kaggle kernels status syaaaja/datavidia26-task3-exp07-infer")
    log(f"Kaggle infer status: {out.strip()}")
    if 'COMPLETE' in out:
        log("Downloading exp07_infer outputs...")
        os.makedirs("Datavidia_2026/task3/oof", exist_ok=True)
        run_cmd("/home/rasyaarya/.venvs/ml/bin/kaggle kernels output syaaaja/datavidia26-task3-exp07-infer -p Datavidia_2026/task3/oof")
        if os.path.exists("Datavidia_2026/task3/oof/exp07_test_beams.csv"):
            log("Downloaded exp07_test_beams.csv successfully!")
            return True
    return False

def check_colab_drive_exp08():
    drive_dir = "/mnt/windows/datavidia_task3_data/models/exp08"
    # Also check local or other mount
    candidates = [
        "/mnt/windows/datavidia_task3_data/models/exp08",
        "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/models/exp08"
    ]
    for d in candidates:
        if os.path.exists(d):
            subs = glob.glob(f"{d}/*.csv")
            if subs:
                log(f"Found Colab exp08 candidate files in {d}: {subs}")
                return subs
    return []

def main():
    log("Auto Overnight Manager started. Target deadline: 06:50 WIB.")
    
if __name__ == "__main__":
    main()
