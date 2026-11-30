#!/usr/bin/env python3
"""Last-gate submission guard for Datavidia Task 3.

Absolute rule: never submit at or after 06:59 Asia/Jakarta.
Submits the champion candidate only when no submission exists at 06:50-06:58.
"""
import csv
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

COMP = "task-3-datavidia-11-0"
API = "https://www.kaggle.com/api/v1"
TOKEN_PATH = "/home/rasyaarya/.kaggle/access_token"
CANDIDATE = "/home/rasyaarya/lomba/datsci/datavidia/Datavidia_2026/task3/submissions/exp04v2_causal_30ep_tta4.csv"
EXPECTED_MD5 = "5b00023e3de77b9242d939b2b52ddea8"
LOG_PATH = "/home/rasyaarya/lomba/datsci/datavidia/Datavidia_2026/task3/gate_submit.log"
TZ = ZoneInfo("Asia/Jakarta")
WINDOW_START = time(6, 50)
HARD_CUTOFF = time(6, 59)
MESSAGE = "EXP-04v2 Causal Meta 10L d384 20ep + 4xTTA | TW-CV 0.71645 | MD5 " + EXPECTED_MD5


def log(msg):
    line = f"{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')} WIB | {msg}"
    print(line)
    try:
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def request(url, headers, data=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read()


def form(fields, boundary):
    parts = []
    for key, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
        )
    parts.append(f"--{boundary}--\r\n")
    return "".join(parts).encode()


def validate(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise ValueError("candidate missing or empty")
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != EXPECTED_MD5:
        raise ValueError(f"MD5 mismatch: {h.hexdigest()}")
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["row_id", "pred_1", "pred_2"]:
        raise ValueError(f"bad header: {rows[0] if rows else None}")
    if len(rows) - 1 != 4700:
        raise ValueError(f"bad row count: {len(rows) - 1}")
    for row in rows[1:]:
        if len(row) != 3 or not re.fullmatch(r"[a-z]+", row[1]) or not re.fullmatch(r"[a-z]+", row[2]) or row[1] == row[2]:
            raise ValueError(f"bad prediction row: {row}")
    return os.path.getsize(path)


def main():
    check_only = "--check-only" in sys.argv
    now_t = datetime.now(TZ).time()
    log(f"started (check_only={check_only}, now={now_t.strftime('%H:%M:%S')})")

    if not check_only:
        if now_t >= HARD_CUTOFF:
            log("ABORT: absolute cutoff reached (>= 06:59); no submission attempt")
            return
        if now_t < WINDOW_START:
            log("SKIP: before 06:50; no submission attempt")
            return

    token = open(TOKEN_PATH).read().strip()
    auth = {"Authorization": "Bearer " + token}

    status, body = request(f"{API}/competitions/submissions/list/{COMP}", auth)
    subs = json.loads(body)
    if subs:
        s = subs[0]
        log(f"SKIP: submission already exists (id={s.get('ref') or s.get('url')}, "
            f"date={s.get('date')}, score={s.get('publicScore')}, status={s.get('status')})")
        return
    log("no submission found")

    size = validate(CANDIDATE)
    log(f"candidate validated: {CANDIDATE} ({size} bytes, MD5 {EXPECTED_MD5})")

    if check_only:
        log("check-only mode: no submission attempted")
        return

    if datetime.now(TZ).time() >= HARD_CUTOFF:
        log("ABORT: crossed cutoff during validation; no submission attempt")
        return

    lm = int(os.path.getmtime(CANDIDATE))
    b1 = "gateurlboundary"
    url = f"{API}/competitions/{COMP}/submissions/url/{size}/{lm}"
    status, body = request(url, {**auth, "Content-Type": f"multipart/form-data; boundary={b1}"},
                           data=form({"fileName": os.path.basename(CANDIDATE)}, b1), method="POST")
    up = json.loads(body)
    create_url, blob_token = up["createUrl"], up["token"]
    log(f"upload URL obtained (HTTP {status})")

    with open(CANDIDATE, "rb") as f:
        status, _ = request(create_url, {}, data=f.read(), method="PUT")
    if status not in (200, 201, 204):
        raise RuntimeError(f"upload failed HTTP {status}")
    log(f"file uploaded (HTTP {status})")

    if datetime.now(TZ).time() >= HARD_CUTOFF:
        log("ABORT: crossed cutoff after upload; no create-submission call")
        return

    b2 = "gatesubmitboundary"
    status, body = request(f"{API}/competitions/submissions/submit/{COMP}",
                           {**auth, "Content-Type": f"multipart/form-data; boundary={b2}"},
                           data=form({"blobFileTokens": blob_token, "submissionDescription": MESSAGE}, b2),
                           method="POST")
    log(f"submit call HTTP {status}: {body.decode('utf-8', 'replace')[:300]}")

    status, body = request(f"{API}/competitions/submissions/list/{COMP}", auth)
    subs = json.loads(body)
    log(f"post-submit check: {len(subs)} submission(s); "
        f"latest={json.dumps(subs[0], ensure_ascii=False)[:300] if subs else 'NONE'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)
