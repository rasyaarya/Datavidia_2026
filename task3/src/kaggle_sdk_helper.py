#!/usr/bin/env python3
"""
Kaggle SDK Kernel Manager using ~/.kaggle/access_token (kagglesdk).
Supports: push, status, logs, output, submissions.
Never auto-submits to competitions (Zero Auto-Submit).
"""
import argparse
import json
import os
import sys
import urllib.request

from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
    ApiSaveKernelRequest,
)
from kagglesdk.competitions.types.competition_api_service import (
    ApiListSubmissionsRequest,
)


def get_client():
    token_path = os.path.expanduser("~/.kaggle/access_token")
    if not os.path.isfile(token_path):
        raise FileNotFoundError(f"Missing Kaggle access token at {token_path}")
    token = open(token_path).read().strip()
    return KaggleClient(api_token=token)


def cmd_push(args):
    folder = args.folder
    meta_path = os.path.join(folder, "kernel-metadata.json")
    with open(meta_path) as f:
        meta = json.load(f)
    code_path = os.path.join(folder, meta["code_file"])
    with open(code_path) as f:
        script_body = f.read()

    def as_bool(v, default=False):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() == "true"
        return default

    with get_client() as client:
        req = ApiSaveKernelRequest()
        req.slug = meta["id"]
        req.new_title = meta.get("title")
        req.text = script_body
        req.language = meta.get("language", "python")
        req.kernel_type = meta.get("kernel_type", "script")
        req.is_private = as_bool(meta.get("is_private", True), True)
        req.enable_gpu = as_bool(meta.get("enable_gpu", True), True)
        req.enable_tpu = as_bool(meta.get("enable_tpu", False), False)
        req.enable_internet = as_bool(meta.get("enable_internet", False), False)
        req.dataset_data_sources = meta.get("dataset_sources", [])
        req.competition_data_sources = meta.get("competition_sources", [])
        req.kernel_data_sources = meta.get("kernel_sources", [])
        req.model_data_sources = meta.get("model_sources", [])
        req.category_ids = meta.get("keywords", [])
        if meta.get("machine_shape"):
            req.machine_shape = meta["machine_shape"]
        if args.timeout:
            req.session_timeout_seconds = int(args.timeout)
        res = client.kernels.kernels_api_client.save_kernel(req)
        if res.error:
            print(f"[ERROR] {res.error}", file=sys.stderr)
            sys.exit(1)
        print(f"[PUSHED] slug={meta['id']} | version={res.version_number} | url={res.url}")
        for attr in ("invalid_tags", "invalid_dataset_sources", "invalid_competition_sources", "invalid_kernel_sources"):
            val = getattr(res, attr, None)
            if val:
                print(f"[WARN] {attr}: {val}")


def cmd_status(args):
    user, slug = args.slug.split("/", 1)
    with get_client() as client:
        req = ApiGetKernelSessionStatusRequest()
        req.user_name = user
        req.kernel_slug = slug
        res = client.kernels.kernels_api_client.get_kernel_session_status(req)
        print(f"{args.slug} | status={res.status} | failure={res.failure_message or 'none'}")


def cmd_logs(args):
    user, slug = args.slug.split("/", 1)
    with get_client() as client:
        req = ApiListKernelSessionOutputRequest()
        req.user_name = user
        req.kernel_slug = slug
        res = client.kernels.kernels_api_client.list_kernel_session_output(req)
        if not res.log:
            print("(no log output yet)")
            return
        entries = json.loads(res.log)
        for e in entries[-args.tail:]:
            print(f"[{e.get('time', 0):7.1f}s] {e.get('data', '').rstrip()}")


def cmd_output(args):
    user, slug = args.slug.split("/", 1)
    os.makedirs(args.out_dir, exist_ok=True)
    with get_client() as client:
        req = ApiListKernelSessionOutputRequest()
        req.user_name = user
        req.kernel_slug = slug
        res = client.kernels.kernels_api_client.list_kernel_session_output(req)
        files = res.files or []
        print(f"Found {len(files)} output file(s) for {args.slug}")
        for f in files:
            name = f.file_name
            if args.filter and args.filter not in name:
                continue
            dst = os.path.join(args.out_dir, name)
            os.makedirs(os.path.dirname(dst) or args.out_dir, exist_ok=True)
            print(f"  Downloading {name} -> {dst} ...")
            urllib.request.urlretrieve(f.url, dst)
            print(f"  Saved {dst} ({os.path.getsize(dst):,} bytes)")


def cmd_submissions(args):
    with get_client() as client:
        req = ApiListSubmissionsRequest()
        req.competition_name = args.competition
        req.page_size = 20
        res = client.competitions.competition_api_client.list_submissions(req)
        for s in (res.submissions or []):
            print(f"ref={s.ref} | date={s.date} | status={s.status} | public={s.public_score} | desc={s.description}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push")
    p_push.add_argument("folder")
    p_push.add_argument("--timeout", type=int, default=None)
    p_push.set_defaults(func=cmd_push)

    p_st = sub.add_parser("status")
    p_st.add_argument("slug")
    p_st.set_defaults(func=cmd_status)

    p_lg = sub.add_parser("logs")
    p_lg.add_argument("slug")
    p_lg.add_argument("--tail", type=int, default=30)
    p_lg.set_defaults(func=cmd_logs)

    p_out = sub.add_parser("output")
    p_out.add_argument("slug")
    p_out.add_argument("--out_dir", required=True)
    p_out.add_argument("--filter", default=None)
    p_out.set_defaults(func=cmd_output)

    p_sub = sub.add_parser("submissions")
    p_sub.add_argument("--competition", default="task-3-datavidia-11-0")
    p_sub.set_defaults(func=cmd_submissions)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
