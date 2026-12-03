#!/usr/bin/env python3
"""
ENC-06 Fast Standalone Test-First + OOF Iterative Mask-Predict Inference
100% Pure Encoder-Only (is_causal=False, ZERO Decoder).
Loads enc06_last.pt (EMA weights, Ep 5+) or enc06_best.pt and runs:
  1. TEST Inference FIRST (M=4 TTA x T=4 steps, bs=16, Top-16)
  2. FULL OOF Inference (M=3 TTA x T=4 steps, bs=16, Top-16)
"""
import argparse
import hashlib
import os
import sys
import time
from collections import defaultdict

import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import train_enc06 as m6
import train_enc04 as m4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="enc06_last.pt")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--test-tta", type=int, default=4)
    ap.add_argument("--oof-tta", type=int, default=3)
    ap.add_argument("--n-steps", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--skip-oof", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    m4.seed_everything(m6.TRAIN_SEED)
    t0 = time.time()
    data_dir = m4.find_data_dir()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16

    print(
        f"ENC-06 Standalone Iterative Mask-Predict Inference | ckpt={args.ckpt} | dev={device} | "
        f"AMP={amp_dtype} | T={args.n_steps} | test_tta={args.test_tta} oof_tta={args.oof_tta} bs={args.bs}",
        flush=True,
    )

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = m4.build_folds(train_df, test_df, seed=m4.FOLD_SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    vu_sup = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "val_support", "task_id"],
        merged.loc[merged["row_role"] == "val_support", "input"],
        merged.loc[merged["row_role"] == "val_support", "output"],
    ):
        vu_sup[tid].append((inp, out))
    val_unseen = [
        (r["row_id"], r["input"], vu_sup[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_query"].iterrows()
    ]

    vs_sup = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "task_id"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "input"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "output"],
    ):
        vs_sup[tid].append((inp, out))
    val_seen = [
        (r["row_id"], r["input"], vs_sup[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_seen_query"].iterrows()
    ]

    test_sup = defaultdict(list)
    for _, r in test_df[test_df["role"] == "support"].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tr_ids = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df["task_id"].isin(tr_ids)].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tq_map = {
        r["row_id"]: (r["row_id"], r["input"], test_sup[r["task_id"]], "")
        for _, r in test_df[test_df["role"] == "query"].iterrows()
    }
    test_items = [tq_map[rid] for rid in sub_sample["row_id"]]

    model = m4.RichEDAPureCTCEncoder(
        vocab_size=m4.VOCAB_SIZE, out_classes=m4.OUT_CLASSES,
        d_model=m4.CFG["d_model"], n_heads=m4.CFG["n_heads"], d_ff=m4.CFG["d_ff"],
        n_layers=m4.CFG["n_layers"], dropout=0.0, max_len=m4.CFG["max_seq_len"] + 256,
    )
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(st, dict) and "model" in st:
        ep = st.get("epoch", "?")
        st = st.get("ema", st["model"])
        print(f"Loaded EMA weights from {args.ckpt} (epoch={ep})", flush=True)
    model.load_state_dict(st)
    model.to(device).eval()

    print(f"[PRIORITY 1] Running TEST Iterative Mask-Predict FIRST (4,700 queries, M={args.test_tta} x T={args.n_steps}, bs={args.bs}, Top-{args.top_k})...", flush=True)
    test_raw = m6.run_iterative_maskpredict_tta(
        model, test_items, n_tta=args.test_tta, n_steps=args.n_steps,
        batch_size=args.bs, beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="TEST"
    )
    test_df_out, _, _, _, fbt = m6.aggregate_mlm_tta(test_raw, test_items, top_k=args.top_k)
    beams_path = os.path.join(args.out_dir, "enc06_test_beams.csv")
    sub_path = os.path.join(args.out_dir, "enc06_test_sub.csv")
    test_df_out.to_csv(beams_path, index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv(sub_path, index=False)
    md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
    print(f"SAVED {sub_path} | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | fb={100*fbt:.2f}% | MD5={md5} | elap={(time.time()-t0)/60:.1f}m", flush=True)

    if not args.skip_oof:
        print(f"[PRIORITY 2] Running FULL OOF Iterative Mask-Predict (10,900 queries, M={args.oof_tta} x T={args.n_steps}, bs={args.bs}, Top-{args.top_k})...", flush=True)
        oof_raw_u = m6.run_iterative_maskpredict_tta(
            model, val_unseen, n_tta=args.oof_tta, n_steps=args.n_steps,
            batch_size=args.bs, beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="OOF_U"
        )
        oof_raw_s = m6.run_iterative_maskpredict_tta(
            model, val_seen, n_tta=args.oof_tta, n_steps=args.n_steps,
            batch_size=args.bs, beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="OOF_S"
        )
        df_u, u1, u2, uk, fbu = m6.aggregate_mlm_tta(oof_raw_u, val_unseen, top_k=args.top_k)
        df_s, s1, s2, sk, fbs = m6.aggregate_mlm_tta(oof_raw_s, val_seen, top_k=args.top_k)
        tw2 = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
        tw1 = m4.W_UNSEEN_T * u1 + m4.W_SEEN_TR * s1
        twk = m4.W_UNSEEN_T * uk + m4.W_SEEN_TR * sk
        oof_path = os.path.join(args.out_dir, "enc06_val_oof.csv")
        pd.concat([df_u, df_s], ignore_index=True).to_csv(oof_path, index=False)
        print("\n=== FINAL ENC-06 ITERATIVE MASK-PREDICT FULL CV ===", flush=True)
        print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f} | Top-{args.top_k} Recall: {twk:.5f})", flush=True)
        print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
        print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)
        print(f"Saved OOF -> {oof_path} | total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
