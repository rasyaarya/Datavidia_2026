#!/usr/bin/env python3
"""
ENC-04 Cooldown + Safe Test-First Inference (100% Pure Encoder-Only, Zero Decoder)
Fixes Red-Team Audit blindspots:
  1. 2-epoch fast cosine cooldown (lr: 1.5e-4 -> 1.5e-5, ema_decay=0.995) to anneal Ep33 weights
  2. Test Inference FIRST (batch_size=16 OOM-safe for TR 13-shot, M=12 TTA) saved immediately to Drive
  3. Unnormalized TTA probability mass (confident permutations outweigh uncertain ones)
  4. Top-16 candidates saved (beam_size=16) to eliminate tail clipping during ensembling/reranking
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import train_enc04 as m4


def stable_int_seed(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


@torch.no_grad()
def run_tta_worker_safe(
    model, items, n_tta=12, batch_size=16, beam_size=16, amp_dtype=torch.float16, device="cuda:0", tag="infer"
):
    model.eval()
    use_amp = str(device).startswith("cuda")
    sent_cache = {}
    def get_sup_enc(sin, sout):
        k = (sin, sout)
        v = sent_cache.get(k)
        if v is None:
            v = m4.encode_support_sentence_rich(sin, sout)
            sent_cache[k] = v
        return v

    tasks = []
    for rid, q_inp, sup_list, _ in items:
        qt, qd, qw, qm, last_rel, _ = m4.encode_query_ctc_target_focused(q_inp, out_last_word=None, n_slots=m4.N_SLOTS)
        n_sup = len(sup_list)
        rng = np.random.default_rng(stable_int_seed(f"enc04_tta_{rid}"))
        for p_i in range(n_tta):
            order = list(range(n_sup)) if p_i == 0 else rng.permutation(n_sup).tolist()
            toks = [m4.CLS_ID]; dfeats = [m4.SPEC_FEAT]; wvecs = [m4.ZERO_CONT]; wmap = [0]
            for j in order:
                st, sd, sw, sm = get_sup_enc(sup_list[j][0], sup_list[j][1])
                off = len(wvecs) - 1
                wvecs.extend(sw[1:])
                toks.extend(st); dfeats.extend(sd)
                wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in sm])
            sup_len = len(toks)
            off = len(wvecs) - 1
            wvecs.extend(qw[1:])
            toks.extend(qt); dfeats.extend(qd)
            wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in qm])
            last_abs = sup_len + last_rel
            tasks.append((rid, p_i, toks, dfeats, wvecs, wmap, sup_len, last_abs))

    # Sort by length for minimal padding; longest TR sequences run in small batches cleanly
    tasks.sort(key=lambda x: len(x[2]))
    per_rid_perms = defaultdict(lambda: [[] for _ in range(n_tta)])
    n_total = len(tasks)
    t_start = time.time()
    next_log = max(1, n_total // 8)

    for start in range(0, n_total, batch_size):
        chunk = tasks[start:start + batch_size]
        B = len(chunk)
        raw_max = max(len(c[2]) for c in chunk)
        max_t = ((raw_max + 7) // 8) * 8

        ids = torch.full((B, max_t), m4.PAD_ID, dtype=torch.long)
        dfeats = torch.zeros((B, max_t, m4.N_DISC_FEATS), dtype=torch.long)
        for f_i, sv in enumerate(m4.SPEC_FEAT):
            dfeats[:, :, f_i] = sv
        cfeats = torch.zeros((B, max_t, m4.CONT_DIM), dtype=torch.float16)
        pos = torch.zeros((B, max_t), dtype=torch.long)
        seg = torch.full((B, max_t), -1, dtype=torch.long)

        for i, (_, _, tk, df, wv, wm, sl, _) in enumerate(chunk):
            L = len(tk)
            ids[i, :L] = torch.tensor(tk, dtype=torch.long)
            dfeats[i, :L] = torch.tensor(df, dtype=torch.long)
            carr = np.asarray(wv, dtype=np.float32)
            cfeats[i, :L] = torch.from_numpy(carr[np.asarray(wm, dtype=np.int64)]).to(torch.float16)
            pos[i, :L] = torch.arange(L, dtype=torch.long)
            seg[i, :sl] = 0
            seg[i, sl:L] = 1

        ids = ids.to(device, non_blocking=True)
        dfeats = dfeats.to(device, non_blocking=True)
        cfeats = cfeats.to(device, non_blocking=True)
        pos = pos.to(device, non_blocking=True)
        attn_mask = m4.build_pure_bidirectional_mask(seg.to(device, non_blocking=True))

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(ids, dfeats, cfeats, pos, attn_mask)
        else:
            logits = model(ids, dfeats, cfeats, pos, attn_mask)

        for i, (rid, p_i, _, _, _, _, _, last_abs) in enumerate(chunk):
            slot_lp = F.log_softmax(logits[i, last_abs:last_abs + m4.N_SLOTS].float(), dim=-1).cpu().numpy()
            per_rid_perms[rid][p_i] = m4.ctc_prefix_beam_search(slot_lp, beam_size=beam_size, top_sym=8)

        done = min(n_total, start + B)
        if done >= next_log or done == n_total:
            elap = time.time() - t_start
            eta = elap * (n_total - done) / max(1, done)
            print(f"  [{tag}] {done}/{n_total} ({100.0*done/n_total:.1f}%) | elap={elap:.0f}s | eta={eta:.0f}s | max_t={max_t}", flush=True)
            next_log += max(1, n_total // 8)

    return per_rid_perms


def aggregate_tta_unnorm(per_rid_perms, items, top_k=16):
    """
    Unnormalized TTA probability mass aggregation:
    Each permutation contributes true CTC probability mass exp(lp) (not re-normalized to 1.0),
    so confident permutations naturally outweigh uncertain ones.
    """
    rows = []
    hit1 = hit2 = hitk = total = fb_cnt = 0
    for rid, _, _, tgt in items:
        perms = per_rid_perms[rid]
        n_valid = 0
        prob_sum = defaultdict(float)
        for b_list in perms:
            if not b_list:
                continue
            n_valid += 1
            w_lps = defaultdict(list)
            for w, lp in b_list:
                w_lps[w].append(lp)
            for w, lps in w_lps.items():
                mx = max(lps)
                lp_tot = mx + math.log(sum(math.exp(x - mx) for x in lps))
                prob_sum[w] += math.exp(min(0.0, lp_tot))

        denom = float(max(1, n_valid))
        ranked = sorted(((w, p / denom) for w, p in prob_sum.items()), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", 0.5), ("e", 0.1)]
            fb_cnt += 1
        elif len(ranked) == 1:
            fb_cnt += 1
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt else "a", 1e-6))

        p1, p2 = ranked[0][0], ranked[1][0]
        top_words = [w for w, _ in ranked[:top_k]]
        if tgt:
            total += 1
            if p1 == tgt:
                hit1 += 1
            if p1 == tgt or p2 == tgt:
                hit2 += 1
            if tgt in top_words:
                hitk += 1

        cands = [[w, round(math.log(max(p, 1e-12)), 5)] for w, p in ranked[:top_k]]
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps(cands)})

    return (
        pd.DataFrame(rows),
        hit1 / max(1, total),
        hit2 / max(1, total),
        hitk / max(1, total),
        fb_cnt / max(1, len(items)),
    )


def main():
    ap = argparse.ArgumentParser(description="ENC-04 Cooldown + Safe Test-First Inference")
    ap.add_argument("--ckpt-dir", default=".", help="Directory containing enc04_last.pt / enc04_best.pt")
    ap.add_argument("--out-dir", default=".", help="Directory to write cooled ckpt and test/oof CSVs")
    ap.add_argument("--cooldown-epochs", type=int, default=2, help="Number of fast cosine cooldown epochs (0=skip)")
    ap.add_argument("--cooldown-lr", type=float, default=1.5e-4, help="Starting LR for cooldown")
    ap.add_argument("--min-lr", type=float, default=1.5e-5, help="Ending LR for cooldown")
    ap.add_argument("--cooldown-ema", type=float, default=0.995, help="Faster EMA decay for cooldown")
    ap.add_argument("--test-tta", type=int, default=12, help="Number of TTA permutations for test")
    ap.add_argument("--oof-tta", type=int, default=8, help="Number of TTA permutations for OOF")
    ap.add_argument("--test-bs", type=int, default=16, help="Safe batch size for test inference")
    ap.add_argument("--oof-bs", type=int, default=16, help="Safe batch size for OOF inference")
    ap.add_argument("--top-k", type=int, default=16, help="Top-K candidates saved per query")
    ap.add_argument("--skip-oof", action="store_true", help="Skip OOF inference if only test is needed")
    ap.add_argument("--prefix", default="enc04_final", help="Output filename prefix")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    m4.seed_everything(m4.TRAIN_SEED + 100)
    t0 = time.time()

    data_dir = m4.find_data_dir()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16
    use_scaler = (amp_dtype == torch.float16 and device.startswith("cuda"))

    print(
        f"ENC-04 Cooldown & Safe Test-First Inference | data={data_dir} | dev={device} | AMP={amp_dtype} | "
        f"cooldown={args.cooldown_epochs}ep ({args.cooldown_lr:.1e}->{args.min_lr:.1e}, ema={args.cooldown_ema}) | "
        f"test_tta={args.test_tta} bs={args.test_bs} topK={args.top_k}",
        flush=True,
    )

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = m4.build_folds(train_df, test_df, seed=m4.FOLD_SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    # Build validation & test items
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

    last_ckpt = os.path.join(args.ckpt_dir, "enc04_last.pt")
    best_ckpt = os.path.join(args.ckpt_dir, "enc04_best.pt")
    cooled_best_ckpt = os.path.join(args.out_dir, "enc04_cooled_best.pt")
    selected_ckpt = best_ckpt

    # ================= PHASE 1: OPTIONAL FAST COSINE COOLDOWN =================
    if args.cooldown_epochs > 0:
        train_rows = merged[merged["row_role"].isin(["train", "train_and_val_seen_support"])]
        train_task_data = defaultdict(list)
        for tid, ridx, inp, out in zip(train_rows["task_id"], train_rows["row_idx"], train_rows["input"], train_rows["output"]):
            train_task_data[tid].append((int(ridx), inp, out))
        for tid in train_task_data:
            train_task_data[tid].sort(key=lambda x: x[0])

        micro_bs, grad_accum = 8, 8
        train_ds = m4.RichEDACTCEncoderDataset(train_task_data, max_seq_len=m4.CFG["max_seq_len"])
        batch_sampler = m4.LengthBucketBatchSampler(train_ds.est_lens, batch_size=micro_bs, mega_mult=32)
        train_dl = DataLoader(
            train_ds, batch_sampler=batch_sampler,
            collate_fn=m4.collate_rich_ctc_train, num_workers=m4.CFG["num_workers"], pin_memory=True,
        )

        base_model = m4.RichEDAPureCTCEncoder(
            vocab_size=m4.VOCAB_SIZE, out_classes=m4.OUT_CLASSES,
            d_model=m4.CFG["d_model"], n_heads=m4.CFG["n_heads"], d_ff=m4.CFG["d_ff"],
            n_layers=m4.CFG["n_layers"], dropout=m4.CFG["dropout"], max_len=m4.CFG["max_seq_len"] + 256,
        ).to(device)

        ema = m4.ModelEMA(base_model, decay=args.cooldown_ema)
        pre_best_score = -1.0

        if os.path.exists(last_ckpt):
            ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
            base_model.load_state_dict(ck["model"])
            if "ema" in ck:
                ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
            pre_best_score = float(ck.get("best_score", -1.0))
            print(f"Loaded {last_ckpt} (epoch={ck.get('epoch')}, pre_best={pre_best_score:.5f})", flush=True)
        elif os.path.exists(best_ckpt):
            st = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            base_model.load_state_dict(st)
            ema.shadow = {k: v.detach().clone().to(device) for k, v in base_model.state_dict().items()}
            print(f"Loaded {best_ckpt} for cooldown (no last_ckpt found)", flush=True)
        else:
            raise FileNotFoundError(f"Neither {last_ckpt} nor {best_ckpt} found!")

        decay_params, no_decay_params = [], []
        for n, p in base_model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2 and "embed" not in n:
                decay_params.append(p)
            else:
                no_decay_params.append(p)

        optimizer = torch.optim.AdamW([
            {"params": decay_params, "weight_decay": m4.CFG["weight_decay"]},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=args.cooldown_lr, betas=(0.9, 0.95))

        steps_per_ep = len(train_dl) // grad_accum
        total_steps = max(1, args.cooldown_epochs * steps_per_ep)

        def cd_lr_lambda(step):
            prog = float(step) / float(total_steps)
            ratio = args.min_lr / args.cooldown_lr
            return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cd_lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        eval_model = copy.deepcopy(base_model).eval()

        val_unseen_fast = val_unseen[:600]
        val_seen_fast = val_seen[:200]

        # Measure pre-cooldown baseline on exact same unnormalized FastVal
        if os.path.exists(best_ckpt):
            eval_model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=False))
            eval_model.to(device).eval()
            u_raw = run_tta_worker_safe(eval_model, val_unseen_fast, n_tta=2, batch_size=args.oof_bs, beam_size=12, amp_dtype=amp_dtype, device=device, tag="pre_u")
            s_raw = run_tta_worker_safe(eval_model, val_seen_fast, n_tta=2, batch_size=args.oof_bs, beam_size=12, amp_dtype=amp_dtype, device=device, tag="pre_s")
            _, u1, u2, _, _ = aggregate_tta_unnorm(u_raw, val_unseen_fast, top_k=16)
            _, s1, s2, _, _ = aggregate_tta_unnorm(s_raw, val_seen_fast, top_k=16)
            best_fast = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
            print(f"  >> Pre-Cooldown enc04_best.pt FastVal(2x): TW={best_fast:.5f} | UnseenT={u2:.5f} | SeenTR={s2:.5f}", flush=True)
        else:
            best_fast = -1.0

        for cd_ep in range(1, args.cooldown_epochs + 1):
            ep_t0 = time.time()
            base_model.train()
            loss_sum, n_steps = 0.0, 0
            optimizer.zero_grad(set_to_none=True)

            for step_i, (ids, dfeats, cfeats, pos, attn_mask, span_b, span_s, flat_tgts, tgt_lens, span_w) in enumerate(train_dl, 1):
                ids = ids.to(device, non_blocking=True)
                dfeats = dfeats.to(device, non_blocking=True)
                cfeats = cfeats.to(device, non_blocking=True)
                pos = pos.to(device, non_blocking=True)
                attn_mask = attn_mask.to(device, non_blocking=True)
                span_b = span_b.to(device, non_blocking=True)
                span_s = span_s.to(device, non_blocking=True)
                flat_tgts = flat_tgts.to(device, non_blocking=True)
                tgt_lens = tgt_lens.to(device, non_blocking=True)
                span_w = span_w.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = base_model(ids, dfeats, cfeats, pos, attn_mask)
                loss = m4.compute_batch_ctc_loss(logits, span_b, span_s, flat_tgts, tgt_lens, span_w)
                scaler.scale(loss / grad_accum).backward()
                loss_sum += loss.item()
                n_steps += 1

                if step_i % grad_accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(base_model)

                if step_i % 500 == 0:
                    print(f"  [CD {cd_ep}/{args.cooldown_epochs} step {step_i}/{len(train_dl)}] loss={loss_sum/n_steps:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elap={time.time()-ep_t0:.0f}s", flush=True)

            print(f"[Cooldown Ep {cd_ep}/{args.cooldown_epochs}] ctc_loss={loss_sum/max(1,n_steps):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s", flush=True)

            # Evaluate BOTH EMA and RAW weights; keep whichever is stronger!
            for label, state_dict in [("EMA", None), ("RAW", base_model.state_dict())]:
                if label == "EMA":
                    ema.apply_to(eval_model)
                else:
                    eval_model.load_state_dict(state_dict)
                eval_model.eval()
                u_raw = run_tta_worker_safe(eval_model, val_unseen_fast, n_tta=2, batch_size=args.oof_bs, beam_size=12, amp_dtype=amp_dtype, device=device, tag=f"cd{cd_ep}_{label}_u")
                s_raw = run_tta_worker_safe(eval_model, val_seen_fast, n_tta=2, batch_size=args.oof_bs, beam_size=12, amp_dtype=amp_dtype, device=device, tag=f"cd{cd_ep}_{label}_s")
                _, u1, u2, _, fbu = aggregate_tta_unnorm(u_raw, val_unseen_fast, top_k=16)
                _, s1, s2, _, _ = aggregate_tta_unnorm(s_raw, val_seen_fast, top_k=16)
                tw = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
                print(f"  >> Cooldown Ep{cd_ep} {label} FastVal(2x): TW={tw:.5f} | UnseenT={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR={s2:.5f}", flush=True)
                if tw > best_fast:
                    best_fast = tw
                    torch.save(eval_model.state_dict(), cooled_best_ckpt)
                    selected_ckpt = cooled_best_ckpt
                    print(f"  >> Saved NEW BEST cooled checkpoint ({label}, TW={best_fast:.5f}) -> {cooled_best_ckpt}", flush=True)

        del base_model, eval_model, optimizer, scheduler, ema, scaler, train_dl, train_ds
        torch.cuda.empty_cache()

    # ================= PHASE 2: TEST-FIRST SAFE INFERENCE =================
    if not os.path.exists(selected_ckpt):
        selected_ckpt = best_ckpt
    print(f"\n=== LOADING SELECTED CHECKPOINT FOR INFERENCE: {selected_ckpt} ===", flush=True)
    eval_model = m4.RichEDAPureCTCEncoder(
        vocab_size=m4.VOCAB_SIZE, out_classes=m4.OUT_CLASSES,
        d_model=m4.CFG["d_model"], n_heads=m4.CFG["n_heads"], d_ff=m4.CFG["d_ff"],
        n_layers=m4.CFG["n_layers"], dropout=0.0, max_len=m4.CFG["max_seq_len"] + 256,
    )
    eval_model.load_state_dict(torch.load(selected_ckpt, map_location="cpu", weights_only=False))
    eval_model.to(device).eval()

    print(f"\n>>> [PRIORITY 1] Running TEST Inference FIRST (4,700 queries, M={args.test_tta} TTA, bs={args.test_bs}, topK={args.top_k})...", flush=True)
    test_raw = run_tta_worker_safe(
        eval_model, test_items, n_tta=args.test_tta, batch_size=args.test_bs,
        beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="TEST"
    )
    test_df_out, _, _, _, fbt = aggregate_tta_unnorm(test_raw, test_items, top_k=args.top_k)
    test_beams_path = os.path.join(args.out_dir, f"{args.prefix}_test_beams.csv")
    test_sub_path = os.path.join(args.out_dir, f"{args.prefix}_test_sub.csv")
    test_df_out.to_csv(test_beams_path, index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv(test_sub_path, index=False)
    md5 = hashlib.md5(open(test_sub_path, "rb").read()).hexdigest()
    print(
        f">>> SAVED TEST SAFELY: {test_sub_path} | rows={len(sub)} | "
        f"distinct={100*(sub.pred_1 != sub.pred_2).mean():.2f}% | fallback={100*fbt:.2f}% | MD5={md5}",
        flush=True,
    )

    # ================= PHASE 3: FULL OOF INFERENCE =================
    if not args.skip_oof:
        print(f"\n>>> [PRIORITY 2] Running FULL OOF Inference (10,900 queries, M={args.oof_tta} TTA, bs={args.oof_bs}, topK={args.top_k})...", flush=True)
        oof_raw_u = run_tta_worker_safe(
            eval_model, val_unseen, n_tta=args.oof_tta, batch_size=args.oof_bs,
            beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="OOF_U"
        )
        oof_raw_s = run_tta_worker_safe(
            eval_model, val_seen, n_tta=args.oof_tta, batch_size=args.oof_bs,
            beam_size=args.top_k, amp_dtype=amp_dtype, device=device, tag="OOF_S"
        )
        df_u, u1, u2, uk, fbu = aggregate_tta_unnorm(oof_raw_u, val_unseen, top_k=args.top_k)
        df_s, s1, s2, sk, fbs = aggregate_tta_unnorm(oof_raw_s, val_seen, top_k=args.top_k)
        tw2 = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
        tw1 = m4.W_UNSEEN_T * u1 + m4.W_SEEN_TR * s1
        twk = m4.W_UNSEEN_T * uk + m4.W_SEEN_TR * sk
        oof_path = os.path.join(args.out_dir, f"{args.prefix}_val_oof.csv")
        pd.concat([df_u, df_s], ignore_index=True).to_csv(oof_path, index=False)

        print("\n=== FINAL ENC-04 COOLED FULL OOF CV ===", flush=True)
        print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f} | Top-{args.top_k} Recall: {twk:.5f})", flush=True)
        print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, Top-{args.top_k}: {uk:.5f}, fb={100*fbu:.2f}%)", flush=True)
        print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, Top-{args.top_k}: {sk:.5f}, fb={100*fbs:.2f}%)", flush=True)
        print(f"Saved OOF -> {oof_path}", flush=True)

    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
