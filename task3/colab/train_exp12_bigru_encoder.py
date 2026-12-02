#!/usr/bin/env python3
"""
EXP-12 — 100% PURE ENCODER-ONLY (ORTHOGONAL ENSEMBLE PARTNER TO EXP-11)
Hybrid Residual BiGRU (2L) + Bidirectional RoPE Transformer Encoder (8L, d384, ~17.5M params)
+ Dense Full-Sentence Word-Interleaved Supervision (~200 slots/ep)
+ 42 Legal EDA Features (FAQ #18: prefix mod-p counters + support aligned char-shift)
+ Legal Prefix Truncation (FAQ #13)

WHY ORTHOGONAL TO EXP-11?
- Pure Attention encoders struggle with deep finite-state automaton (FSM) state tracking
  over multi-word sentences (Liu et al., ICLR 2023).
- Placing a 2-layer Residual Bidirectional GRU at the bottom of the Encoder gives native
  character/word recurrent state tracking h_t = f(h_{t-1}, x_t), while the 8 upper
  Bidirectional RoPE Transformer Encoder layers perform global in-context rule matching!
- ZERO decoder, ZERO causal mask (100% compliant with all 19 FAQ rules).
"""

import os
import sys
import copy
import math
import time
import hashlib
import argparse
from collections import defaultdict

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "src"))
for _p in (_SRC_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eda_features_faq18 import PAD_ID, VOCAB_SIZE, FEAT_DIM, run_gate1_audit
from train_exp11_dense_encoder import (
    SEED, W_UNSEEN_T, W_SEEN_TR, seed_everything, build_folds,
    DenseMDLMDataset, collate_dense, RMSNorm, build_rope_cache,
    BidirectionalEncoderBlock, eval_dense_tta,
)


class ResidualBiGRUBlock(nn.Module):
    """Bidirectional GRU Encoder layer with Pre-RMSNorm & Residual connection."""
    def __init__(self, d_model=384, dropout=0.10):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        # Keep GRU in float32/native autocast safely
        out, _ = self.gru(h)
        return x + self.drop(self.proj(out))


class HybridBiGRUBiEncoder(nn.Module):
    """100% Pure Encoder-Only: 2L Residual BiGRU + 8L Bidirectional RoPE Transformer Encoder."""
    def __init__(self, vocab_size=VOCAB_SIZE, feat_dim=FEAT_DIM, d_model=384,
                 n_heads=6, d_ff=1024, gru_layers=2, tf_layers=8, dropout=0.10, max_len=2048):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model), RMSNorm(d_model),
        )
        self.feat_gate = nn.Parameter(torch.tensor(0.5))
        self.emb_drop = nn.Dropout(dropout)

        self.gru_layers = nn.ModuleList([
            ResidualBiGRUBlock(d_model, dropout) for _ in range(gru_layers)
        ])
        self.tf_layers = nn.ModuleList([
            BidirectionalEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(tf_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(max_len, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights(gru_layers + tf_layers)

    def _init_weights(self, n_layers: int):
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = res_std if any(name.endswith(s) for s in ("o_proj", "w2", "proj")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    def forward(self, toks, feats, pad_mask=None):
        x = self.emb_drop(self.tok_emb(toks) + self.feat_gate * self.feat_mlp(feats))
        if pad_mask is not None:
            x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        for gl in self.gru_layers:
            x = gl(x)
            if pad_mask is not None:
                x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        attn_mask = pad_mask.unsqueeze(1).unsqueeze(2) if pad_mask is not None else None
        for tl in self.tf_layers:
            x = tl(x, self.cos, self.sin, attn_mask=attn_mask)
        return self.lm_head(self.norm(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/competitions/task-3-datavidia-11-0")
    parser.add_argument("--out_dir", type=str, default="/kaggle/working/exp12_bigru")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--max_epochs", type=int, default=45)
    parser.add_argument("--max_minutes", type=float, default=240.0)
    parser.add_argument("--n_tta", type=int, default=6)
    parser.add_argument("--refine_steps", type=int, default=2)
    args = parser.parse_args()

    seed_everything(SEED + 12)
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    n_gpus = torch.cuda.device_count()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()[0]
        amp_dtype = torch.bfloat16 if cc >= 8 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
    else:
        amp_dtype, gpu_name = torch.float32, "CPU"
    use_scaler = (amp_dtype == torch.float16)

    micro_bs = 32 if n_gpus >= 2 else 16
    grad_accum = max(1, 64 // micro_bs)
    print(f"EXP-12 Hybrid BiGRU+RoPE Pure Encoder-Only | GPU={gpu_name} x{n_gpus} | AMP={amp_dtype} | "
          f"bs={micro_bs}x{grad_accum}=64 | pilot={args.pilot}", flush=True)

    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(args.data_dir, "sample_submission.csv"), keep_default_na=False)
    folds = build_folds(train_df, test_df, seed=SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    train_rows = merged[merged["row_role"].isin(["train", "train_and_val_seen_support"])]
    train_task_data = defaultdict(list)
    for tid, ridx, inp, out in zip(train_rows["task_id"], train_rows["row_idx"], train_rows["input"], train_rows["output"]):
        train_task_data[tid].append((int(ridx), inp, out))
    for tid in train_task_data:
        train_task_data[tid].sort(key=lambda x: x[0])

    vu_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged["row_role"] == "val_support", "task_id"],
                             merged.loc[merged["row_role"] == "val_support", "input"],
                             merged.loc[merged["row_role"] == "val_support", "output"]):
        vu_sup[tid].append((inp, out))
    val_unseen = [(r["row_id"], r["input"], vu_sup[r["task_id"]], r["output"].split(" ")[-1])
                  for _, r in merged[merged["row_role"] == "val_query"].iterrows()]

    vs_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged["row_role"] == "train_and_val_seen_support", "task_id"],
                             merged.loc[merged["row_role"] == "train_and_val_seen_support", "input"],
                             merged.loc[merged["row_role"] == "train_and_val_seen_support", "output"]):
        vs_sup[tid].append((inp, out))
    val_seen = [(r["row_id"], r["input"], vs_sup[r["task_id"]], r["output"].split(" ")[-1])
                for _, r in merged[merged["row_role"] == "val_seen_query"].iterrows()]

    test_sup = defaultdict(list)
    for _, r in test_df[test_df["role"] == "support"].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tr_ids = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df["task_id"].isin(tr_ids)].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tq_map = {r["row_id"]: (r["row_id"], r["input"], test_sup[r["task_id"]], "")
              for _, r in test_df[test_df["role"] == "query"].iterrows()}
    test_items = [tq_map[rid] for rid in sub_sample["row_id"]]

    train_ds = DenseMDLMDataset(train_task_data, max_seq_len=1280, n_queries_per_ep=3)
    train_dl = DataLoader(train_ds, batch_size=micro_bs, shuffle=True,
                          collate_fn=collate_dense, num_workers=2, pin_memory=True, drop_last=True)

    raw_model = HybridBiGRUBiEncoder().to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"Model params: {sum(p.numel() for p in raw_model.parameters())/1e6:.2f}M (100% Pure Encoder-Only BiGRU+RoPE)", flush=True)

    if args.pilot:
        run_gate1_audit()
        for name, mod in raw_model.named_modules():
            assert "decoder" not in mod.__class__.__name__.lower(), f"Decoder found: {name}"
        b0 = [x[:8].to(device) for x in next(iter(train_dl))]
        mc = copy.deepcopy(raw_model).to(device).eval()
        opt0 = torch.optim.AdamW(mc.parameters(), lr=1e-3)
        sc0 = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ls = []
        for _ in range(100):
            opt0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
                lg = mc(b0[0], b0[1], pad_mask=b0[4])
                lt = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), b0[2].reshape(-1), ignore_index=-100, reduction="none")
                l = (lt * b0[3].reshape(-1)).sum() / b0[3].sum().clamp(min=1.0)
            sc0.scale(l).backward()
            sc0.unscale_(opt0)
            torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
            sc0.step(opt0)
            sc0.update()
            ls.append(l.item())
        print(f"[GATE 1 OVERFIT BiGRU] Step 1={ls[0]:.4f} -> Step 100={ls[-1]:.4f}", flush=True)
        assert ls[0] < 10.0 and ls[-1] < 0.25, f"Gate 1 overfit failed: {ls[0]:.4f} -> {ls[-1]:.4f}"
        del mc, opt0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_model = nn.DataParallel(raw_model) if n_gpus >= 2 else raw_model
    decay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_p, "weight_decay": 0.05},
        {"params": nodecay_p, "weight_decay": 0.0},
    ], lr=8e-4, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    steps_per_ep = len(train_dl) // grad_accum
    total_steps = steps_per_ep * args.max_epochs
    warmup_steps = steps_per_ep * 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps))))
    )

    last_ckpt = os.path.join(args.out_dir, "exp12_last.pt")
    best_ckpt = os.path.join(args.out_dir, "exp12_best.pt")
    start_epoch, best_score = 1, -1.0
    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        start_epoch, best_score = ck["epoch"] + 1, ck["best_score"]

    target_end_ep = min(args.max_epochs, 3) if args.pilot else args.max_epochs
    val_unseen_fast, val_seen_fast = val_unseen[:300], val_seen[:150]

    for ep in range(start_epoch, target_end_ep + 1):
        train_model.train()
        ep_t0 = time.time()
        tot_loss, n_steps_ep = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (toks, feats, labels, weights, pad_mask) in enumerate(train_dl):
            toks = toks.to(device, non_blocking=True)
            feats = feats.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            pad_mask = pad_mask.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
                logits = train_model(toks, feats, pad_mask=pad_mask)
                lt = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                     ignore_index=-100, reduction="none")
                loss = (lt * weights.reshape(-1)).sum() / weights.sum().clamp(min=1.0)

            scaler.scale(loss / grad_accum).backward()
            tot_loss += loss.item()
            n_steps_ep += 1

            if (step_i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), raw_model.parameters()):
                        p_ema.mul_(0.999).add_(p, alpha=0.001)

        ep_sec = time.time() - ep_t0
        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {ep:02d}/{target_end_ep}] loss={tot_loss/max(1,n_steps_ep):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={ep_sec:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        torch.save({
            "epoch": ep, "model": raw_model.state_dict(), "ema": ema_model.state_dict(),
            "opt": optimizer.state_dict(), "sched": scheduler.state_dict(), "best_score": best_score,
        }, last_ckpt)

        if ep % 3 == 0 or ep == target_end_ep:
            _, u1, u2, fbu = eval_dense_tta(ema_model, val_unseen_fast, n_tta=1, refine_steps=args.refine_steps,
                                            batch_size=32, device=device, amp_dtype=amp_dtype)
            _, s1, s2, _ = eval_dense_tta(ema_model, val_seen_fast, n_tta=1, refine_steps=args.refine_steps,
                                          batch_size=32, device=device, amp_dtype=amp_dtype)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> BiGRU EMA FastVal: TW-Acc@2={tw:.5f} | UnseenT(300)={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_model.state_dict(), best_ckpt)
            if args.pilot and ep == target_end_ep:
                print(f"\n=== GATE 2 EXP-12 BiGRU PILOT VERDICT: TW-Acc@2={tw:.5f} ===\n", flush=True)
                return

        if elapsed_min >= args.max_minutes:
            break

    if os.path.exists(best_ckpt):
        ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    df_u, u1, u2, fbu = eval_dense_tta(ema_model, val_unseen, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                       batch_size=32, device=device, amp_dtype=amp_dtype)
    df_s, s1, s2, fbs = eval_dense_tta(ema_model, val_seen, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                       batch_size=32, device=device, amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    pd.concat([df_u, df_s], ignore_index=True).to_csv(os.path.join(args.out_dir, "exp12_val_oof.csv"), index=False)
    print(f"\n=== FINAL EXP-12 BiGRU FULL CV: TW-Acc@2={tw2:.5f} | UnseenT={u2:.5f} | SeenTR={s2:.5f} ===", flush=True)

    test_df_out, _, _, fbt = eval_dense_tta(ema_model, test_items, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                            batch_size=32, device=device, amp_dtype=amp_dtype)
    test_df_out.to_csv(os.path.join(args.out_dir, "exp12_test_beams.csv"), index=False)
    sub_path = os.path.join(args.out_dir, "exp12_test_sub.csv")
    test_df_out[["row_id", "pred_1", "pred_2"]].to_csv(sub_path, index=False)
    md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
    print(f"Saved {sub_path} | rows={len(test_df_out)} | fb={100*fbt:.2f}% | MD5={md5}", flush=True)


if __name__ == "__main__":
    main()
