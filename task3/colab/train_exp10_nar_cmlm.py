#!/usr/bin/env python3
"""
EXP-10 — SCENARIO 1 (ADDITIONAL / BACKUP: NON-AUTOREGRESSIVE PARALLEL DECODER, ZERO AUTOREGRESSIVE)
Word-Interleaved Bidirectional RoPE Encoder (10L d512)
+ Non-Autoregressive Parallel Cross-Attention Decoder (4L d512, NO causal mask, NO AR loop)
+ CMLM / Mask-Predict + FAQ #18 EDA Feature Injection + FAQ #13 Prefix Truncation

NOTE: Only select for Private LB if committee explicitly permits Non-Autoregressive decoders.
Otherwise select Scenario 2 (EXP-09 Pure Encoder-Only).
Supports:
  --pilot : Gate 1 (zero-leakage + 0-AR check + 1-batch overfit) + Gate 2 (3-epoch FastVal)
"""

import os
import sys
import copy
import json
import math
import time
import random
import hashlib
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eda_features_faq18 import (
    PAD_ID, EOS_ID, MASK_ID, VOCAB_SIZE, SLOT_LEN, FEAT_DIM,
    encode_target_slots, decode_slots,
    build_support_tokens_and_feats, append_query_encoder_only_for_nar,
    run_gate1_audit,
)

# Reuse shared helpers from EXP-09
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from train_exp09_mdlm_encoder import (
    SEED, W_UNSEEN_T, W_SEEN_TR, seed_everything, build_folds,
    RMSNorm, build_rope_cache, apply_rope, BidirectionalEncoderBlock,
    _get_valid_out_mask,
)


# ==============================================================================
# DATASET FOR SCENARIO 1 (NAR-CMLM)
# ==============================================================================
class NARCMLMDataset(Dataset):
    """Samples 1 query per episode (with prefix truncation FAQ #13 & curriculum K=4..10)."""
    def __init__(self, task_data: dict, max_src_len: int = 1600):
        self.task_ids = sorted(task_data.keys())
        self.task_data = task_data
        self.max_src_len = max_src_len

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows >= 13:
            n_sup = random.choices([4, 5, 6, 7, 8, 9, 10, 12], weights=[1, 2, 5, 3, 3, 2, 2, 2], k=1)[0]
            q_idx = random.randint(8, 12) if random.random() < 0.75 else random.randint(0, 7)
            pool = [i for i in range(n_rows) if i != q_idx]
            random.shuffle(pool)
            sup_indices = pool[:min(n_sup, len(pool))]
        else:
            q_idx = random.randint(0, n_rows - 1)
            sup_indices = [i for i in range(n_rows) if i != q_idx]
            random.shuffle(sup_indices)

        sup_pairs = [(rows[i][1], rows[i][2]) for i in sup_indices]
        q_in, q_out = rows[q_idx][1], rows[q_idx][2]
        wi, wo = q_in.split(" "), q_out.split(" ")
        if len(wi) > 1 and random.random() < 0.35:
            k = random.randint(1, len(wi) - 1)
            q_in, q_out = " ".join(wi[:k]), " ".join(wo[:k])

        src_toks, src_feats = build_support_tokens_and_feats(sup_pairs)
        slot_feats = append_query_encoder_only_for_nar(src_toks, src_feats, q_in)
        src_toks = src_toks[:self.max_src_len]
        src_feats = src_feats[:self.max_src_len]

        tgt_word = q_out.split(" ")[-1]
        tgt_slots = encode_target_slots(tgt_word)
        word_len = min(len(tgt_word), SLOT_LEN)

        # CMLM / GLAT masking on 20 parallel target slots
        mask_prob = 1.0 if random.random() < 0.35 else random.uniform(0.15, 1.0)
        dec_in = []
        dec_lbl = []
        dec_w = []
        any_m = False
        for j in range(SLOT_LEN):
            if random.random() < mask_prob:
                dec_in.append(MASK_ID)
                dec_lbl.append(tgt_slots[j])
                dec_w.append(1.0 if j <= word_len else 0.35)
                any_m = True
            else:
                dec_in.append(tgt_slots[j])
                dec_lbl.append(-100)
                dec_w.append(0.0)
        if not any_m:
            j0 = random.randint(0, min(word_len, SLOT_LEN - 1))
            dec_in[j0] = MASK_ID
            dec_lbl[j0] = tgt_slots[j0]
            dec_w[j0] = 1.0

        return src_toks, src_feats, dec_in, slot_feats, dec_lbl, dec_w


def collate_nar(batch):
    max_s = max(len(x[0]) for x in batch)
    max_s = ((max_s + 7) // 8) * 8
    B = len(batch)
    src_toks = torch.full((B, max_s), PAD_ID, dtype=torch.long)
    src_feats = torch.zeros((B, max_s, FEAT_DIM), dtype=torch.float32)
    src_mask = torch.zeros((B, max_s), dtype=torch.bool)
    dec_in = torch.zeros((B, SLOT_LEN), dtype=torch.long)
    slot_feats = torch.zeros((B, SLOT_LEN, FEAT_DIM), dtype=torch.float32)
    dec_lbl = torch.full((B, SLOT_LEN), -100, dtype=torch.long)
    dec_w = torch.zeros((B, SLOT_LEN), dtype=torch.float32)

    for i, (st, sf, di, slf, dl, dw) in enumerate(batch):
        n = len(st)
        src_toks[i, :n] = torch.tensor(st, dtype=torch.long)
        src_feats[i, :n] = torch.tensor(sf, dtype=torch.float32)
        src_mask[i, :n] = True
        dec_in[i] = torch.tensor(di, dtype=torch.long)
        slot_feats[i] = torch.tensor(slf, dtype=torch.float32)
        dec_lbl[i] = torch.tensor(dl, dtype=torch.long)
        dec_w[i] = torch.tensor(dw, dtype=torch.float32)
    return src_toks, src_feats, src_mask, dec_in, slot_feats, dec_lbl, dec_w


# ==============================================================================
# NON-AUTOREGRESSIVE PARALLEL CROSS-ATTENTION BLOCK (NO CAUSAL MASK!)
# ==============================================================================
class ParallelNARDecoderBlock(nn.Module):
    """Bidirectional self-attn across 20 slots + Cross-Attn to encoder memory. ZERO causal mask."""
    def __init__(self, d_model=512, n_heads=8, d_ff=1408, dropout=0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # Bidirectional self-attn over 20 slots
        self.n1 = RMSNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sa_o = nn.Linear(d_model, d_model, bias=False)
        # Cross-attn to bidirectional encoder memory
        self.n2 = RMSNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.ca_o = nn.Linear(d_model, d_model, bias=False)
        # SwiGLU FFN
        self.n3 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, cos_dec, sin_dec, mem_mask=None):
        B, T, C = x.shape
        S = mem.size(1)
        # 1. Parallel Bidirectional Self-Attention (is_causal=False)
        h = self.n1(x)
        q, k, v = self.sa_qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos_dec, sin_dec)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos_dec, sin_dec)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0, is_causal=False)
        x = x + self.drop(self.sa_o(out.transpose(1, 2).contiguous().view(B, T, C)))

        # 2. Cross-Attention to Encoder Memory
        h2 = self.n2(x)
        cq = self.ca_q(h2).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        ck, cv = self.ca_kv(mem).chunk(2, dim=-1)
        ck = ck.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        cv = cv.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        cout = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=mem_mask,
                                              dropout_p=self.drop.p if self.training else 0.0, is_causal=False)
        x = x + self.drop(self.ca_o(cout.transpose(1, 2).contiguous().view(B, T, C)))

        # 3. FFN
        h3 = self.n3(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h3)) * self.w3(h3)))
        return x


class NARCMLMModel(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, feat_dim=FEAT_DIM, d_model=512,
                 n_heads=8, d_ff=1408, enc_layers=10, dec_layers=4, dropout=0.10, max_len=2048):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model), RMSNorm(d_model),
        )
        self.feat_gate = nn.Parameter(torch.tensor(0.5))
        self.slot_pos_emb = nn.Embedding(SLOT_LEN, d_model)
        self.emb_drop = nn.Dropout(dropout)

        self.encoder = nn.ModuleList([
            BidirectionalEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(enc_layers)
        ])
        self.enc_norm = RMSNorm(d_model)

        self.nar_decoder = nn.ModuleList([
            ParallelNARDecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(dec_layers)
        ])
        self.dec_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(max_len, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights(enc_layers + dec_layers)

    def _init_weights(self, n_layers: int):
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = res_std if any(name.endswith(s) for s in ("o_proj", "w2", "sa_o", "ca_o")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    def encode(self, src_toks, src_feats, src_mask):
        x = self.emb_drop(self.tok_emb(src_toks) + self.feat_gate * self.feat_mlp(src_feats))
        attn_mask = src_mask.unsqueeze(1).unsqueeze(2)
        for layer in self.encoder:
            x = layer(x, self.cos, self.sin, attn_mask=attn_mask)
        return self.enc_norm(x)

    def decode_parallel(self, mem, src_mask, dec_in, slot_feats):
        B = dec_in.size(0)
        pos = torch.arange(SLOT_LEN, device=dec_in.device).unsqueeze(0).expand(B, -1)
        y = self.emb_drop(self.tok_emb(dec_in) + self.slot_pos_emb(pos) + self.feat_gate * self.feat_mlp(slot_feats))
        mem_mask = src_mask.unsqueeze(1).unsqueeze(2)
        for layer in self.nar_decoder:
            y = layer(y, mem, self.cos, self.sin, mem_mask=mem_mask)
        return self.lm_head(self.dec_norm(y))

    def forward(self, src_toks, src_feats, src_mask, dec_in, slot_feats):
        mem = self.encode(src_toks, src_feats, src_mask)
        return self.decode_parallel(mem, src_mask, dec_in, slot_feats)


# ==============================================================================
# MASK-PREDICT PARALLEL INFERENCE (ENCODER RUNS ONLY ONCE!)
# ==============================================================================
@torch.no_grad()
def nar_batch_infer(model, batch_items, n_steps=4, device="cuda:0", amp_dtype=torch.bfloat16):
    """Encoder runs ONCE; 4-layer NAR decoder runs n_steps parallel passes -> ultra fast!"""
    B = len(batch_items)
    max_s = max(len(x[0]) for x in batch_items)
    max_s = ((max_s + 7) // 8) * 8

    src_toks = torch.full((B, max_s), PAD_ID, dtype=torch.long, device=device)
    src_feats = torch.zeros((B, max_s, FEAT_DIM), dtype=torch.float32, device=device)
    src_mask = torch.zeros((B, max_s), dtype=torch.bool, device=device)
    slot_feats = torch.zeros((B, SLOT_LEN, FEAT_DIM), dtype=torch.float32, device=device)
    for i, (st, sf, slf) in enumerate(batch_items):
        n = len(st)
        src_toks[i, :n] = torch.tensor(st, dtype=torch.long, device=device)
        src_feats[i, :n] = torch.tensor(sf, dtype=torch.float32, device=device)
        src_mask[i, :n] = True
        slot_feats[i] = torch.tensor(slf, dtype=torch.float32, device=device)

    valid_mask = _get_valid_out_mask(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
        mem = model.encode(src_toks, src_feats, src_mask)

    dec_in = torch.full((B, SLOT_LEN), MASK_ID, dtype=torch.long, device=device)
    locked = torch.zeros((B, SLOT_LEN), dtype=torch.bool, device=device)
    last_log_probs = None

    for step in range(n_steps):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
            logits = model.decode_parallel(mem, src_mask, dec_in, slot_feats)
        log_probs = F.log_softmax(logits.float() + valid_mask, dim=-1)
        last_log_probs = log_probs

        top2_lp, top2_id = log_probs.topk(2, dim=-1)
        margin = (top2_lp[:, :, 0] - top2_lp[:, :, 1]).masked_fill(locked, -1e9)
        if step < n_steps - 1:
            k_lock = max(1, (SLOT_LEN + n_steps - 1) // n_steps)
            _, lock_pos = margin.topk(min(k_lock, SLOT_LEN), dim=-1)
            for b in range(B):
                for p in lock_pos[b].tolist():
                    if not locked[b, p]:
                        locked[b, p] = True
                        dec_in[b, p] = top2_id[b, p, 0]
        else:
            for b in range(B):
                for p in range(SLOT_LEN):
                    if not locked[b, p]:
                        dec_in[b, p] = top2_id[b, p, 0]

    final_slots = dec_in.cpu().tolist()
    top3_lp, top3_id = last_log_probs.topk(3, dim=-1)
    top3_lp, top3_id = top3_lp.cpu().numpy(), top3_id.cpu().numpy()

    results = []
    for b in range(B):
        s_ids = final_slots[b]
        eos_pos = next((j for j, tid in enumerate(s_ids) if tid == EOS_ID), SLOT_LEN)
        active_end = min(SLOT_LEN, eos_pos + 1)
        base_lp = float(sum(last_log_probs[b, j, s_ids[j]].item() for j in range(active_end)))

        cand_map = {}
        w1 = decode_slots(s_ids) or "a"
        cand_map[w1] = base_lp

        margins = []
        for j in range(active_end):
            cur_lp = last_log_probs[b, j, s_ids[j]].item()
            for r in range(3):
                alt_tok = int(top3_id[b, j, r])
                if alt_tok != s_ids[j]:
                    margins.append((float(top3_lp[b, j, r]) - cur_lp, j, alt_tok))
        margins.sort(key=lambda x: x[0], reverse=True)
        for delta_lp, j, alt_tok in margins[:8]:
            alt_ids = list(s_ids)
            alt_ids[j] = alt_tok
            w_alt = decode_slots(alt_ids)
            if w_alt and w_alt != w1:
                sc = base_lp + delta_lp
                if w_alt not in cand_map or sc > cand_map[w_alt]:
                    cand_map[w_alt] = sc
        results.append(sorted(cand_map.items(), key=lambda x: x[1], reverse=True)[:8])
    return results


def eval_nar_tta(model, items, n_tta=1, n_steps=4, batch_size=32, device="cuda:0", amp_dtype=torch.bfloat16):
    model.eval()
    agg = defaultdict(lambda: defaultdict(float))
    for tta_i in range(n_tta):
        rng = random.Random(SEED + 1009 * tta_i)
        prepared, rids = [], []
        for rid, q_in, sup_pairs, _ in items:
            sp = list(sup_pairs)
            if tta_i > 0:
                rng.shuffle(sp)
            st, sf = build_support_tokens_and_feats(sp)
            slf = append_query_encoder_only_for_nar(st, sf, q_in)
            prepared.append((st, sf, slf))
            rids.append(rid)

        for start in range(0, len(prepared), batch_size):
            preds = nar_batch_infer(model, prepared[start:start + batch_size], n_steps=n_steps, device=device, amp_dtype=amp_dtype)
            for rid, cands in zip(rids[start:start + batch_size], preds):
                mx = cands[0][1]
                exps = [(w, math.exp(max(-20.0, sc - mx))) for w, sc in cands]
                z = sum(e for _, e in exps) + 1e-12
                for w, e in exps:
                    agg[rid][w] += e / z

    rows = []
    hit1 = hit2 = total = fb = 0
    for rid, _, _, tgt in items:
        ranked = sorted(agg[rid].items(), key=lambda x: x[1], reverse=True)
        if len(ranked) < 2:
            fb += 1
            p1 = ranked[0][0] if ranked else "a"
            alt = p1 + "a" if len(p1) < 18 else p1[:-1]
            ranked = [(p1, 1.0), (alt if alt and alt != p1 else "b", 1e-6)]
        p1, p2 = ranked[0][0], ranked[1][0]
        if tgt:
            total += 1
            if p1 == tgt:
                hit1 += 1
            if p1 == tgt or p2 == tgt:
                hit2 += 1
        cands = [[w, round(math.log(max(p, 1e-9)), 4)] for w, p in ranked[:8]]
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps(cands)})
    return pd.DataFrame(rows), hit1 / max(1, total), hit2 / max(1, total), fb / max(1, len(items))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/data")
    parser.add_argument("--out_dir", type=str, default="/content/exp10_nar")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--max_epochs", type=int, default=40)
    parser.add_argument("--max_minutes", type=float, default=240.0)
    parser.add_argument("--n_tta", type=int, default=6)
    parser.add_argument("--unmask_steps", type=int, default=4)
    args = parser.parse_args()

    seed_everything(SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()[0]
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_name(0)
        amp_dtype = torch.bfloat16 if cc >= 8 else torch.float16
        micro_bs = 32 if vram_gb >= 20 else 16
    else:
        gpu_name, vram_gb, amp_dtype, micro_bs = "CPU", 0.0, torch.float32, 4
    grad_accum = max(1, 64 // micro_bs)
    use_scaler = (amp_dtype == torch.float16)

    print(f"EXP-10 NAR-CMLM (Non-AR Decoder) | GPU={gpu_name} ({vram_gb:.1f}GB) | AMP={amp_dtype} | "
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

    train_ds = NARCMLMDataset(train_task_data, max_src_len=1600)
    train_dl = DataLoader(train_ds, batch_size=micro_bs, shuffle=True,
                          collate_fn=collate_nar, num_workers=2, pin_memory=True, drop_last=True)

    model = NARCMLMModel().to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M (NAR-CMLM Parallel)", flush=True)

    if args.pilot:
        run_gate1_audit()
        b0 = [x.to(device) for x in next(iter(train_dl))]
        mc = copy.deepcopy(model).to(device).eval()
        opt0 = torch.optim.AdamW(mc.parameters(), lr=1e-3)
        sc0 = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        ls = []
        for _ in range(120):
            opt0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
                lg = mc(b0[0], b0[1], b0[2], b0[3], b0[4])
                lt = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), b0[5].reshape(-1), ignore_index=-100, reduction="none")
                l = (lt * b0[6].reshape(-1)).sum() / b0[6].sum().clamp(min=1.0)
            sc0.scale(l).backward()
            sc0.unscale_(opt0)
            torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
            sc0.step(opt0)
            sc0.update()
            ls.append(l.item())
        print(f"[GATE 1 OVERFIT NAR] Step 1={ls[0]:.4f} -> Step 120={ls[-1]:.4f}", flush=True)
        assert ls[0] < 10.0, f"NAR Gate 1 initial loss exploded ({ls[0]:.4f})"
        assert ls[-1] < 0.25, f"NAR Gate 1 overfit failed ({ls[-1]:.4f})"
        del mc, opt0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_p, "weight_decay": 0.05},
        {"params": nodecay_p, "weight_decay": 0.0},
    ], lr=6e-4, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    steps_per_ep = len(train_dl) // grad_accum
    total_steps = steps_per_ep * args.max_epochs
    warmup_steps = steps_per_ep * 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps))))
    )

    last_ckpt = os.path.join(args.out_dir, "exp10_last.pt")
    best_ckpt = os.path.join(args.out_dir, "exp10_best.pt")
    start_epoch, best_score = 1, -1.0
    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        start_epoch, best_score = ck["epoch"] + 1, ck["best_score"]
        print(f"Auto-resumed NAR from epoch {ck['epoch']} (best={best_score:.5f})", flush=True)

    target_end_ep = min(args.max_epochs, 3) if args.pilot else args.max_epochs
    val_unseen_fast, val_seen_fast = val_unseen[:300], val_seen[:150]

    for ep in range(start_epoch, target_end_ep + 1):
        model.train()
        ep_t0 = time.time()
        tot_loss, n_steps_ep = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (st, sf, sm, di, slf, dl, dw) in enumerate(train_dl):
            st, sf, sm = st.to(device, non_blocking=True), sf.to(device, non_blocking=True), sm.to(device, non_blocking=True)
            di, slf = di.to(device, non_blocking=True), slf.to(device, non_blocking=True)
            dl, dw = dl.to(device, non_blocking=True), dw.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
                logits = model(st, sf, sm, di, slf)
                lt = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), dl.reshape(-1), ignore_index=-100, reduction="none")
                loss = (lt * dw.reshape(-1)).sum() / dw.sum().clamp(min=1.0)

            scaler.scale(loss / grad_accum).backward()
            tot_loss += loss.item()
            n_steps_ep += 1

            if (step_i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(0.999).add_(p, alpha=0.001)

        ep_sec = time.time() - ep_t0
        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {ep:02d}/{target_end_ep}] loss={tot_loss/max(1,n_steps_ep):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={ep_sec:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        torch.save({
            "epoch": ep, "model": model.state_dict(), "ema": ema_model.state_dict(),
            "opt": optimizer.state_dict(), "sched": scheduler.state_dict(), "best_score": best_score,
        }, last_ckpt)

        if ep % 3 == 0 or ep == target_end_ep:
            _, u1, u2, fbu = eval_nar_tta(ema_model, val_unseen_fast, n_tta=1, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
            _, s1, s2, _ = eval_nar_tta(ema_model, val_seen_fast, n_tta=1, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> NAR EMA FastVal(1x,{args.unmask_steps}step): TW-Acc@2={tw:.5f} | UnseenT={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_model.state_dict(), best_ckpt)
            if args.pilot and ep == target_end_ep:
                verdict = "GO FULL" if tw >= 0.15 else "CHECK / TUNE BEFORE FULL"
                print(f"\n=== GATE 2 NAR PILOT VERDICT: {verdict} (TW-Acc@2={tw:.5f}) ===\n", flush=True)
                return

        if elapsed_min >= args.max_minutes:
            break

    if os.path.exists(best_ckpt):
        ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    df_u, u1, u2, fbu = eval_nar_tta(ema_model, val_unseen, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    df_s, s1, s2, fbs = eval_nar_tta(ema_model, val_seen, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    pd.concat([df_u, df_s], ignore_index=True).to_csv(os.path.join(args.out_dir, "exp10_val_oof.csv"), index=False)
    print(f"\n=== FINAL EXP-10 NAR FULL CV: TW-Acc@2={tw2:.5f} | UnseenT={u2:.5f} | SeenTR={s2:.5f} ===", flush=True)

    test_df_out, _, _, fbt = eval_nar_tta(ema_model, test_items, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    test_df_out.to_csv(os.path.join(args.out_dir, "exp10_test_beams.csv"), index=False)
    sub_path = os.path.join(args.out_dir, "exp10_test_sub.csv")
    test_df_out[["row_id", "pred_1", "pred_2"]].to_csv(sub_path, index=False)
    md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
    print(f"Saved {sub_path} | rows={len(test_df_out)} | fb={100*fbt:.2f}% | MD5={md5}", flush=True)


if __name__ == "__main__":
    main()
