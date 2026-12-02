#!/usr/bin/env python3
"""
EXP-09 — SCENARIO 2A (100% PURE ENCODER-ONLY, ZERO DECODER, ZERO CAUSAL MASK)
RoPE Bidirectional Masked-Diffusion Encoder (MDLM-BiEncoder, 12L d512, ~38.8M params)
+ Legal EDA Feature Injection (FAQ #18: prefix mod-p counters + support aligned char-shift)
+ Legal Multi-Query Prefix Truncation (FAQ #13)
+ Iterative Confidence Unmasking (4-step) + 1-Char Counterfactual Top-2 + Support-Order TTA

100% Compliant with ALL 19 Datavidia 11.0 Task 3 FAQ rules (Day 1 + Day 2).
Supports:
  --pilot       : Runs Gate 1 (compliance + zero-leakage + 1-batch overfit) + Gate 2 (3-epoch FastVal benchmark)
  (default)     : Full training (auto-resumes from pilot checkpoint!) + Full OOF + Test submission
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

# Add src/ to path for shared FAQ #18 feature module
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eda_features_faq18 import (
    PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID, MASK_ID,
    VOCAB_SIZE, SLOT_LEN, FEAT_DIM, ID2CHAR,
    encode_target_slots, decode_slots,
    build_support_tokens_and_feats, append_query_with_slots,
    run_gate1_audit,
)

SEED = 42
W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_folds(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = SEED):
    rng = np.random.RandomState(seed)
    test_tr_tasks = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    all_train_tasks = sorted(train_df["task_id"].unique())
    non_tr_tasks = np.array([t for t in all_train_tasks if t not in test_tr_tasks])
    rng.shuffle(non_tr_tasks)
    val_unseen_tasks = set(non_tr_tasks[:2000])
    val_seen_tasks = set(non_tr_tasks[2000:2300])
    val_support_indices = {
        tid: set(rng.choice(8, size=6, replace=False).tolist())
        for tid in sorted(val_unseen_tasks)
    }
    row_idx = train_df["row_id"].str.split("_").str[-1].astype(int).values
    task_ids = train_df["task_id"].values
    split_group, row_role = [], []
    for tid, ridx in zip(task_ids, row_idx):
        if tid in test_tr_tasks:
            split_group.append("train_tr_test")
            row_role.append("train")
        elif tid in val_unseen_tasks:
            split_group.append("val_unseen_T")
            if ridx <= 7:
                row_role.append("val_support" if ridx in val_support_indices[tid] else "val_unused")
            else:
                row_role.append("val_query")
        elif tid in val_seen_tasks:
            split_group.append("val_seen_TR")
            row_role.append("train_and_val_seen_support" if ridx <= 9 else "val_seen_query")
        else:
            split_group.append("train_full")
            row_role.append("train")
    return pd.DataFrame({
        "task_id": task_ids, "row_id": train_df["row_id"].values,
        "row_idx": row_idx, "split_group": split_group, "row_role": row_role,
    })


# ==============================================================================
# DATASET (Dense Multi-Query MDLM + Prefix Truncation FAQ #13 + Features FAQ #18)
# ==============================================================================
class MDLMEncoderDataset(Dataset):
    def __init__(self, task_data: dict, max_seq_len: int = 1792, n_queries_per_ep: int = 3):
        self.task_ids = sorted(task_data.keys())
        self.task_data = task_data
        self.max_seq_len = max_seq_len
        self.n_queries_per_ep = n_queries_per_ep

    def __len__(self):
        return len(self.task_ids)

    def _maybe_truncate(self, inp_sent: str, out_sent: str, prob: float = 0.40):
        wi = inp_sent.split(" ")
        wo = out_sent.split(" ")
        if len(wi) > 1 and random.random() < prob:
            k = random.randint(1, len(wi) - 1)
            return " ".join(wi[:k]), " ".join(wo[:k])
        return inp_sent, out_sent

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        # Sample support count (curriculum across 4..10 shots)
        if n_rows >= 13:
            n_sup = random.choices([4, 5, 6, 7, 8, 9, 10], weights=[1, 2, 5, 3, 3, 2, 2], k=1)[0]
            # Prefer _00.._07 for support, _08.._12 for queries (mirrors test), with mixing
            sup_pool = list(range(8))
            q_pool = list(range(8, 13))
            random.shuffle(sup_pool)
            random.shuffle(q_pool)
            if n_sup <= 8:
                sup_indices = sup_pool[:n_sup]
                rem_indices = q_pool + sup_pool[n_sup:]
            else:
                sup_indices = sup_pool + q_pool[:(n_sup - 8)]
                rem_indices = q_pool[(n_sup - 8):]
            random.shuffle(sup_indices)
            q_indices = rem_indices[:self.n_queries_per_ep]
        else:
            perm = list(range(n_rows))
            random.shuffle(perm)
            n_q = min(self.n_queries_per_ep, max(1, n_rows - 4))
            q_indices = perm[:n_q]
            sup_indices = perm[n_q:]

        sup_pairs = [(rows[i][1], rows[i][2]) for i in sup_indices]
        toks, feats = build_support_tokens_and_feats(sup_pairs)

        labels = [-100] * len(toks)
        slot_weights = [0.0] * len(toks)

        # Append M query sentences with MDLM absorbing-state masking on 20 target slots
        for qi in q_indices:
            q_in, q_out = self._maybe_truncate(rows[qi][1], rows[qi][2], prob=0.35)
            tgt_word = q_out.split(" ")[-1]
            tgt_slots = encode_target_slots(tgt_word)

            # MDLM masking schedule: 35% full-mask (mirrors step-1 inference!), 65% U(0.15, 1.0)
            if random.random() < 0.35:
                mask_prob = 1.0
            else:
                mask_prob = random.uniform(0.15, 1.0)

            masked_slots = []
            slot_lbl = []
            slot_w = []
            word_len = min(len(tgt_word), SLOT_LEN)
            any_masked = False
            for j in range(SLOT_LEN):
                if random.random() < mask_prob:
                    masked_slots.append(MASK_ID)
                    slot_lbl.append(tgt_slots[j])
                    # Slightly higher weight on actual word chars + first EOS token
                    slot_w.append(1.0 if j <= word_len else 0.35)
                    any_masked = True
                else:
                    masked_slots.append(tgt_slots[j])
                    slot_lbl.append(-100)
                    slot_w.append(0.0)
            if not any_masked:
                j0 = random.randint(0, min(word_len, SLOT_LEN - 1))
                masked_slots[j0] = MASK_ID
                slot_lbl[j0] = tgt_slots[j0]
                slot_w[j0] = 1.0

            # Check length budget before appending
            est_len = len(toks) + len(q_in) + SLOT_LEN + 6
            if est_len > self.max_seq_len:
                break

            before = len(toks)
            slot_start, _ = append_query_with_slots(toks, feats, q_in, slot_tokens=masked_slots)
            added = len(toks) - before
            labels.extend([-100] * added)
            slot_weights.extend([0.0] * added)
            for j in range(SLOT_LEN):
                labels[slot_start + j] = slot_lbl[j]
                slot_weights[slot_start + j] = slot_w[j]

        toks = toks[:self.max_seq_len]
        feats = feats[:self.max_seq_len]
        labels = labels[:self.max_seq_len]
        slot_weights = slot_weights[:self.max_seq_len]
        return toks, feats, labels, slot_weights


def collate_mdlm(batch):
    max_l = max(len(x[0]) for x in batch)
    max_l = ((max_l + 7) // 8) * 8  # TensorCore alignment
    B = len(batch)
    toks = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    feats = torch.zeros((B, max_l, FEAT_DIM), dtype=torch.float32)
    labels = torch.full((B, max_l), -100, dtype=torch.long)
    weights = torch.zeros((B, max_l), dtype=torch.float32)
    pad_mask = torch.zeros((B, max_l), dtype=torch.bool)  # True = valid token
    for i, (t, f, lb, w) in enumerate(batch):
        n = len(t)
        toks[i, :n] = torch.tensor(t, dtype=torch.long)
        feats[i, :n] = torch.tensor(f, dtype=torch.float32)
        labels[i, :n] = torch.tensor(lb, dtype=torch.long)
        weights[i, :n] = torch.tensor(w, dtype=torch.float32)
        pad_mask[i, :n] = True
    return toks, feats, labels, weights, pad_mask


# ==============================================================================
# PURE ENCODER-ONLY ARCHITECTURE (ZERO DECODER, ZERO CAUSAL MASK)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def build_rope_cache(max_len, head_dim, device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class BidirectionalEncoderBlock(nn.Module):
    """Pure Bidirectional Transformer Encoder Block (is_causal=False ALWAYS)."""
    def __init__(self, d_model=512, n_heads=8, d_ff=1408, dropout=0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, C = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # STRICTLY BIDIRECTIONAL SELF-ATTENTION (is_causal=False)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.o_proj(out))
        h2 = self.n2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x


class MDLMBiEncoder(nn.Module):
    """100% Pure Encoder-Only Model with FAQ #18 Feature Injection & RoPE."""
    def __init__(self, vocab_size=VOCAB_SIZE, feat_dim=FEAT_DIM, d_model=512,
                 n_heads=8, d_ff=1408, n_layers=12, dropout=0.10, max_len=2560):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.feat_gate = nn.Parameter(torch.tensor(0.5))
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            BidirectionalEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = build_rope_cache(max_len, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = res_std if (name.endswith("o_proj") or name.endswith("w2")) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    def forward(self, toks, feats, pad_mask=None):
        x = self.tok_emb(toks) + self.feat_gate * self.feat_mlp(feats)
        x = self.emb_drop(x)
        attn_mask = None
        if pad_mask is not None:
            # [B, 1, 1, T] boolean mask (True = attend)
            attn_mask = pad_mask.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, attn_mask=attn_mask)
        return self.lm_head(self.norm(x))


# ==============================================================================
# PARALLEL ITERATIVE UNMASKING + 1-CHAR COUNTERFACTUAL TOP-2 + TTA
# ==============================================================================
VALID_OUT_MASK = None


def _get_valid_out_mask(device):
    global VALID_OUT_MASK
    if VALID_OUT_MASK is None or VALID_OUT_MASK.device != device:
        m = torch.full((VOCAB_SIZE,), float("-inf"), device=device)
        m[EOS_ID] = 0.0
        m[7:33] = 0.0  # 'a'..'z'
        VALID_OUT_MASK = m
    return VALID_OUT_MASK


@torch.no_grad()
def mdlm_batch_infer(model, batch_items, n_steps=4, device="cuda:0", amp_dtype=torch.bfloat16):
    """
    Parallel Iterative Confidence Unmasking + 1-Char Counterfactual Top-2 Branching.
    batch_items: list of (toks, feats, slot_start)
    Returns: list of [(word, score), ...] sorted descending (distinct candidates).
    """
    B = len(batch_items)
    max_l = max(len(x[0]) for x in batch_items)
    max_l = ((max_l + 7) // 8) * 8

    toks = torch.full((B, max_l), PAD_ID, dtype=torch.long, device=device)
    feats = torch.zeros((B, max_l, FEAT_DIM), dtype=torch.float32, device=device)
    pad_mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
    slot_starts = []
    for i, (t, f, ss) in enumerate(batch_items):
        n = len(t)
        toks[i, :n] = torch.tensor(t, dtype=torch.long, device=device)
        feats[i, :n] = torch.tensor(f, dtype=torch.float32, device=device)
        pad_mask[i, :n] = True
        slot_starts.append(ss)

    slot_idx = torch.tensor(
        [[ss + j for j in range(SLOT_LEN)] for ss in slot_starts],
        dtype=torch.long, device=device
    )  # [B, 20]
    batch_arange = torch.arange(B, device=device).unsqueeze(1)
    valid_mask = _get_valid_out_mask(device)

    locked = torch.zeros((B, SLOT_LEN), dtype=torch.bool, device=device)
    last_log_probs = None

    for step in range(n_steps):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
            logits = model(toks, feats, pad_mask=pad_mask)
        slot_logits = logits[batch_arange, slot_idx].float() + valid_mask  # [B, 20, V]
        log_probs = F.log_softmax(slot_logits, dim=-1)
        last_log_probs = log_probs

        top2_lp, top2_id = log_probs.topk(2, dim=-1)  # [B, 20, 2]
        margin = top2_lp[:, :, 0] - top2_lp[:, :, 1]  # confidence margin
        margin = margin.masked_fill(locked, -1e9)

        if step < n_steps - 1:
            # Lock top k tokens proportionally to remaining steps
            k_lock = max(1, (SLOT_LEN + n_steps - 1) // n_steps)
            _, lock_pos = margin.topk(min(k_lock, SLOT_LEN), dim=-1)
            for b in range(B):
                for p in lock_pos[b].tolist():
                    if not locked[b, p]:
                        locked[b, p] = True
                        toks[b, slot_starts[b] + p] = top2_id[b, p, 0]
        else:
            # Final commit for all remaining slots
            for b in range(B):
                for p in range(SLOT_LEN):
                    if not locked[b, p]:
                        toks[b, slot_starts[b] + p] = top2_id[b, p, 0]

    # Extract primary + 1-char counterfactual top-2/top-4 candidates per item
    results = []
    final_slots = toks[batch_arange, slot_idx].cpu().tolist()
    top3_lp, top3_id = last_log_probs.topk(3, dim=-1)
    top3_lp = top3_lp.cpu().numpy()
    top3_id = top3_id.cpu().numpy()

    for b in range(B):
        s_ids = final_slots[b]
        # Base score = sum of log_probs up to first EOS (inclusive)
        eos_pos = SLOT_LEN
        for j, tid in enumerate(s_ids):
            if tid == EOS_ID:
                eos_pos = j
                break
        active_end = min(SLOT_LEN, eos_pos + 1)

        base_lp = float(sum(last_log_probs[b, j, s_ids[j]].item() for j in range(active_end)))
        cand_map = {}

        w1 = decode_slots(s_ids)
        if not w1:
            # Force at least 1 letter if model predicted immediate EOS
            s_fix = list(s_ids)
            s_fix[0] = int(top3_id[b, 0, 1]) if top3_id[b, 0, 0] == EOS_ID else int(top3_id[b, 0, 0])
            w1 = decode_slots(s_fix) or "a"
        cand_map[w1] = base_lp

        # Counterfactual 1-char substitutions at lowest-margin positions (targets 49.8% 1-char misses!)
        margins = []
        for j in range(active_end):
            # Find delta between chosen token and top-3 alternatives
            cur_lp = last_log_probs[b, j, s_ids[j]].item()
            for r in range(3):
                alt_tok = int(top3_id[b, j, r])
                if alt_tok == s_ids[j]:
                    continue
                alt_lp = float(top3_lp[b, j, r])
                margins.append((alt_lp - cur_lp, j, alt_tok))
        margins.sort(key=lambda x: x[0], reverse=True)

        for delta_lp, j, alt_tok in margins[:8]:
            alt_ids = list(s_ids)
            alt_ids[j] = alt_tok
            w_alt = decode_slots(alt_ids)
            if w_alt and w_alt != w1:
                sc = base_lp + delta_lp
                if w_alt not in cand_map or sc > cand_map[w_alt]:
                    cand_map[w_alt] = sc

        ranked = sorted(cand_map.items(), key=lambda x: x[1], reverse=True)[:8]
        results.append(ranked)
    return results


def eval_items_tta(model, items, n_tta=1, n_steps=4, batch_size=32, device="cuda:0", amp_dtype=torch.bfloat16):
    """Evaluate list of (row_id, query_in, support_pairs, tgt_word) with M-permutation TTA."""
    model.eval()
    agg = defaultdict(lambda: defaultdict(float))
    for tta_i in range(n_tta):
        rng = random.Random(SEED + 1009 * tta_i)
        prepared = []
        rids = []
        for rid, q_in, sup_pairs, _ in items:
            sp = list(sup_pairs)
            if tta_i > 0:
                rng.shuffle(sp)
            toks, feats = build_support_tokens_and_feats(sp)
            ss, _ = append_query_with_slots(toks, feats, q_in)
            prepared.append((toks, feats, ss))
            rids.append(rid)

        for start in range(0, len(prepared), batch_size):
            batch = prepared[start:start + batch_size]
            batch_rids = rids[start:start + batch_size]
            preds = mdlm_batch_infer(model, batch, n_steps=n_steps, device=device, amp_dtype=amp_dtype)
            for rid, cands in zip(batch_rids, preds):
                # Softmax-normalized probability mass per TTA pass
                mx = cands[0][1]
                exps = [(w, math.exp(max(-20.0, sc - mx))) for w, sc in cands]
                z = sum(e for _, e in exps) + 1e-12
                for w, e in exps:
                    agg[rid][w] += e / z

    rows = []
    hit1 = hit2 = total = fb = 0
    for rid, q_in, _, tgt in items:
        ranked = sorted(agg[rid].items(), key=lambda x: x[1], reverse=True)
        if len(ranked) == 0:
            ranked = [("a", 1.0), ("b", 0.5)]
            fb += 1
        elif len(ranked) == 1:
            fb += 1
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt and alt != ranked[0][0] else "a", 1e-6))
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


# ==============================================================================
# GATE 1: COMPLIANCE + ZERO-LEAKAGE + 1-BATCH OVERFIT SANITY CHECK
# ==============================================================================
def run_gate1_full(model, sample_batch, device, amp_dtype):
    print("\n=== GATE 1: COMPLIANCE, ZERO-LEAKAGE & 1-BATCH OVERFIT CHECK ===", flush=True)
    run_gate1_audit()

    # Architecture compliance check: ZERO decoder modules
    for name, mod in model.named_modules():
        cls_name = mod.__class__.__name__.lower()
        assert "decoder" not in cls_name, f"COMPLIANCE VIOLATION: decoder module found ({name}: {cls_name})"
    print("[GATE 1 PASS] Architecture compliance verified: 100% Pure Encoder-Only (0 decoder modules).", flush=True)

    # 1-batch overfit sanity check (eval mode to disable dropout, GradScaler for fp16)
    m_copy = copy.deepcopy(model).to(device).eval()
    opt = torch.optim.AdamW(m_copy.parameters(), lr=1e-3)
    sc = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    toks, feats, labels, weights, pad_mask = [x.to(device) for x in sample_batch]
    losses = []
    for step in range(120):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
            logits = m_copy(toks, feats, pad_mask=pad_mask)
            loss_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                       ignore_index=-100, reduction="none")
            w_flat = weights.reshape(-1)
            loss = (loss_tok * w_flat).sum() / w_flat.sum().clamp(min=1.0)
        sc.scale(loss).backward()
        sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m_copy.parameters(), 1.0)
        sc.step(opt)
        sc.update()
        losses.append(loss.item())
    print(f"[GATE 1 OVERFIT] Step 1 loss={losses[0]:.4f} -> Step 120 loss={losses[-1]:.4f}", flush=True)
    assert losses[0] < 10.0, f"GATE 1 FAILED: initial loss exploded ({losses[0]:.4f})!"
    assert losses[-1] < 0.25, f"GATE 1 FAILED: model failed to overfit 1 batch ({losses[-1]:.4f})!"
    print("[GATE 1 PASS] 1-batch overfit passed! Gradients, RoPE, and FAQ #18 features verified.\n", flush=True)
    del m_copy, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/data")
    parser.add_argument("--out_dir", type=str, default="/content/exp09_mdlm")
    parser.add_argument("--pilot", action="store_true", help="Run Gate 1 + 3-epoch Gate 2 pilot only")
    parser.add_argument("--max_epochs", type=int, default=40)
    parser.add_argument("--max_minutes", type=float, default=240.0)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=1408)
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
        micro_bs = 32 if vram_gb >= 35 else (16 if vram_gb >= 20 else 8)
    else:
        gpu_name, vram_gb, amp_dtype, micro_bs = "CPU", 0.0, torch.float32, 4
    grad_accum = max(1, 64 // micro_bs)
    use_scaler = (amp_dtype == torch.float16)

    print(f"EXP-09 MDLM Pure Encoder-Only | GPU={gpu_name} ({vram_gb:.1f}GB) | AMP={amp_dtype} | "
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

    # Validation sets
    vu_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged["row_role"] == "val_support", "task_id"],
                             merged.loc[merged["row_role"] == "val_support", "input"],
                             merged.loc[merged["row_role"] == "val_support", "output"]):
        vu_sup[tid].append((inp, out))
    val_unseen = [
        (r["row_id"], r["input"], vu_sup[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_query"].iterrows()
    ]
    vs_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged["row_role"] == "train_and_val_seen_support", "task_id"],
                             merged.loc[merged["row_role"] == "train_and_val_seen_support", "input"],
                             merged.loc[merged["row_role"] == "train_and_val_seen_support", "output"]):
        vs_sup[tid].append((inp, out))
    val_seen = [
        (r["row_id"], r["input"], vs_sup[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_seen_query"].iterrows()
    ]

    # Test items (generic TR matching legal per FAQ #3)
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

    train_ds = MDLMEncoderDataset(train_task_data, max_seq_len=1792, n_queries_per_ep=3)
    train_dl = DataLoader(train_ds, batch_size=micro_bs, shuffle=True,
                          collate_fn=collate_mdlm, num_workers=2, pin_memory=True, drop_last=True)

    model = MDLMBiEncoder(
        vocab_size=VOCAB_SIZE, feat_dim=FEAT_DIM,
        d_model=args.d_model, n_heads=args.n_heads, d_ff=args.d_ff,
        n_layers=args.n_layers, dropout=0.10, max_len=2560,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M (100% Pure Encoder-Only)", flush=True)

    # Gate 1 on pilot mode (before training)
    if args.pilot:
        first_batch = next(iter(train_dl))
        run_gate1_full(model, first_batch, device, amp_dtype)

    # Decoupled weight decay (2D+ weights only)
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

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    last_ckpt = os.path.join(args.out_dir, "exp09_last.pt")
    best_ckpt = os.path.join(args.out_dir, "exp09_best.pt")
    start_epoch = 1
    best_score = -1.0
    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_score = ck["best_score"]
        print(f"Auto-resumed from epoch {ck['epoch']} (best={best_score:.5f})!", flush=True)

    val_unseen_fast = val_unseen[:300]
    val_seen_fast = val_seen[:150]
    target_end_ep = min(args.max_epochs, 3) if args.pilot else args.max_epochs

    for ep in range(start_epoch, target_end_ep + 1):
        model.train()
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
                logits = model(toks, feats, pad_mask=pad_mask)
                loss_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                           ignore_index=-100, reduction="none")
                w_flat = weights.reshape(-1)
                loss = (loss_tok * w_flat).sum() / w_flat.sum().clamp(min=1.0)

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
                # EMA update
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(0.999).add_(p, alpha=0.001)

        ep_sec = time.time() - ep_t0
        elapsed_min = (time.time() - t0) / 60.0
        cur_lr = scheduler.get_last_lr()[0]
        print(f"[Epoch {ep:02d}/{target_end_ep}] loss={tot_loss/max(1,n_steps_ep):.4f} | "
              f"lr={cur_lr:.2e} | ep={ep_sec:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        # Save auto-resume checkpoint every epoch
        torch.save({
            "epoch": ep, "model": model.state_dict(), "ema": ema_model.state_dict(),
            "opt": optimizer.state_dict(), "sched": scheduler.state_dict(), "best_score": best_score,
        }, last_ckpt)

        if ep % 3 == 0 or ep == target_end_ep:
            # In pilot mode, benchmark BOTH 1-pass parallel vs 4-step iterative unmasking!
            if args.pilot and ep == target_end_ep:
                _, u1_1p, u2_1p, fbu_1p = eval_items_tta(ema_model, val_unseen_fast, n_tta=1, n_steps=1, batch_size=32, device=device, amp_dtype=amp_dtype)
                _, s1_1p, s2_1p, _ = eval_items_tta(ema_model, val_seen_fast, n_tta=1, n_steps=1, batch_size=32, device=device, amp_dtype=amp_dtype)
                tw_1p = W_UNSEEN_T * u2_1p + W_SEEN_TR * s2_1p
                print(f"  >> [GATE 2] 1-Pass Parallel  : TW-Acc@2={tw_1p:.5f} | UnseenT={u2_1p:.5f} (Acc@1={u1_1p:.5f}, fb={100*fbu_1p:.2f}%) | SeenTR={s2_1p:.5f}", flush=True)

            _, u1, u2, fbu = eval_items_tta(ema_model, val_unseen_fast, n_tta=1, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
            _, s1, s2, _ = eval_items_tta(ema_model, val_seen_fast, n_tta=1, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> EMA FastVal(1x,{args.unmask_steps}step): TW-Acc@2={tw:.5f} | UnseenT(300)={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_model.state_dict(), best_ckpt)
                print(f"  >> Saved new best EMA checkpoint ({best_score:.5f})", flush=True)

            if args.pilot and ep == target_end_ep:
                verdict = "GO FULL" if tw >= 0.15 else "CHECK / TUNE BEFORE FULL"
                print(f"\n=== GATE 2 PILOT VERDICT: {verdict} (TW-Acc@2={tw:.5f}, Acc@2-Acc@1={u2-u1:+.5f}) ===\n", flush=True)
                return

        if elapsed_min >= args.max_minutes:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping training.", flush=True)
            break

    # Full OOF & Test Inference
    if os.path.exists(best_ckpt):
        ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    print(f"Running FULL OOF EXP-09 MDLM-BiEncoder (M={args.n_tta} TTA, {args.unmask_steps} steps)...", flush=True)
    df_u, u1, u2, fbu = eval_items_tta(ema_model, val_unseen, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    df_s, s1, s2, fbs = eval_items_tta(ema_model, val_seen, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([df_u, df_s], ignore_index=True).to_csv(os.path.join(args.out_dir, "exp09_val_oof.csv"), index=False)
    print(f"\n=== FINAL EXP-09 FULL CV (100% PURE ENCODER-ONLY) ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)

    print(f"Running FULL Test EXP-09 (M={args.n_tta} TTA, {args.unmask_steps} steps)...", flush=True)
    test_df_out, _, _, fbt = eval_items_tta(ema_model, test_items, n_tta=args.n_tta, n_steps=args.unmask_steps, batch_size=32, device=device, amp_dtype=amp_dtype)
    test_df_out.to_csv(os.path.join(args.out_dir, "exp09_test_beams.csv"), index=False)
    sub_path = os.path.join(args.out_dir, "exp09_test_sub.csv")
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv(sub_path, index=False)
    md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
    print(f"Saved {sub_path} | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | "
          f"fallback={100*fbt:.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
