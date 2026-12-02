#!/usr/bin/env python3
"""
EXP-11 — 100% PURE ENCODER-ONLY (ZERO DECODER, ZERO CAUSAL MASK)
Dense Full-Sentence Word-Interleaved Masked Diffusion Encoder (10L d384, ~18.5M params)
Optimized for Kaggle T4x2 (nn.DataParallel, ~4.5 min/epoch -> 45 epochs in ~3.5 hours!)

KEY BREAKTHROUGH vs EXP-09/EXP-10 Pilots:
1. 20x DENSER SUPERVISION: Instead of masking only 1 word (10 tokens/episode -> unigram wall),
   EVERY word (o_1, o_2, ..., o_K) of 3 query sentences gets 16 fixed [MASK] slots right next to
   its input word (w_j <IO> <16_SLOTS> <WSEP>) -> ~200 supervised output slots per episode!
2. FULL-SENTENCE STATE TRACKING WITHOUT ANY DECODER:
   At inference, the Pure Bidirectional Encoder iteratively unmasks o_1, o_2, ..., o_K
   (all 16 chars per word in parallel!) + 1-Char Counterfactual Top-2 Branching + M-way TTA.
3. 100% LEGAL FAQ #18 EDA FEATURES (42 dims, zero-leakage) + FAQ #13 PREFIX TRUNCATION.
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
    PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID, MASK_ID,
    VOCAB_SIZE, FEAT_DIM, VOWELS, ID2CHAR,
    encode_word, build_support_tokens_and_feats,
    _prefix_mod_feats, _special_feat, _input_char_feats, run_gate1_audit,
)

SEED = 42
SLOT_LEN = 16  # Covers 99.95% of all output words (p99.9=16) and saves 20% sequence length!
W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_slots_16(word: str):
    ids = encode_word(word)[:SLOT_LEN]
    if len(ids) < SLOT_LEN:
        ids = ids + [EOS_ID] * (SLOT_LEN - len(ids))
    return ids


def decode_slots_16(slot_ids):
    out = []
    for idx in slot_ids:
        if idx in (EOS_ID, PAD_ID, SEP_ID, WSEP_ID):
            break
        if 7 <= idx <= 32:
            out.append(ID2CHAR[idx])
    return "".join(out).strip()


def _target_slot_feats_16(in_word: str, pref_feats):
    """Zero-leakage 16-slot feature matrix using ONLY input word & input prefix counters."""
    Li = len(in_word)
    feats = []
    for j in range(SLOT_LEN):
        f = [0.0] * FEAT_DIM
        f[3] = 1.0  # is_target_slot
        f[5] = j / 20.0
        f[6] = 0.0
        f[7] = Li / 20.0
        f[8] = 1.0 if (j < Li and in_word[j] in VOWELS) else 0.0
        f[9:30] = pref_feats
        feats.append(f)
    return feats


def append_dense_query_sentence(toks, feats, query_in: str, per_word_slots=None):
    """
    Append FULL word-interleaved query sentence:
      Q_ID w_1 IO_ID <16_SLOTS> WSEP_ID w_2 IO_ID <16_SLOTS> ... SEP_ID
    Returns list of slot_start indices (one per word in query_in).
    """
    wi = query_in.split(" ")
    pref_chars = 0
    pref_vowels = 0
    pref_cons = 0
    n = len(wi)
    zero_pref = _prefix_mod_feats(0, 0, 0, 0)

    toks.append(Q_ID)
    feats.append(_special_feat(zero_pref))

    slot_starts = []
    for idx, a in enumerate(wi):
        pf = _prefix_mod_feats(idx, pref_chars, pref_vowels, pref_cons)
        toks.extend(encode_word(a))
        feats.extend(_input_char_feats(a, 2, pf))

        toks.append(IO_ID)
        feats.append(_special_feat(pf))

        slot_starts.append(len(toks))
        stoks = per_word_slots[idx] if per_word_slots is not None else ([MASK_ID] * SLOT_LEN)
        toks.extend(stoks)
        feats.extend(_target_slot_feats_16(a, pf))

        sep_tok = SEP_ID if idx == n - 1 else WSEP_ID
        toks.append(sep_tok)
        feats.append(_special_feat(pf))

        pref_chars += len(a) + 1
        for c in a:
            if c in VOWELS:
                pref_vowels += 1
            else:
                pref_cons += 1

    return slot_starts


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
# DENSE FULL-SENTENCE MASKED ENCODER DATASET (~200 SUPERVISED SLOTS/EPISODE!)
# ==============================================================================
class DenseMDLMDataset(Dataset):
    def __init__(self, task_data: dict, max_seq_len: int = 1280, n_queries_per_ep: int = 3):
        self.task_ids = sorted(task_data.keys())
        self.task_data = task_data
        self.max_seq_len = max_seq_len
        self.n_queries_per_ep = n_queries_per_ep

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows >= 13:
            n_sup = random.choices([4, 5, 6, 7, 8], weights=[1, 2, 5, 3, 2], k=1)[0]
            sup_pool = list(range(8))
            q_pool = list(range(8, 13))
            random.shuffle(sup_pool)
            random.shuffle(q_pool)
            sup_indices = sup_pool[:n_sup]
            q_indices = (q_pool + sup_pool[n_sup:])[:self.n_queries_per_ep]
        else:
            perm = list(range(n_rows))
            random.shuffle(perm)
            n_q = min(self.n_queries_per_ep, max(1, n_rows - 4))
            q_indices = perm[:n_q]
            sup_indices = perm[n_q:]

        sup_pairs = [(rows[i][1], rows[i][2]) for i in sup_indices]
        toks, feats = build_support_tokens_and_feats(sup_pairs)
        labels = [-100] * len(toks)
        weights = [0.0] * len(toks)

        for qi in q_indices:
            q_in, q_out = rows[qi][1], rows[qi][2]
            wi, wo = q_in.split(" "), q_out.split(" ")
            # Legal prefix truncation (FAQ #13)
            if len(wi) > 1 and random.random() < 0.30:
                k = random.randint(1, len(wi) - 1)
                wi, wo = wi[:k], wo[:k]
                q_in, q_out = " ".join(wi), " ".join(wo)

            est_added = sum(len(w) + SLOT_LEN + 2 for w in wi) + 2
            if len(toks) + est_added > self.max_seq_len:
                break

            # Choose masking mode for this query sentence:
            # 40%: ALL words 100% masked (matches step-0 inference!)
            # 30%: Word-prefix unmasked (first r words revealed, remaining masked -> matches block-unmasking!)
            # 30%: Random MDLM character-level masking across all words
            mode = random.random()
            n_w = len(wi)
            reveal_prefix = random.randint(1, n_w - 1) if (n_w > 1 and 0.40 <= mode < 0.70) else 0

            per_word_slots = []
            per_word_lbls = []
            per_word_wgts = []
            for w_idx, tgt_w in enumerate(wo):
                tgt_slots = encode_slots_16(tgt_w)
                wlen = min(len(tgt_w), SLOT_LEN)
                is_last = (w_idx == n_w - 1)
                base_w = 2.0 if is_last else 1.0

                if mode < 0.40:
                    # 100% masked
                    s_in = [MASK_ID] * SLOT_LEN
                    s_lb = list(tgt_slots)
                    s_wg = [base_w if j <= wlen else 0.30 * base_w for j in range(SLOT_LEN)]
                elif mode < 0.70:
                    if w_idx < reveal_prefix:
                        s_in = list(tgt_slots)
                        s_lb = [-100] * SLOT_LEN
                        s_wg = [0.0] * SLOT_LEN
                    else:
                        s_in = [MASK_ID] * SLOT_LEN
                        s_lb = list(tgt_slots)
                        s_wg = [base_w if j <= wlen else 0.30 * base_w for j in range(SLOT_LEN)]
                else:
                    mp = random.uniform(0.25, 1.0)
                    s_in, s_lb, s_wg = [], [], []
                    for j in range(SLOT_LEN):
                        if random.random() < mp:
                            s_in.append(MASK_ID)
                            s_lb.append(tgt_slots[j])
                            s_wg.append(base_w if j <= wlen else 0.30 * base_w)
                        else:
                            s_in.append(tgt_slots[j])
                            s_lb.append(-100)
                            s_wg.append(0.0)

                per_word_slots.append(s_in)
                per_word_lbls.append(s_lb)
                per_word_wgts.append(s_wg)

            before = len(toks)
            slot_starts = append_dense_query_sentence(toks, feats, q_in, per_word_slots=per_word_slots)
            added = len(toks) - before
            labels.extend([-100] * added)
            weights.extend([0.0] * added)
            for ss, s_lb, s_wg in zip(slot_starts, per_word_lbls, per_word_wgts):
                for j in range(SLOT_LEN):
                    labels[ss + j] = s_lb[j]
                    weights[ss + j] = s_wg[j]

        return toks[:self.max_seq_len], feats[:self.max_seq_len], labels[:self.max_seq_len], weights[:self.max_seq_len]


def collate_dense(batch):
    max_l = max(len(x[0]) for x in batch)
    max_l = ((max_l + 7) // 8) * 8
    B = len(batch)
    toks = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    feats = torch.zeros((B, max_l, FEAT_DIM), dtype=torch.float32)
    labels = torch.full((B, max_l), -100, dtype=torch.long)
    weights = torch.zeros((B, max_l), dtype=torch.float32)
    pad_mask = torch.zeros((B, max_l), dtype=torch.bool)
    for i, (t, f, lb, w) in enumerate(batch):
        n = len(t)
        toks[i, :n] = torch.tensor(t, dtype=torch.long)
        feats[i, :n] = torch.tensor(f, dtype=torch.float32)
        labels[i, :n] = torch.tensor(lb, dtype=torch.long)
        weights[i, :n] = torch.tensor(w, dtype=torch.float32)
        pad_mask[i, :n] = True
    return toks, feats, labels, weights, pad_mask


# ==============================================================================
# PURE ENCODER-ONLY ARCHITECTURE (10L d384, ~18.5M params, ZERO DECODER)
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
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class BidirectionalEncoderBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, d_ff=1024, dropout=0.10):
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
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=False,  # STRICTLY BIDIRECTIONAL ENCODER
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C)))
        h2 = self.n2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x


class DenseMDLMBiEncoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, feat_dim=FEAT_DIM, d_model=384,
                 n_heads=6, d_ff=1024, n_layers=10, dropout=0.10, max_len=2048):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model), RMSNorm(d_model),
        )
        self.feat_gate = nn.Parameter(torch.tensor(0.5))
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            BidirectionalEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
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
        x = self.emb_drop(self.tok_emb(toks) + self.feat_gate * self.feat_mlp(feats))
        attn_mask = pad_mask.unsqueeze(1).unsqueeze(2) if pad_mask is not None else None
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, attn_mask=attn_mask)
        return self.lm_head(self.norm(x))


# ==============================================================================
# BLOCK-ITERATIVE WORD UNMASKING + 1-CHAR COUNTERFACTUAL TOP-2 (PURE ENCODER!)
# ==============================================================================
@torch.no_grad()
def dense_encoder_batch_infer(model, batch_items, refine_last_steps=2, device="cuda:0", amp_dtype=torch.float16):
    """
    Block-iterative unmasking for multi-word queries:
    Unmasks words 0, 1, ..., K-2 in parallel (1 pass per word -> builds exact state scratchpad!),
    then refines the final word K-1 with confidence unmasking + 1-char counterfactual top-2!
    """
    B = len(batch_items)
    max_l = ((max(len(x[0]) for x in batch_items) + 7) // 8) * 8
    max_words = max(len(x[2]) for x in batch_items)

    toks = torch.full((B, max_l), PAD_ID, dtype=torch.long, device=device)
    feats = torch.zeros((B, max_l, FEAT_DIM), dtype=torch.float32, device=device)
    pad_mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
    slot_starts_list = []
    for i, (t, f, ss_list) in enumerate(batch_items):
        n = len(t)
        toks[i, :n] = torch.tensor(t, dtype=torch.long, device=device)
        feats[i, :n] = torch.tensor(f, dtype=torch.float32, device=device)
        pad_mask[i, :n] = True
        slot_starts_list.append(ss_list)

    valid_mask = torch.full((VOCAB_SIZE,), float("-inf"), device=device)
    valid_mask[EOS_ID] = 0.0
    valid_mask[7:33] = 0.0

    # Step A: Parallel unmask prefix words w_0 .. w_{K-2} (builds sentence state scratchpad!)
    for w_i in range(max_words - 1):
        active_bs = [b for b in range(B) if w_i < len(slot_starts_list[b]) - 1]
        if not active_bs:
            continue
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
            logits = model(toks, feats, pad_mask=pad_mask)
        for b in active_bs:
            ss = slot_starts_list[b][w_i]
            lp = F.log_softmax(logits[b, ss:ss + SLOT_LEN].float() + valid_mask, dim=-1)
            toks[b, ss:ss + SLOT_LEN] = lp.argmax(dim=-1)

    # Step B: Confidence-based iterative unmasking on the FINAL word (w_{K-1})
    last_ss = [ss_list[-1] for ss_list in slot_starts_list]
    slot_idx = torch.tensor([[ss + j for j in range(SLOT_LEN)] for ss in last_ss], dtype=torch.long, device=device)
    batch_arange = torch.arange(B, device=device).unsqueeze(1)
    locked = torch.zeros((B, SLOT_LEN), dtype=torch.bool, device=device)
    last_lp = None

    for step in range(refine_last_steps):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device != "cpu")):
            logits = model(toks, feats, pad_mask=pad_mask)
        lp = F.log_softmax(logits[batch_arange, slot_idx].float() + valid_mask, dim=-1)
        last_lp = lp
        top2_lp, top2_id = lp.topk(2, dim=-1)
        margin = (top2_lp[:, :, 0] - top2_lp[:, :, 1]).masked_fill(locked, -1e9)
        if step < refine_last_steps - 1:
            k_lock = max(1, SLOT_LEN // refine_last_steps)
            _, lock_pos = margin.topk(k_lock, dim=-1)
            for b in range(B):
                for p in lock_pos[b].tolist():
                    if not locked[b, p]:
                        locked[b, p] = True
                        toks[b, last_ss[b] + p] = top2_id[b, p, 0]
        else:
            for b in range(B):
                for p in range(SLOT_LEN):
                    if not locked[b, p]:
                        toks[b, last_ss[b] + p] = top2_id[b, p, 0]

    # Step C: Extract Top-8 candidates via 1-Char Counterfactual Branching
    final_slots = toks[batch_arange, slot_idx].cpu().tolist()
    top3_lp, top3_id = last_lp.topk(3, dim=-1)
    top3_lp, top3_id = top3_lp.cpu().numpy(), top3_id.cpu().numpy()

    results = []
    for b in range(B):
        s_ids = final_slots[b]
        eos_pos = next((j for j, tid in enumerate(s_ids) if tid == EOS_ID), SLOT_LEN)
        active_end = min(SLOT_LEN, eos_pos + 1)
        base_lp = float(sum(last_lp[b, j, s_ids[j]].item() for j in range(active_end)))

        cand_map = {}
        w1 = decode_slots_16(s_ids)
        if not w1:
            s_fix = list(s_ids)
            s_fix[0] = int(top3_id[b, 0, 1]) if top3_id[b, 0, 0] == EOS_ID else int(top3_id[b, 0, 0])
            w1 = decode_slots_16(s_fix) or "a"
        cand_map[w1] = base_lp

        margins = []
        for j in range(active_end):
            cur_lp = last_lp[b, j, s_ids[j]].item()
            for r in range(3):
                alt_tok = int(top3_id[b, j, r])
                if alt_tok != s_ids[j]:
                    margins.append((float(top3_lp[b, j, r]) - cur_lp, j, alt_tok))
        margins.sort(key=lambda x: x[0], reverse=True)
        for delta_lp, j, alt_tok in margins[:8]:
            alt_ids = list(s_ids)
            alt_ids[j] = alt_tok
            w_alt = decode_slots_16(alt_ids)
            if w_alt and w_alt != w1:
                sc = base_lp + delta_lp
                if w_alt not in cand_map or sc > cand_map[w_alt]:
                    cand_map[w_alt] = sc
        results.append(sorted(cand_map.items(), key=lambda x: x[1], reverse=True)[:8])
    return results


def eval_dense_tta(model, items, n_tta=1, refine_steps=2, batch_size=32, device="cuda:0", amp_dtype=torch.float16):
    model.eval()
    agg = defaultdict(lambda: defaultdict(float))
    for tta_i in range(n_tta):
        rng = random.Random(SEED + 1009 * tta_i)
        prepared, rids = [], []
        for rid, q_in, sup_pairs, _ in items:
            sp = list(sup_pairs)
            if tta_i > 0:
                rng.shuffle(sp)
            toks, feats = build_support_tokens_and_feats(sp)
            ss_list = append_dense_query_sentence(toks, feats, q_in)
            prepared.append((toks, feats, ss_list))
            rids.append(rid)

        for start in range(0, len(prepared), batch_size):
            preds = dense_encoder_batch_infer(model, prepared[start:start + batch_size],
                                              refine_last_steps=refine_steps, device=device, amp_dtype=amp_dtype)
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
            alt = p1 + "a" if len(p1) < 16 else p1[:-1]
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
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/competitions/task-3-datavidia-11-0")
    parser.add_argument("--out_dir", type=str, default="/kaggle/working/exp11_dense")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--auto_gate", action="store_true", help="Run Gate 1 + auto-stop at Ep 3 if TW-Acc@2 < 0.02, else continue full run!")
    parser.add_argument("--max_epochs", type=int, default=45)
    parser.add_argument("--max_minutes", type=float, default=300.0)
    parser.add_argument("--n_tta", type=int, default=6)
    parser.add_argument("--refine_steps", type=int, default=2)
    args = parser.parse_args()

    seed_everything(SEED)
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

    # T4x2 DataParallel: batch_size=32 (16/GPU) x grad_accum=2 = 64 effective!
    micro_bs = 32 if n_gpus >= 2 else 16
    grad_accum = max(1, 64 // micro_bs)
    print(f"EXP-11 Dense Pure Encoder-Only | GPU={gpu_name} x{n_gpus} | AMP={amp_dtype} | "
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

    raw_model = DenseMDLMBiEncoder(d_model=384, n_heads=6, d_ff=1024, n_layers=10, dropout=0.10, max_len=2048).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"Model params: {sum(p.numel() for p in raw_model.parameters())/1e6:.2f}M (100% Pure Encoder-Only)", flush=True)

    # Gate 1 audit
    if args.pilot or args.auto_gate:
        run_gate1_audit()
        for name, mod in raw_model.named_modules():
            assert "decoder" not in mod.__class__.__name__.lower(), f"Decoder found: {name}"
        b0 = [x[:8].to(device) for x in next(iter(train_dl))]
        sup_tokens = (b0[2] != -100).sum().item() / 8.0
        print(f"[GATE 1 DENSITY] Avg supervised output slots per episode = {sup_tokens:.1f} (vs ~10 in EXP-10!)", flush=True)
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
        print(f"[GATE 1 OVERFIT] Step 1={ls[0]:.4f} -> Step 100={ls[-1]:.4f}", flush=True)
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

    last_ckpt = os.path.join(args.out_dir, "exp11_last.pt")
    best_ckpt = os.path.join(args.out_dir, "exp11_best.pt")
    start_epoch, best_score = 1, -1.0
    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        start_epoch, best_score = ck["epoch"] + 1, ck["best_score"]
        print(f"Auto-resumed from epoch {ck['epoch']} (best={best_score:.5f})", flush=True)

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
            print(f"  >> EMA FastVal(1x,ref={args.refine_steps}): TW-Acc@2={tw:.5f} | UnseenT(300)={u2:.5f} "
                  f"(Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_model.state_dict(), best_ckpt)
                print(f"  >> Saved new best EMA checkpoint ({best_score:.5f})", flush=True)

            if args.pilot and ep == target_end_ep:
                verdict = "GO FULL" if tw >= 0.12 else "CHECK / TUNE BEFORE FULL"
                print(f"\n=== GATE 2 EXP-11 PILOT VERDICT: {verdict} (TW-Acc@2={tw:.5f}) ===\n", flush=True)
                return
            if args.auto_gate and ep == 3:
                if tw < 0.02:
                    print(f"\n=== AUTO-GATE STOP AT EP 3: TW-Acc@2={tw:.5f} < 0.02 (stopping early to save GPU!) ===\n", flush=True)
                    return
                else:
                    print(f"\n=== AUTO-GATE PASSED AT EP 3: TW-Acc@2={tw:.5f} >= 0.02 -> CONTINUING FULL RUN! ===\n", flush=True)

        if elapsed_min >= args.max_minutes:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping training.", flush=True)
            break

    # Full OOF & Test Submission
    if os.path.exists(best_ckpt):
        ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    print(f"Running FULL OOF EXP-11 Dense Pure Encoder-Only (M={args.n_tta} TTA)...", flush=True)
    df_u, u1, u2, fbu = eval_dense_tta(ema_model, val_unseen, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                       batch_size=32, device=device, amp_dtype=amp_dtype)
    df_s, s1, s2, fbs = eval_dense_tta(ema_model, val_seen, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                       batch_size=32, device=device, amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([df_u, df_s], ignore_index=True).to_csv(os.path.join(args.out_dir, "exp11_val_oof.csv"), index=False)
    print(f"\n=== FINAL EXP-11 FULL CV (100% PURE ENCODER-ONLY) ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)

    print(f"Running FULL Test EXP-11 (M={args.n_tta} TTA)...", flush=True)
    test_df_out, _, _, fbt = eval_dense_tta(ema_model, test_items, n_tta=args.n_tta, refine_steps=args.refine_steps,
                                            batch_size=32, device=device, amp_dtype=amp_dtype)
    test_df_out.to_csv(os.path.join(args.out_dir, "exp11_test_beams.csv"), index=False)
    sub_path = os.path.join(args.out_dir, "exp11_test_sub.csv")
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv(sub_path, index=False)
    md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
    print(f"Saved {sub_path} | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | "
          f"fallback={100*fbt:.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
