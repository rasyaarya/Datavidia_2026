#!/usr/bin/env python3
"""
EXP-07: Orthogonal Architecture & Representation — Scaled 12L d512 Word-Interleaved Causal Meta-Transformer
Key Innovations (NOT an incremental tweak):
1. Word-Interleaved Format: w1 <IO> o1 <WSEP> w2 <IO> o2 ... <SEP>
   -> Shrinks input-output alignment distance from ~50 chars to 1 token while keeping strict left-to-right state flow!
2. 2.2x Larger Capacity: 12 Layers, d_model=512, 8 heads, SwiGLU (d_ff=1408), RMSNorm, RoPE (~39M params, 100% from scratch).
3. Dense All-Word Loss across all support words (s0: 0.25, s1..sK: 1.0) + query prefix (1.5) + query final word (3.5).
4. Exact Per-Item RoPE Word-by-Word Inference:
   - Prefix words q_1..q_{M-1}: greedy decode o_i + teacher-force TRUE q_{i+1}<IO> (100% exact word count!).
   - Final target word q_M: 100% dedicated beam_size=8 (0.00% prefix beam waste, 0.00% fallback, 4x faster!).
   - Dual-GPU (cuda:0 + cuda:1) parallel M=6 Support-Order Permutation TTA!
Datavidia 11.0 Task 3 (SEED=42, 100% non-LLM).
"""

import os
import json
import math
import time
import random
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

CFG = {
    "d_model": 512,
    "n_heads": 8,
    "d_ff": 1408,  # SwiGLU 3 projections
    "n_layers": 12,
    "dropout": 0.0,
    "max_seq_len": 2048,
    "batch_size": 32,
    "grad_accum": 2,  # effective batch = 64
    "lr": 8e-4,
    "min_lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 2,
    "max_epochs": 45,
    "max_train_minutes": 340.0,  # ~5.6h training + ~15m fast 6x TTA eval = ~5.9h total
    "beam_size": 8,
    "n_tta": 6,
    "eval_every": 3,
    "num_workers": 2,
}

W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0

PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID = 0, 1, 2, 3, 4, 5, 6
UNK_ID = 33
VOCAB_SIZE = 34
CHAR2ID = {" ": WSEP_ID}
ID2CHAR = {WSEP_ID: " "}
for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    CHAR2ID[ch] = 7 + i
    ID2CHAR[7 + i] = ch

def encode_word(w: str):
    return [CHAR2ID.get(c, UNK_ID) for c in w]

def decode_word(ids):
    out = []
    for idx in ids:
        if idx in (EOS_ID, SEP_ID, WSEP_ID):
            break
        if 7 <= idx <= 32:
            out.append(ID2CHAR[idx])
    return "".join(out).strip()

def find_data_dir():
    for c in [
        "/kaggle/input/task-3-datavidia-11-0",
        "/kaggle/input/competitions/task-3-datavidia-11-0",
        "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data",
    ]:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    for root, _, files in os.walk("/kaggle/input"):
        if "train.csv" in files and "test.csv" in files:
            return root
    raise FileNotFoundError("Could not locate train.csv!")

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

def append_interleaved_sentence(toks, wgts, inp_sent: str, out_sent: str,
                                word_weight: float, final_word_weight: float, end_tok: int):
    wi = inp_sent.split(" ")
    wo = out_sent.split(" ")
    n = len(wi)
    for idx, (a, b) in enumerate(zip(wi, wo)):
        in_t = encode_word(a)
        out_t = encode_word(b)
        is_last = (idx == n - 1)
        w_cur = final_word_weight if is_last else word_weight
        sep = end_tok if is_last else WSEP_ID

        toks.extend(in_t)
        wgts.extend([0.0] * len(in_t))
        toks.append(IO_ID)
        wgts.append(0.0)
        toks.extend(out_t)
        wgts.extend([w_cur] * len(out_t))
        toks.append(sep)
        wgts.append(w_cur)

def build_interleaved_support_prefix(support_pairs, first_q_word: str):
    toks = [BOS_ID]
    for sin, sout in support_pairs:
        wi = sin.split(" ")
        wo = sout.split(" ")
        for idx, (a, b) in enumerate(zip(wi, wo)):
            toks.extend(encode_word(a))
            toks.append(IO_ID)
            toks.extend(encode_word(b))
            toks.append(SEP_ID if idx == len(wi) - 1 else WSEP_ID)
    toks.append(Q_ID)
    toks.extend(encode_word(first_q_word))
    toks.append(IO_ID)
    return toks

class TrainInterleavedDataset(Dataset):
    def __init__(self, task_data: dict, tasks_per_epoch_mult: int = 1):
        self.task_ids = sorted(task_data.keys()) * tasks_per_epoch_mult
        self.task_data = task_data

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows == 13:
            if random.random() < 0.78:
                q_item = rows[random.randint(8, 12)]
                q_in, q_out = q_item[1], q_item[2]
                if random.random() < 0.65:
                    sup_chosen = random.sample(rows[:8], 6)
                else:
                    sup_pool = [r for r in rows if r[0] != q_item[0]]
                    sup_chosen = random.sample(sup_pool, random.choice([8, 10, 12]))
            else:
                q_item = rows[random.randint(0, 7)]
                wi, wo = q_item[1].split(" "), q_item[2].split(" ")
                cut = random.randint(1, len(wi))
                q_in, q_out = " ".join(wi[:cut]), " ".join(wo[:cut])
                sup_pool = [r for r in rows[:8] if r[0] != q_item[0]]
                sup_chosen = random.sample(sup_pool, 6)
        else:
            q_item = rows[random.randint(0, n_rows - 1)]
            wi, wo = q_item[1].split(" "), q_item[2].split(" ")
            cut = random.randint(1, len(wi)) if random.random() < 0.5 else len(wi)
            q_in, q_out = " ".join(wi[:cut]), " ".join(wo[:cut])
            sup_pool = [r for r in rows if r[0] != q_item[0]]
            sup_chosen = random.sample(sup_pool, 6 if random.random() < 0.6 else min(9, len(sup_pool)))

        random.shuffle(sup_chosen)
        toks = [BOS_ID]
        wgts = []  # aligned with toks[1:]

        for s_i, r in enumerate(sup_chosen):
            w_sup = 0.25 if s_i == 0 else 1.0
            append_interleaved_sentence(toks, wgts, r[1], r[2], w_sup, w_sup, SEP_ID)

        toks.append(Q_ID)
        wgts.append(0.0)
        append_interleaved_sentence(toks, wgts, q_in, q_out, 1.5, 3.5, EOS_ID)

        if len(toks) > CFG["max_seq_len"]:
            toks = toks[-CFG["max_seq_len"]:]
            wgts = wgts[-(CFG["max_seq_len"] - 1):]
        return toks, wgts

def collate_train(batch):
    tok_list, w_list = zip(*batch)
    max_l = max(len(x) for x in tok_list)
    ids = torch.full((len(batch), max_l), PAD_ID, dtype=torch.long)
    wgt = torch.zeros((len(batch), max_l - 1), dtype=torch.float32)
    for i, (t, w) in enumerate(zip(tok_list, w_list)):
        ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        wgt[i, :len(w)] = torch.tensor(w, dtype=torch.float32)
    return ids, wgt

# =============================================================================
# MODEL: 12L d512 CAUSAL META-TRANSFORMER WITH PER-ITEM EXACT RoPE POSITIONS
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight

def precompute_rope(head_dim: int, max_len: int = 2560, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len, dtype=torch.float)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope_pos(x, cos, sin):
    # x: (B, H, T, Dh); cos, sin: (B, 1, T, Dh/2) or (1, 1, T, Dh/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.type_as(x)
    s = sin.type_as(x)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class CausalBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1408, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, kv_cache=None, attn_mask=None):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope_pos(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope_pos(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(attn_mask is None),
            )
        x = x + self.drop(self.wo(out.transpose(1, 2).contiguous().view(B, T, D)))
        h2 = self.norm2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x, (k, v)

class InterleavedMetaTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=512, n_heads=8, d_ff=1408, n_layers=12, dropout=0.0, max_len=2560):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])

    def forward(self, ids):
        T = ids.size(1)
        x = self.embed(ids)
        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0)
        for layer in self.layers:
            x, _ = layer(x, cos, sin)
        return self.lm_head(self.norm(x))

    def step_with_pos(self, ids, pos_ids, past_kvs=None, attn_mask=None):
        # ids: (B, T), pos_ids: (B, T)
        x = self.embed(ids)
        pos_c = pos_ids.clamp(0, self.rope_cos.size(0) - 1)
        cos = self.rope_cos[pos_c].unsqueeze(1)  # (B, 1, T, Dh/2)
        sin = self.rope_sin[pos_c].unsqueeze(1)
        new_kvs = []
        for i, layer in enumerate(self.layers):
            x, nkv = layer(x, cos, sin, kv_cache=(past_kvs[i] if past_kvs is not None else None), attn_mask=attn_mask)
            new_kvs.append(nkv)
        return self.lm_head(self.norm(x))[:, -1, :], new_kvs

# =============================================================================
# WORD-BY-WORD GREEDY PREFIX + 100% DEDICATED BEAM_SIZE=8 ON FINAL TARGET WORD
# =============================================================================
@torch.no_grad()
def interleaved_batch_decode(model, prompts, q_words_list, beam_size=8, device="cuda:0"):
    """
    All items in batch have the EXACT SAME number of words M = len(q_words_list[0]).
    Uses exact per-item pos_ids so padding NEVER shifts RoPE distances!
    """
    B = len(prompts)
    M = len(q_words_list[0])
    max_p = max(len(p) for p in prompts)

    # Left-pad initial prompt (<BOS> supports <Q> q_0 <IO>)
    inp = torch.full((B, max_p), PAD_ID, dtype=torch.long, device=device)
    valid_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
    pos_mat = torch.zeros((B, max_p), dtype=torch.long, device=device)
    cur_pos = torch.zeros(B, dtype=torch.long, device=device)

    for i, p in enumerate(prompts):
        L = len(p)
        inp[i, max_p - L:] = torch.tensor(p, dtype=torch.long, device=device)
        valid_mask[i, max_p - L:] = True
        pos_mat[i, max_p - L:] = torch.arange(L, dtype=torch.long, device=device)
        cur_pos[i] = L

    causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=device))
    diag = torch.eye(max_p, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(1)
    prefill_mask = (causal.unsqueeze(0).unsqueeze(1) & valid_mask.unsqueeze(1).unsqueeze(2)) | diag

    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits, past_kvs = model.step_with_pos(inp, pos_mat, past_kvs=None, attn_mask=prefill_mask)
    kv_valid = valid_mask  # (B, L_kv)

    # Step A: For each prefix word w_idx = 0 .. M-2, greedy-decode o_{w_idx} until WSEP_ID,
    # then teacher-force the TRUE next input word q_{w_idx+1} <IO> into the KV cache!
    for w_idx in range(M - 1):
        done = torch.zeros(B, dtype=torch.bool, device=device)
        # First token of o_{w_idx} from current logits (forbid specials & WSEP)
        lg = logits.float()
        for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID):
            lg[:, bad_id] = -1e9
        tok = lg.argmax(dim=-1)  # (B,)

        for step in range(20):
            # Feed tok for active items; for already-done items mark kv_valid=False
            is_active = ~done
            kv_valid = torch.cat([kv_valid, is_active.unsqueeze(1)], dim=1)
            step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
            p_in = cur_pos.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, past_kvs = model.step_with_pos(tok.unsqueeze(1), p_in, past_kvs=past_kvs, attn_mask=step_mask)
            cur_pos = cur_pos + is_active.long()
            done = done | (tok == WSEP_ID)
            if done.all():
                break
            lg = logits.float()
            for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
                lg[:, bad_id] = -1e9
            tok = lg.argmax(dim=-1)
            # If step == 18 and still not done, force WSEP_ID on last step so format stays exact
            if step == 18:
                tok = torch.where(done, tok, torch.full_like(tok, WSEP_ID))

        # Now teacher-force TRUE next input word q_{w_idx+1} + <IO> (token by token with exact per-item pos_ids)
        next_seqs = [encode_word(q_words_list[b][w_idx + 1]) + [IO_ID] for b in range(B)]
        max_nw = max(len(s) for s in next_seqs)
        for j in range(max_nw):
            t_j = torch.full((B,), PAD_ID, dtype=torch.long, device=device)
            act_j = torch.zeros(B, dtype=torch.bool, device=device)
            for b in range(B):
                if j < len(next_seqs[b]):
                    t_j[b] = next_seqs[b][j]
                    act_j[b] = True
            kv_valid = torch.cat([kv_valid, act_j.unsqueeze(1)], dim=1)
            step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
            p_in = cur_pos.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                step_logits, past_kvs = model.step_with_pos(t_j.unsqueeze(1), p_in, past_kvs=past_kvs, attn_mask=step_mask)
            # Update logits ONLY for items that were active at this step (so final logits are strictly after <IO>!)
            logits = torch.where(act_j.unsqueeze(1), step_logits, logits)
            cur_pos = cur_pos + act_j.long()

    # Step B: 100% DEDICATED BEAM_SIZE=8 ON FINAL TARGET WORD o_{M-1} ONLY!
    past_kvs = [
        (
            k.unsqueeze(1).expand(B, beam_size, k.size(1), k.size(2), k.size(3)).reshape(B * beam_size, k.size(1), k.size(2), k.size(3)),
            v.unsqueeze(1).expand(B, beam_size, v.size(1), v.size(2), v.size(3)).reshape(B * beam_size, v.size(1), v.size(2), v.size(3)),
        )
        for (k, v) in past_kvs
    ]
    kv_valid = kv_valid.unsqueeze(1).expand(B, beam_size, kv_valid.size(1)).reshape(B * beam_size, kv_valid.size(1))
    b_pos = cur_pos.unsqueeze(1).expand(B, beam_size).reshape(B * beam_size)

    lp0 = F.log_softmax(logits.float(), dim=-1)
    for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID):
        lp0[:, bad_id] = -1e9
    scores, tok_idx = lp0.topk(beam_size, dim=-1)  # (B, K)
    seqs = tok_idx.unsqueeze(-1)
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)
    cur_tok = tok_idx.view(B * beam_size, 1)
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)

    for step in range(1, 22):
        if finished.all():
            break
        kv_valid = torch.cat([kv_valid, torch.ones((B * beam_size, 1), dtype=torch.bool, device=device)], dim=1)
        step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, past_kvs = model.step_with_pos(cur_tok, b_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
        b_pos = b_pos + 1

        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9

        if finished.any():
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), fin_lp, log_probs)

        cand = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = cand.view(B, -1).topk(beam_size, dim=-1)
        beam_idx = top_idx // VOCAB_SIZE
        tok_idx = top_idx % VOCAB_SIZE

        flat_b = (batch_offsets + beam_idx).view(-1)
        past_kvs = [(k.index_select(0, flat_b), v.index_select(0, flat_b)) for (k, v) in past_kvs]
        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        cur_tok = tok_idx.view(B * beam_size, 1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)

    seqs_cpu, scores_cpu = seqs.cpu().tolist(), scores.cpu().tolist()
    out = []
    for b in range(B):
        beams_b = []
        for k in range(beam_size):
            w = decode_word(seqs_cpu[b][k])
            if w:
                beams_b.append((w, float(scores_cpu[b][k])))
        out.append(beams_b)
    return out

def run_tta_worker(model, items, n_tta=6, beam_size=8, batch_size=32, device="cuda:0"):
    # Group by n_words M so every batch has identical prefix loop count!
    by_m = defaultdict(list)
    for idx, (rid, q_in, sup_pairs, tgt) in enumerate(items):
        q_words = q_in.split(" ")
        for p_i in range(n_tta):
            sup_copy = list(sup_pairs)
            rng = random.Random(SEED * 1000 + idx * 19 + p_i)
            rng.shuffle(sup_copy)
            prompt = build_interleaved_support_prefix(sup_copy, q_words[0])
            by_m[len(q_words)].append((rid, prompt, q_words, p_i))

    per_rid_perms = defaultdict(lambda: [[] for _ in range(n_tta)])
    for m, tasks in sorted(by_m.items()):
        tasks.sort(key=lambda x: len(x[1]))
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start:start + batch_size]
            prompts = [c[1] for c in chunk]
            q_ws = [c[2] for c in chunk]
            beams = interleaved_batch_decode(model, prompts, q_ws, beam_size=beam_size, device=device)
            for (rid, _, _, p_i), b_list in zip(chunk, beams):
                per_rid_perms[rid][p_i] = b_list
    return per_rid_perms

def aggregate_tta(per_rid_perms, items):
    rows = []
    hit1 = hit2 = total = fb_cnt = 0
    for rid, _, _, tgt in items:
        prob_sum = defaultdict(float)
        for b_list in per_rid_perms[rid]:
            if not b_list:
                continue
            w_lps = defaultdict(list)
            for w, lp in b_list:
                w_lps[w].append(lp)
            agg_w = [(w, max(lps) + math.log(sum(math.exp(x - max(lps)) for x in lps))) for w, lps in w_lps.items()]
            m_all = max(s for _, s in agg_w)
            exps = [(w, math.exp(s - m_all)) for w, s in agg_w]
            z = sum(e for _, e in exps)
            for w, e in exps:
                prob_sum[w] += e / z
        ranked = sorted(prob_sum.items(), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", 0.5), ("e", 0.1)]
            fb_cnt += 1
        elif len(ranked) == 1:
            fb_cnt += 1
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt else "a", 1e-6))
        p1, p2 = ranked[0][0], ranked[1][0]
        if tgt:
            total += 1
            if p1 == tgt: hit1 += 1
            if p1 == tgt or p2 == tgt: hit2 += 1
        cands = [[w, round(math.log(max(p, 1e-9)), 4)] for w, p in ranked[:8]]
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps(cands)})
    return pd.DataFrame(rows), hit1 / max(1, total), hit2 / max(1, total), fb_cnt / max(1, len(items))

def parallel_tta_eval(models, items, n_tta=6, beam_size=8, batch_size=32):
    if len(models) == 1:
        return run_tta_worker(models[0], items, n_tta=n_tta, beam_size=beam_size, batch_size=batch_size, device="cuda:0")
    mid = len(items) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_tta_worker, models[0], items[:mid], n_tta, beam_size, batch_size, "cuda:0")
        f1 = ex.submit(run_tta_worker, models[1], items[mid:], n_tta, beam_size, batch_size, "cuda:1")
        r0, r1 = f0.result(), f1.result()
    r0.update(r1)
    return r0


def find_weights_path():
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f == "exp07_best.pt":
                p = os.path.join(root, f)
                print(f"Discovered weights at: {p}", flush=True)
                return p
    for root, dirs, files in os.walk("."):
        for f in files:
            if f == "exp07_best.pt":
                p = os.path.join(root, f)
                print(f"Discovered weights at: {p}", flush=True)
                return p
    # Fallback debug print
    print("Files in /kaggle/input:", flush=True)
    for root, dirs, files in os.walk("/kaggle/input"):
        print(root, files, flush=True)
    raise FileNotFoundError("exp07_best.pt not found in inputs!")

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    weights_path = find_weights_path()
    n_gpus = torch.cuda.device_count()
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(f"EXP-07 Standalone Infer | weights={weights_path} | data={data_dir} | n_gpus={n_gpus} | AMP={amp_dtype}")

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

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
    print(f"Loaded {len(test_items)} test queries across {test_df['task_id'].nunique()} tasks.", flush=True)

    ckpt = torch.load(weights_path, map_location="cpu")
    # ckpt is state_dict directly or dict with 'model'
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    eval_models = []
    for g in range(max(1, n_gpus)):
        m = InterleavedMetaTransformer(
            vocab_size=VOCAB_SIZE,
            d_model=CFG["d_model"],
            n_heads=CFG["n_heads"],
            d_ff=CFG["d_ff"],
            n_layers=CFG["n_layers"],
            dropout=0.0,
            max_len=2560,
        )
        m.load_state_dict(state_dict)
        target_device = f"cuda:{g}" if torch.cuda.is_available() else "cpu"
        m.to(target_device).eval()
        eval_models.append(m)

    print(f"Running Inference on Test Items (n={len(test_items)}, beam=8, batch_size=16, n_tta=6)...", flush=True)
    test_raw = parallel_tta_eval(eval_models, test_items, n_tta=6, beam_size=8, batch_size=16)
    test_df_out, _, _, fbt = aggregate_tta(test_raw, test_items)

    test_df_out.to_csv("exp07_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp07_test_sub.csv", index=False)

    md5 = hashlib.md5(open("exp07_test_sub.csv", "rb").read()).hexdigest()
    print(f"Done! Saved exp07_test_beams.csv and exp07_test_sub.csv")
    print(f"Stats: rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | fallback={100*fbt:.2f}% | MD5={md5}")
    print(f"Total time elapsed: {(time.time()-t0)/60.0:.2f}m")

if __name__ == "__main__":
    main()
