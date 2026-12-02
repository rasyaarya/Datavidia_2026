#!/usr/bin/env python3
"""
EXP-08-Kaggle (Dual-T4 Shot-Grouped Anti-Local-Optimum Causal Word-Interleaved 12L d512, ~39M)
Datavidia 11.0 Task 3 (100% trained from scratch on train.csv, ZERO TTT/synthetic/symbolic/LLM).

Key Upgrades over EXP-07 & Colab EXP-08 for Maximum Convergence on Kaggle 2x T4:
1. Shot-Grouped Batching: Every micro-batch uses the SAME support count K (4..12), eliminating 3x padding
   waste when mixing 6-shot (~900 tok) with 12-shot (~1700 tok) -> ~2.5x faster epochs on 2x T4!
2. Anti-Overfitting Stack: dropout=0.10, decoupled weight_decay=0.05 (2D+ non-embed only),
   Stochastic Support-Count Curriculum (K in {4,5,6,7,8,10,12}), prefix truncation, EMA (decay=0.999).
3. Exact folds_seed42.parquet split (FOLD_SEED=42) for apples-to-apples OOF ensembling, with
   independent TRAIN_SEED=108 for trajectory diversity vs SEED=42 runs.
4. Full 10h Kaggle budget (max_train_minutes=560 -> ~45-50 epochs) + Dual-GPU parallel M=6 TTA beam=8.
"""

import os
import copy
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
from torch.utils.data import Dataset, DataLoader, Sampler

FOLD_SEED = 42
TRAIN_SEED = 108

def seed_everything(seed: int = TRAIN_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

CFG = {
    "d_model": 512,
    "n_heads": 8,
    "d_ff": 1408,
    "n_layers": 12,
    "dropout": 0.10,
    "max_seq_len": 2048,
    "batch_size": 32,      # 16 per T4 across 2x T4 (or 16 on 1 GPU)
    "grad_accum": 2,       # effective batch = 64
    "lr": 6e-4,
    "min_lr": 1.5e-5,
    "weight_decay": 0.05,
    "ema_decay": 0.999,
    "warmup_epochs": 2,
    "max_epochs": 50,
    "max_train_minutes": 560.0,  # ~9.3h train + ~90m full OOF/Test M=6 TTA < 12h Kaggle limit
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
        "/home/hilal/kuliah/datavidia/task3/data",
    ]:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    for root, _, files in os.walk("/kaggle/input"):
        if "train.csv" in files and "test.csv" in files:
            return root
    raise FileNotFoundError("Could not locate train.csv!")

def build_folds(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = FOLD_SEED):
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
    wi, wo = inp_sent.split(" "), out_sent.split(" ")
    n = len(wi)
    for idx, (a, b) in enumerate(zip(wi, wo)):
        in_t = encode_word(a)
        out_t = encode_word(b)
        is_last = (idx == n - 1)
        w_cur = final_word_weight if is_last else word_weight
        sep = end_tok if is_last else WSEP_ID
        toks.extend(in_t); wgts.extend([0.0] * len(in_t))
        toks.append(IO_ID); wgts.append(0.0)
        toks.extend(out_t); wgts.extend([w_cur] * len(out_t))
        toks.append(sep); wgts.append(w_cur)

def build_interleaved_support_prefix(support_pairs, first_q_word: str):
    toks = [BOS_ID]
    for sin, sout in support_pairs:
        wi, wo = sin.split(" "), sout.split(" ")
        for idx, (a, b) in enumerate(zip(wi, wo)):
            toks.extend(encode_word(a))
            toks.append(IO_ID)
            toks.extend(encode_word(b))
            toks.append(SEP_ID if idx == len(wi) - 1 else WSEP_ID)
    toks.append(Q_ID)
    toks.extend(encode_word(first_q_word))
    toks.append(IO_ID)
    return toks

# =============================================================================
# SHOT-GROUPED ANTI-OVERFIT DATASET (~2.5x FASTER ON 2x T4!)
# =============================================================================
class ShotGroupedInterleavedDataset(Dataset):
    def __init__(self, task_data: dict, max_seq_len: int = 2048):
        self.task_ids = sorted(task_data.keys())
        self.task_data = task_data
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, item):
        # item is (idx, target_k) emitted by ShotGroupedBatchSampler
        idx, target_k = item
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows == 13:
            if random.random() < 0.70:
                q_item = rows[random.randint(8, 12)]
                q_in, q_out = q_item[1], q_item[2]
                if target_k <= 6:
                    sup_chosen = random.sample(rows[:8], target_k)
                else:
                    sup_pool = [x for x in rows if x[0] != q_item[0]]
                    sup_chosen = random.sample(sup_pool, min(target_k, len(sup_pool)))
            else:
                q_item = rows[random.randint(0, 7)]
                wi, wo = q_item[1].split(" "), q_item[2].split(" ")
                cut = random.randint(1, len(wi))
                q_in, q_out = " ".join(wi[:cut]), " ".join(wo[:cut])
                sup_pool = [x for x in rows if x[0] != q_item[0]]
                sup_chosen = random.sample(sup_pool, min(target_k, len(sup_pool)))
        else:
            q_item = rows[random.randint(0, n_rows - 1)]
            wi, wo = q_item[1].split(" "), q_item[2].split(" ")
            cut = random.randint(1, len(wi)) if random.random() < 0.5 else len(wi)
            q_in, q_out = " ".join(wi[:cut]), " ".join(wo[:cut])
            sup_pool = [x for x in rows if x[0] != q_item[0]]
            sup_chosen = random.sample(sup_pool, min(target_k, len(sup_pool)))

        random.shuffle(sup_chosen)
        toks, wgts = [BOS_ID], []
        for s_i, row in enumerate(sup_chosen):
            w_sup = 0.25 if s_i == 0 else 1.0
            append_interleaved_sentence(toks, wgts, row[1], row[2], w_sup, w_sup, SEP_ID)
        toks.append(Q_ID); wgts.append(0.0)
        append_interleaved_sentence(toks, wgts, q_in, q_out, 1.5, 3.5, EOS_ID)

        if len(toks) > self.max_seq_len:
            toks = toks[-self.max_seq_len:]
            wgts = wgts[-(self.max_seq_len - 1):]
        return toks, wgts

class ShotGroupedBatchSampler(Sampler):
    """Assigns one curriculum shot-count K per batch so 6-shot batches NEVER pad to 12-shot lengths."""
    def __init__(self, n_items: int, batch_size: int):
        self.n_items = n_items
        self.batch_size = batch_size
        # Curriculum distribution: 15% (4,5), 55% (6), 30% (7,8,10,12)
        self.k_pool = [4, 5, 5] + [6] * 11 + [7, 8, 8, 10, 10, 12]

    def __iter__(self):
        indices = list(range(self.n_items))
        random.shuffle(indices)
        n_batches = len(indices) // self.batch_size
        for b in range(n_batches):
            k = random.choice(self.k_pool)
            chunk = indices[b * self.batch_size:(b + 1) * self.batch_size]
            yield [(idx, k) for idx in chunk]

    def __len__(self):
        return self.n_items // self.batch_size

def collate_train(batch):
    tok_list, w_list = zip(*batch)
    raw_max = max(len(x) for x in tok_list)
    # Pad to multiple of 8 + 1 so inp/tgt have length multiple of 8 for T4 Tensor Cores
    max_l = ((raw_max - 1 + 7) // 8) * 8 + 1
    ids = torch.full((len(batch), max_l), PAD_ID, dtype=torch.long)
    wgt = torch.zeros((len(batch), max_l - 1), dtype=torch.float32)
    for i, (t, w) in enumerate(zip(tok_list, w_list)):
        ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        wgt[i, :len(w)] = torch.tensor(w, dtype=torch.float32)
    return ids, wgt

# =============================================================================
# MODEL + EMA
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
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos.type_as(x), sin.type_as(x)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class CausalBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1408, dropout=0.10):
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
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=512, n_heads=8, d_ff=1408, n_layers=12, dropout=0.10, max_len=2560):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.emb_drop = nn.Dropout(dropout * 0.5)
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
        x = self.emb_drop(self.embed(ids))
        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0)
        for layer in self.layers:
            x, _ = layer(x, cos, sin)
        return self.lm_head(self.norm(x))

    def step_with_pos(self, ids, pos_ids, past_kvs=None, attn_mask=None):
        x = self.embed(ids)
        pos_c = pos_ids.clamp(0, self.rope_cos.size(0) - 1)
        cos = self.rope_cos[pos_c].unsqueeze(1)
        sin = self.rope_sin[pos_c].unsqueeze(1)
        new_kvs = []
        for i, layer in enumerate(self.layers):
            x, nkv = layer(x, cos, sin, kv_cache=(past_kvs[i] if past_kvs is not None else None), attn_mask=attn_mask)
            new_kvs.append(nkv)
        return self.lm_head(self.norm(x))[:, -1, :], new_kvs

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        raw = model.module if hasattr(model, "module") else model
        self.shadow = {k: v.detach().clone().float() for k, v in raw.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        for k, v in raw.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def apply_to(self, target_model: nn.Module):
        st = target_model.state_dict()
        target_model.load_state_dict({k: v.to(st[k].device, dtype=st[k].dtype) for k, v in self.shadow.items()})

# =============================================================================
# WORD-BY-WORD GREEDY PREFIX + 100% DEDICATED BEAM=8 FINAL WORD
# =============================================================================
@torch.no_grad()
def interleaved_batch_decode(model, prompts, q_words_list, beam_size=8, amp_dtype=torch.float16, device="cuda:0"):
    B = len(prompts)
    M = len(q_words_list[0])
    max_p = max(len(p) for p in prompts)
    use_amp = str(device).startswith("cuda")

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

    if use_amp:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits, past_kvs = model.step_with_pos(inp, pos_mat, past_kvs=None, attn_mask=prefill_mask)
    else:
        logits, past_kvs = model.step_with_pos(inp, pos_mat, past_kvs=None, attn_mask=prefill_mask)
    kv_valid = valid_mask

    for w_idx in range(M - 1):
        done = torch.zeros(B, dtype=torch.bool, device=device)
        lg = logits.float()
        for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID):
            lg[:, bad_id] = -1e9
        tok = lg.argmax(dim=-1)
        for step in range(20):
            is_active = ~done
            kv_valid = torch.cat([kv_valid, is_active.unsqueeze(1)], dim=1)
            step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, past_kvs = model.step_with_pos(tok.unsqueeze(1), cur_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
            else:
                logits, past_kvs = model.step_with_pos(tok.unsqueeze(1), cur_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
            cur_pos = cur_pos + is_active.long()
            done = done | (tok == WSEP_ID)
            if done.all():
                break
            lg = logits.float()
            for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
                lg[:, bad_id] = -1e9
            tok = lg.argmax(dim=-1)
            if step == 18:
                tok = torch.where(done, tok, torch.full_like(tok, WSEP_ID))

        next_seqs = [encode_word(q_words_list[b][w_idx + 1]) + [IO_ID] for b in range(B)]
        max_nw = max(len(s) for s in next_seqs)
        for j in range(max_nw):
            t_j = torch.full((B,), PAD_ID, dtype=torch.long, device=device)
            act_j = torch.zeros(B, dtype=torch.bool, device=device)
            for b in range(B):
                if j < len(next_seqs[b]):
                    t_j[b] = next_seqs[b][j]; act_j[b] = True
            kv_valid = torch.cat([kv_valid, act_j.unsqueeze(1)], dim=1)
            step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    step_logits, past_kvs = model.step_with_pos(t_j.unsqueeze(1), cur_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
            else:
                step_logits, past_kvs = model.step_with_pos(t_j.unsqueeze(1), cur_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
            logits = torch.where(act_j.unsqueeze(1), step_logits, logits)
            cur_pos = cur_pos + act_j.long()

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
    scores, tok_idx = lp0.topk(beam_size, dim=-1)
    seqs = tok_idx.unsqueeze(-1)
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)
    cur_tok = tok_idx.view(B * beam_size, 1)
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)

    for step in range(1, 22):
        if finished.all():
            break
        kv_valid = torch.cat([kv_valid, torch.ones((B * beam_size, 1), dtype=torch.bool, device=device)], dim=1)
        step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, past_kvs = model.step_with_pos(cur_tok, b_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
        else:
            logits, past_kvs = model.step_with_pos(cur_tok, b_pos.unsqueeze(1), past_kvs=past_kvs, attn_mask=step_mask)
        b_pos = b_pos + 1
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9
        if finished.any():
            fin_lp = torch.full_like(log_probs, -1e9); fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), fin_lp, log_probs)
        cand = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = cand.view(B, -1).topk(beam_size, dim=-1)
        beam_idx = top_idx // VOCAB_SIZE
        tok_idx = top_idx % VOCAB_SIZE
        flat_b = (batch_offsets + beam_idx).view(-1)
        past_kvs = [(k.index_select(0, flat_b), v.index_select(0, flat_b)) for (k, v) in past_kvs]
        seqs = torch.cat([torch.gather(seqs, 1, beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))), tok_idx.unsqueeze(-1)], dim=-1)
        cur_tok = tok_idx.view(B * beam_size, 1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)

    seqs_cpu, scores_cpu = seqs.cpu().tolist(), scores.cpu().tolist()
    return [
        [(decode_word(seqs_cpu[b][k]), float(scores_cpu[b][k])) for k in range(beam_size) if decode_word(seqs_cpu[b][k])]
        for b in range(B)
    ]

def run_tta_worker(model, items, n_tta=6, beam_size=8, batch_size=32, amp_dtype=torch.float16, device="cuda:0"):
    by_m = defaultdict(list)
    for idx, (rid, q_in, sup_pairs, tgt) in enumerate(items):
        q_words = q_in.split(" ")
        for p_i in range(n_tta):
            sup_copy = list(sup_pairs)
            random.Random(FOLD_SEED * 1000 + idx * 19 + p_i).shuffle(sup_copy)
            by_m[len(q_words)].append((rid, build_interleaved_support_prefix(sup_copy, q_words[0]), q_words, p_i))

    per_rid = defaultdict(lambda: [[] for _ in range(n_tta)])
    for m, tasks in sorted(by_m.items()):
        tasks.sort(key=lambda x: len(x[1]))
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start:start + batch_size]
            beams = interleaved_batch_decode(model, [c[1] for c in chunk], [c[2] for c in chunk], beam_size=beam_size, amp_dtype=amp_dtype, device=device)
            for (rid, _, _, p_i), b_list in zip(chunk, beams):
                per_rid[rid][p_i] = b_list
    return per_rid

def aggregate_tta(per_rid_perms, items):
    rows, hit1, hit2, total, fb = [], 0, 0, 0, 0
    for rid, _, _, tgt in items:
        prob_sum = defaultdict(float)
        for b_list in per_rid_perms[rid]:
            if not b_list: continue
            w_lps = defaultdict(list)
            for w, lp in b_list: w_lps[w].append(lp)
            agg = [(w, max(lps) + math.log(sum(math.exp(x - max(lps)) for x in lps))) for w, lps in w_lps.items()]
            m_all = max(s for _, s in agg)
            exps = [(w, math.exp(s - m_all)) for w, s in agg]
            z = sum(e for _, e in exps)
            for w, e in exps: prob_sum[w] += e / z
        ranked = sorted(prob_sum.items(), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", 0.5), ("e", 0.1)]; fb += 1
        elif len(ranked) == 1:
            fb += 1
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt else "a", 1e-6))
        p1, p2 = ranked[0][0], ranked[1][0]
        if tgt:
            total += 1
            if p1 == tgt: hit1 += 1
            if p1 == tgt or p2 == tgt: hit2 += 1
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps([[w, round(math.log(max(p, 1e-9)), 4)] for w, p in ranked[:8]])})
    return pd.DataFrame(rows), hit1 / max(1, total), hit2 / max(1, total), fb / max(1, len(items))

def parallel_tta_eval(models, items, n_tta=6, beam_size=8, batch_size=32, amp_dtype=torch.float16):
    if len(models) == 1:
        return run_tta_worker(models[0], items, n_tta=n_tta, beam_size=beam_size, batch_size=batch_size, amp_dtype=amp_dtype, device="cuda:0")
    mid = len(items) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_tta_worker, models[0], items[:mid], n_tta, beam_size, batch_size, amp_dtype, "cuda:0")
        f1 = ex.submit(run_tta_worker, models[1], items[mid:], n_tta, beam_size, batch_size, amp_dtype, "cuda:1")
        r0, r1 = f0.result(), f1.result()
    r0.update(r1)
    return r0

def main():
    seed_everything(TRAIN_SEED)
    t0 = time.time()
    data_dir = find_data_dir()
    n_gpus = torch.cuda.device_count()
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16
    use_scaler = (amp_dtype == torch.float16)

    micro_bs = CFG["batch_size"] if n_gpus >= 2 else 16
    grad_accum = CFG["grad_accum"] if n_gpus >= 2 else 4
    print(f"EXP-08-Kaggle Shot-Grouped Causal WI 12L d512 | data={data_dir} | n_gpus={n_gpus} | AMP={amp_dtype} | bs={micro_bs}x{grad_accum}=64 | seed={TRAIN_SEED}", flush=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = build_folds(train_df, test_df, seed=FOLD_SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    train_rows = merged[merged["row_role"].isin(["train", "train_and_val_seen_support"])]
    train_task_data = defaultdict(list)
    for tid, ridx, inp, out in zip(train_rows["task_id"], train_rows["row_idx"], train_rows["input"], train_rows["output"]):
        train_task_data[tid].append((int(ridx), inp, out))
    for tid in train_task_data:
        train_task_data[tid].sort(key=lambda x: x[0])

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

    train_ds = ShotGroupedInterleavedDataset(train_task_data, max_seq_len=CFG["max_seq_len"])
    batch_sampler = ShotGroupedBatchSampler(len(train_ds), batch_size=micro_bs)
    train_dl = DataLoader(
        train_ds, batch_sampler=batch_sampler,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True,
    )

    base_model = InterleavedMetaTransformer(
        vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"],
        d_ff=CFG["d_ff"], n_layers=CFG["n_layers"], dropout=CFG["dropout"],
        max_len=CFG["max_seq_len"] + 256,
    ).cuda()
    print(f"Model params: {sum(p.numel() for p in base_model.parameters())/1e6:.2f}M", flush=True)

    decay_params, no_decay_params = [], []
    for n, p in base_model.named_parameters():
        if not p.requires_grad: continue
        if p.dim() >= 2 and "embed" not in n and "lm_head" not in n:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    model = nn.DataParallel(base_model) if n_gpus > 1 else base_model
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": CFG["weight_decay"]},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=CFG["lr"], betas=(0.9, 0.95))

    steps_per_ep = len(train_dl) // grad_accum
    total_steps = CFG["max_epochs"] * steps_per_ep
    warmup_steps = CFG["warmup_epochs"] * steps_per_ep

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(CFG["min_lr"] / CFG["lr"], 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema = ModelEMA(base_model, decay=CFG["ema_decay"])
    ema_eval_model = copy.deepcopy(base_model).eval()

    best_score = -1.0
    best_ckpt = "exp08k_best.pt"
    last_ckpt = "exp08k_last.pt"
    val_unseen_fast = val_unseen[:300]
    val_seen_fast = val_seen[:150]

    for epoch in range(1, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (ids, wgt) in enumerate(train_dl, 1):
            ids = ids.cuda(non_blocking=True)
            wgt = wgt.cuda(non_blocking=True)
            inp, tgt = ids[:, :-1], ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(inp)
                per_tok = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1),
                    ignore_index=PAD_ID, reduction="none"
                ).view_as(tgt)
                loss = (per_tok * wgt).sum() / wgt.sum().clamp_min(1.0)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()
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

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] loss={loss_sum/max(1,n_steps):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            ema.apply_to(ema_eval_model)
            ema_eval_model.eval()
            u_raw = run_tta_worker(ema_eval_model, val_unseen_fast, n_tta=1, beam_size=6, batch_size=32, amp_dtype=amp_dtype, device="cuda:0")
            s_raw = run_tta_worker(ema_eval_model, val_seen_fast, n_tta=1, beam_size=6, batch_size=24, amp_dtype=amp_dtype, device="cuda:0")
            _, u1, u2, fbu = aggregate_tta(u_raw, val_unseen_fast)
            _, s1, s2, _ = aggregate_tta(s_raw, val_seen_fast)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> EMA FastVal(1x,b6): TW-Acc@2={tw:.5f} | UnseenT(300)={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_eval_model.state_dict(), best_ckpt)
                print(f"  >> Saved new best EMA checkpoint ({best_score:.5f})", flush=True)
            torch.save({
                "epoch": epoch,
                "model": base_model.state_dict(),
                "ema": ema.shadow,
                "best_score": best_score,
            }, last_ckpt)

        if elapsed_min >= CFG["max_train_minutes"]:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping training.", flush=True)
            break

    del model, base_model, ema_eval_model, optimizer, scheduler, ema
    torch.cuda.empty_cache()

    state = torch.load(best_ckpt, map_location="cpu")
    eval_models = []
    for g in range(min(2, n_gpus)):
        m = InterleavedMetaTransformer(
            vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"],
            d_ff=CFG["d_ff"], n_layers=CFG["n_layers"], dropout=0.0, max_len=CFG["max_seq_len"] + 256
        )
        m.load_state_dict(state)
        m.to(f"cuda:{g}").eval()
        eval_models.append(m)

    print(f"Running FULL OOF EXP-08-Kaggle (beam={CFG['beam_size']}, M={CFG['n_tta']} TTA)...", flush=True)
    oof_raw_u = parallel_tta_eval(eval_models, val_unseen, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=32, amp_dtype=amp_dtype)
    oof_raw_s = parallel_tta_eval(eval_models, val_seen, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=24, amp_dtype=amp_dtype)
    df_u, u1, u2, fbu = aggregate_tta(oof_raw_u, val_unseen)
    df_s, s1, s2, fbs = aggregate_tta(oof_raw_s, val_seen)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([df_u, df_s], ignore_index=True).to_csv("exp08k_val_oof.csv", index=False)

    print("\n=== FINAL EXP-08-KAGGLE FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)

    print(f"Running FULL Test EXP-08-Kaggle (beam={CFG['beam_size']}, M={CFG['n_tta']} TTA)...", flush=True)
    test_raw = parallel_tta_eval(eval_models, test_items, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=32, amp_dtype=amp_dtype)
    test_df_out, _, _, fbt = aggregate_tta(test_raw, test_items)
    test_df_out.to_csv("exp08k_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp08k_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp08k_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp08k_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | "
          f"fallback={100*fbt:.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
