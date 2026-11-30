#!/usr/bin/env python3
"""
EXP-04: Branch B (Orthogonal) — Decoder-Only Causal Meta-Transformer (From Scratch, Non-LLM)
Architecture: 10-layer Causal Transformer with RoPE, RMSNorm, SwiGLU, KV-Cached Beam Search.
Key Innovation: Dense All-Sentence Output Loss across EVERY support & query output in the episode!
Sequence: s1_in <IO> s1_out <SEP> s2_in <IO> s2_out <SEP> ... <SEP> <Q> q_in <IO> q_out <EOS>
Loss computed on s2_out .. sK_out (weight=1.0) + q_out prefix (1.5) + q_out last word (3.0).
Datavidia 11.0 Task 3 (SEED=42).
"""

import os
import json
import math
import time
import random
import hashlib
from collections import defaultdict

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
    "d_model": 384,
    "n_heads": 6,
    "d_ff": 1024,  # SwiGLU 3 projections -> ~same params as 1536 standard FFN
    "n_layers": 10,
    "dropout": 0.0,
    "max_seq_len": 2048,
    "batch_size": 64,
    "grad_accum": 1,
    "lr": 1e-3,
    "min_lr": 3e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 1,
    "max_epochs": 45,
    "max_train_minutes": 75.0,
    "beam_size": 4,
    "eval_every": 2,
    "num_workers": 2,
}

W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0

PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, SPACE_ID = 0, 1, 2, 3, 4, 5, 6
UNK_ID = 33
VOCAB_SIZE = 34
CHAR2ID = {" ": SPACE_ID}
ID2CHAR = {SPACE_ID: " "}
for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    CHAR2ID[ch] = 7 + i
    ID2CHAR[7 + i] = ch

def encode_str(s: str):
    return [CHAR2ID.get(c, UNK_ID) for c in s]

def decode_ids(ids):
    out = []
    for idx in ids:
        if idx == EOS_ID:
            break
        if idx in ID2CHAR:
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
    raise FileNotFoundError("Could not locate train.csv and test.csv!")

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

def build_causal_prompt(support_pairs, q_in: str):
    toks = [BOS_ID]
    for sin, sout in support_pairs:
        toks.extend(encode_str(sin))
        toks.append(IO_ID)
        toks.extend(encode_str(sout))
        toks.append(SEP_ID)
    toks.append(Q_ID)
    toks.extend(encode_str(q_in))
    toks.append(IO_ID)
    return toks

class TrainCausalEpisodeDataset(Dataset):
    """Causal meta-learning episode with dense loss on s2..sK outputs + q output."""
    def __init__(self, task_data: dict, tasks_per_epoch_mult: int = 2):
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
                if random.random() < 0.82:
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
            sup_chosen = random.sample(sup_pool, 6 if random.random() < 0.7 else min(9, len(sup_pool)))

        random.shuffle(sup_chosen)
        toks = [BOS_ID]
        wgts = []  # aligned with toks[1:]

        for s_i, r in enumerate(sup_chosen):
            in_t = encode_str(r[1])
            out_t = encode_str(r[2])
            toks.extend(in_t)
            wgts.extend([0.0] * len(in_t))
            toks.append(IO_ID)
            wgts.append(0.0)
            toks.extend(out_t)
            # Skip loss on 1st support output (machine unseen); compute dense loss on 2nd..Kth support!
            w_sup = 0.0 if s_i == 0 else 1.0
            wgts.extend([w_sup] * len(out_t))
            toks.append(SEP_ID)
            wgts.append(w_sup)

        # Query part
        toks.append(Q_ID)
        wgts.append(0.0)
        qi_t = encode_str(q_in)
        toks.extend(qi_t)
        wgts.extend([0.0] * len(qi_t))
        toks.append(IO_ID)
        wgts.append(0.0)

        qo_t = encode_str(q_out)
        last_sp = -1
        for i, t in enumerate(qo_t):
            if t == SPACE_ID:
                last_sp = i
        toks.extend(qo_t)
        for i in range(len(qo_t)):
            wgts.append(3.0 if i > last_sp else 1.5)
        toks.append(EOS_ID)
        wgts.append(3.0)

        # Truncate safely if ever > max_seq_len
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
# MODEL: CAUSAL META-TRANSFORMER (RMSNorm + RoPE + SwiGLU + KV-Cache)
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

def apply_rope(x, cos, sin):
    # x: (B, H, T, Dh), cos/sin: (T, Dh/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)

class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05):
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
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
                is_causal=(attn_mask is None)
            )
        new_kv = (k, v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.wo(out))

        h2 = self.norm2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x, new_kv

class CausalMetaTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1024,
                 n_layers=10, dropout=0.05, max_len=2560):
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
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for layer in self.layers:
            x, _ = layer(x, cos, sin)
        return self.lm_head(self.norm(x))

    def prefill_and_step(self, ids, pos_offset=0, past_kvs=None, attn_mask=None):
        T = ids.size(1)
        x = self.embed(ids)
        cos = self.rope_cos[pos_offset:pos_offset + T]
        sin = self.rope_sin[pos_offset:pos_offset + T]
        new_kvs = []
        for i, layer in enumerate(self.layers):
            kv = past_kvs[i] if past_kvs is not None else None
            x, nkv = layer(x, cos, sin, kv_cache=kv, attn_mask=attn_mask)
            new_kvs.append(nkv)
        logits = self.lm_head(self.norm(x))[:, -1, :]
        return logits, new_kvs

@torch.no_grad()
def causal_beam_search_batch(model, prompt_list, beam_size=6, max_len=120, amp_dtype=torch.float16):
    """Left-padded prefill + KV-cached beam search for CausalMetaTransformer."""
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    B = len(prompt_list)
    device = next(raw.parameters()).device
    max_p = max(len(p) for p in prompt_list)

    # Left-pad so the last token of every prompt is at index max_p - 1!
    inp = torch.full((B, max_p), PAD_ID, dtype=torch.long, device=device)
    valid_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
    for i, p in enumerate(prompt_list):
        inp[i, max_p - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        valid_mask[i, max_p - len(p):] = True

    # Causal + left-pad mask for prefill: (B, 1, max_p, max_p)
    causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=device))
    prefill_mask = causal.unsqueeze(0).unsqueeze(1) & valid_mask.unsqueeze(1).unsqueeze(2)
    # Ensure padded query rows have at least 1 True to avoid NaN softmax
    diag = torch.eye(max_p, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(1)
    prefill_mask = prefill_mask | diag

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits, past_kvs = raw.prefill_and_step(inp, pos_offset=0, past_kvs=None, attn_mask=prefill_mask)

    # Expand KV cache for beam_size
    past_kvs = [
        (
            k.unsqueeze(1).expand(B, beam_size, k.size(1), k.size(2), k.size(3)).reshape(B * beam_size, k.size(1), k.size(2), k.size(3)),
            v.unsqueeze(1).expand(B, beam_size, v.size(1), v.size(2), v.size(3)).reshape(B * beam_size, v.size(1), v.size(2), v.size(3)),
        )
        for (k, v) in past_kvs
    ]
    # Valid mask for subsequent steps: (B*K, 1, 1, cur_total_len)
    kv_valid = valid_mask.unsqueeze(1).expand(B, beam_size, max_p).reshape(B * beam_size, max_p)

    # Step 0 from prefill logits
    lp0 = F.log_softmax(logits.float(), dim=-1)
    for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
        lp0[:, bad_id] = -1e9
    scores, tok_idx = lp0.topk(beam_size, dim=-1)  # (B, K)
    seqs = tok_idx.unsqueeze(-1)  # (B, K, 1)
    finished = (tok_idx == EOS_ID)
    cur_tok = tok_idx.view(B * beam_size, 1)
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)

    for step in range(1, max_len):
        if finished.all():
            break
        kv_valid = torch.cat([kv_valid, torch.ones((B * beam_size, 1), dtype=torch.bool, device=device)], dim=1)
        step_mask = kv_valid.unsqueeze(1).unsqueeze(2)  # (BK, 1, 1, L)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits, past_kvs = raw.prefill_and_step(
                cur_tok, pos_offset=max_p + step - 1, past_kvs=past_kvs, attn_mask=step_mask
            )
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9

        if finished.any():
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), fin_lp, log_probs)

        cand_scores = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = cand_scores.view(B, -1).topk(beam_size, dim=-1)
        beam_idx = top_idx // VOCAB_SIZE
        tok_idx = top_idx % VOCAB_SIZE

        flat_b = (batch_offsets + beam_idx).view(-1)
        past_kvs = [(k.index_select(0, flat_b), v.index_select(0, flat_b)) for (k, v) in past_kvs]

        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        cur_tok = tok_idx.view(B * beam_size, 1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)

    results = []
    seqs_cpu = seqs.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
    for b in range(B):
        word_lps = defaultdict(list)
        for k in range(beam_size):
            sent = decode_ids(seqs_cpu[b][k])
            if not sent:
                continue
            last_w = sent.split(" ")[-1].strip()
            if not last_w:
                continue
            word_lps[last_w].append(float(scores_cpu[b][k]))
        agg = []
        for w, lps in word_lps.items():
            m = max(lps)
            agg.append((w, m + math.log(sum(math.exp(x - m) for x in lps))))
        agg.sort(key=lambda x: -x[1])
        if not agg:
            agg = [("a", -100.0), ("e", -101.0)]
        elif len(agg) == 1:
            alt = agg[0][0] + "a" if len(agg[0][0]) < 18 else agg[0][0][:-1]
            agg.append((alt if alt else "a", agg[0][1] - 10.0))
        results.append(agg)
    return results

@torch.no_grad()
def evaluate_items(model, items, batch_size=32, beam_size=6, amp_dtype=torch.float16):
    # Sort by query length to keep decode lengths tight
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    sorted_items = [items[i] for i in order]
    out_map = {}
    hit1_sum, hit2_sum, total = 0, 0, 0

    for start in range(0, len(sorted_items), batch_size):
        chunk = sorted_items[start:start + batch_size]
        prompts = [build_causal_prompt(it[2], it[1]) for it in chunk]
        max_words = max(len(it[1].split(" ")) for it in chunk)
        max_gen = min(126, max(24, max_words * 16 + 12))
        beams = causal_beam_search_batch(model, prompts, beam_size=beam_size, max_len=max_gen, amp_dtype=amp_dtype)
        for it, b_list in zip(chunk, beams):
            rid, _, _, tgt = it
            p1, p2 = b_list[0][0], b_list[1][0]
            if tgt:
                total += 1
                if p1 == tgt:
                    hit1_sum += 1
                if p1 == tgt or p2 == tgt:
                    hit2_sum += 1
            out_map[rid] = {
                "row_id": rid, "pred_1": p1, "pred_2": p2,
                "cands": json.dumps([[w, round(s, 4)] for w, s in b_list[:beam_size]]),
            }
    rows = [out_map[it[0]] for it in items]
    return pd.DataFrame(rows), hit1_sum / max(1, total), hit2_sum / max(1, total)

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"EXP-04 Causal Meta-Transformer (Branch B) | Data dir: {data_dir}")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    print(f"GPU0: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'} | AMP={amp_dtype} | scaler={use_scaler}")

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = build_folds(train_df, test_df, seed=SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    train_rows = merged[merged["row_role"].isin(["train", "train_and_val_seen_support"])]
    train_task_data = defaultdict(list)
    for tid, ridx, inp, out in zip(train_rows["task_id"], train_rows["row_idx"], train_rows["input"], train_rows["output"]):
        train_task_data[tid].append((int(ridx), inp, out))
    for tid in train_task_data:
        train_task_data[tid].sort(key=lambda x: x[0])

    vu_sup_map = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "val_support", "task_id"],
        merged.loc[merged["row_role"] == "val_support", "input"],
        merged.loc[merged["row_role"] == "val_support", "output"],
    ):
        vu_sup_map[tid].append((inp, out))
    val_unseen_items = [
        (r["row_id"], r["input"], vu_sup_map[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_query"].iterrows()
    ]

    vs_sup_map = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "task_id"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "input"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "output"],
    ):
        vs_sup_map[tid].append((inp, out))
    val_seen_items = [
        (r["row_id"], r["input"], vs_sup_map[r["task_id"]], r["output"].split(" ")[-1])
        for _, r in merged[merged["row_role"] == "val_seen_query"].iterrows()
    ]

    test_sup_map = defaultdict(list)
    for _, r in test_df[test_df["role"] == "support"].iterrows():
        test_sup_map[r["task_id"]].append((r["input"], r["output"]))
    tr_test_ids = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df["task_id"].isin(tr_test_ids)].iterrows():
        test_sup_map[r["task_id"]].append((r["input"], r["output"]))
    test_q_map = {
        r["row_id"]: (r["row_id"], r["input"], test_sup_map[r["task_id"]], "")
        for _, r in test_df[test_df["role"] == "query"].iterrows()
    }
    test_items = [test_q_map[rid] for rid in sub_sample["row_id"]]

    train_ds = TrainCausalEpisodeDataset(train_task_data, tasks_per_epoch_mult=2)
    train_dl = DataLoader(
        train_ds, batch_size=CFG["batch_size"], shuffle=True,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True
    )

    model = CausalMetaTransformer(
        vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"],
        d_ff=CFG["d_ff"], n_layers=CFG["n_layers"], dropout=CFG["dropout"],
        max_len=CFG["max_seq_len"] + 256,
    ).cuda()
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"], betas=(0.9, 0.95))
    steps_per_ep = len(train_dl) // CFG["grad_accum"]
    total_steps = CFG["max_epochs"] * steps_per_ep
    warmup_steps = CFG["warmup_epochs"] * steps_per_ep
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(CFG["min_lr"] / CFG["lr"], 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_ckpt = "exp04_best.pt"
    val_unseen_fast = val_unseen_items[:300]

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
                loss_scaled = loss / CFG["grad_accum"]

            scaler.scale(loss_scaled).backward()
            loss_sum += loss.item()
            n_steps += 1

            if step_i % CFG["grad_accum"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] loss={loss_sum/max(1,n_steps):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            _, u1, u2 = evaluate_items(model, val_unseen_fast, batch_size=64, beam_size=2, amp_dtype=amp_dtype)
            _, s1, s2 = evaluate_items(model, val_seen_items[:150], batch_size=64, beam_size=2, amp_dtype=amp_dtype)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> FastVal: TW-Acc@2={tw:.5f} | UnseenT(300) Acc@2={u2:.5f} (Acc@1={u1:.5f}) | SeenTR(150) Acc@2={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                raw = model.module if hasattr(model, "module") else model
                torch.save(raw.state_dict(), best_ckpt)
                print(f"  >> Saved new best ({best_score:.5f})", flush=True)

        if elapsed_min >= CFG["max_train_minutes"]:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping.", flush=True)
            break

    raw = model.module if hasattr(model, "module") else model
    if os.path.exists(best_ckpt):
        raw.load_state_dict(torch.load(best_ckpt, map_location="cuda"))

    print("Running FULL OOF evaluation (beam=4)...", flush=True)
    oof_u, u1, u2 = evaluate_items(model, val_unseen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    oof_s, s1, s2 = evaluate_items(model, val_seen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([oof_u, oof_s], ignore_index=True).to_csv("exp04_val_oof.csv", index=False)

    print(f"\n=== FINAL EXP-04 FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f})", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f})", flush=True)

    print("Running FULL Test inference (beam=4)...", flush=True)
    test_beams, _, _ = evaluate_items(model, test_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    test_beams.to_csv("exp04_test_beams.csv", index=False)
    sub = test_beams[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp04_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp04_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp04_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
