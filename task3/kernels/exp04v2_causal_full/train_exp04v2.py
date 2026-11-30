#!/usr/bin/env python3
"""
EXP-04v2: Full Convergence Causal Meta-Transformer (Branch B)
Warm-starts from exp04_best.pt (Epoch 6, CV 0.64242) and trains 24+ additional epochs
(= 30 total epochs) with Cosine Annealing LR (9e-4 -> 2e-5) on 2x Tesla T4 native fp16.
Includes ALL 5 fixes from submit-gate-critic:
- 65% 6-shot + 35% 8/10/12-shot mixed training
- Exact Word-Count Constrained KV-Cached Beam Search (beam=6)
- Support-Order Permutation TTA (M=4 shuffled support orders) on Dual-GPU (cuda:0 + cuda:1)
- Last-word-only vs full-sentence scoring selected strictly on OOF
- Prompt-length sorted batching
Datavidia 11.0 Task 3 (100% non-LLM, SEED=42).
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
    "d_model": 384,
    "n_heads": 6,
    "d_ff": 1024,
    "n_layers": 10,
    "dropout": 0.0,
    "max_seq_len": 2048,
    "batch_size": 64,
    "lr": 9e-4,
    "min_lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 1,
    "max_epochs": 26,
    "max_train_minutes": 310.0,  # ~5.1h training + ~25m dual-GPU 4x TTA eval = ~5.6h total
    "beam_size": 6,
    "n_tta": 4,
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

def find_file(filename: str):
    for root, _, files in os.walk("/kaggle/input"):
        if filename in files:
            return os.path.join(root, filename)
    return None

def find_data_dir():
    for c in [
        "/kaggle/input/task-3-datavidia-11-0",
        "/kaggle/input/competitions/task-3-datavidia-11-0",
        "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data",
    ]:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    p = find_file("train.csv")
    if p:
        return os.path.dirname(p)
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
    """Causal meta-learning episode: 65% 6-shot + 35% 8/10/12-shot + Dense All-Sentence Loss."""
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
        wgts = []

        for s_i, r in enumerate(sup_chosen):
            in_t = encode_str(r[1])
            out_t = encode_str(r[2])
            toks.extend(in_t)
            wgts.extend([0.0] * len(in_t))
            toks.append(IO_ID)
            wgts.append(0.0)
            toks.extend(out_t)
            w_sup = 0.0 if s_i == 0 else 1.0
            wgts.extend([w_sup] * len(out_t))
            toks.append(SEP_ID)
            wgts.append(w_sup)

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
# MODEL (IDENTICAL ARCHITECTURE TO EXP-04 FOR WARM-START)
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
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class CausalBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, d_ff=1024, dropout=0.0):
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
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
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

class CausalMetaTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1024, n_layers=10, dropout=0.0, max_len=2304):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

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
            x, nkv = layer(x, cos, sin, kv_cache=(past_kvs[i] if past_kvs is not None else None), attn_mask=attn_mask)
            new_kvs.append(nkv)
        return self.lm_head(self.norm(x))[:, -1, :], new_kvs

# =============================================================================
# EXACT WORD-COUNT CONSTRAINED BEAM SEARCH + TTA
# =============================================================================
@torch.no_grad()
def constrained_beam_search_batch(model, prompt_list, req_spaces_list, beam_size=6, max_len=124, device="cuda:0"):
    B = len(prompt_list)
    max_p = max(len(p) for p in prompt_list)
    inp = torch.full((B, max_p), PAD_ID, dtype=torch.long, device=device)
    valid_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
    for i, p in enumerate(prompt_list):
        inp[i, max_p - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        valid_mask[i, max_p - len(p):] = True

    causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=device))
    diag = torch.eye(max_p, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(1)
    prefill_mask = (causal.unsqueeze(0).unsqueeze(1) & valid_mask.unsqueeze(1).unsqueeze(2)) | diag

    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits, past_kvs = model.prefill_and_step(inp, pos_offset=0, past_kvs=None, attn_mask=prefill_mask)

    past_kvs = [
        (
            k.unsqueeze(1).expand(B, beam_size, k.size(1), k.size(2), k.size(3)).reshape(B * beam_size, k.size(1), k.size(2), k.size(3)),
            v.unsqueeze(1).expand(B, beam_size, v.size(1), v.size(2), v.size(3)).reshape(B * beam_size, v.size(1), v.size(2), v.size(3)),
        )
        for (k, v) in past_kvs
    ]
    kv_valid = valid_mask.unsqueeze(1).expand(B, beam_size, max_p).reshape(B * beam_size, max_p)
    req_sp = torch.tensor(req_spaces_list, dtype=torch.long, device=device).unsqueeze(1)

    lp0 = F.log_softmax(logits.float(), dim=-1)
    for bad_id in (PAD_ID, BOS_ID, EOS_ID, SEP_ID, IO_ID, Q_ID, SPACE_ID, UNK_ID):
        lp0[:, bad_id] = -1e9
    scores, tok_idx = lp0.topk(beam_size, dim=-1)
    seqs = tok_idx.unsqueeze(-1)
    sp_cnt = torch.zeros((B, beam_size), dtype=torch.long, device=device)
    lw_scores = torch.where(req_sp == 0, scores, torch.zeros_like(scores))
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)
    cur_tok = tok_idx.view(B * beam_size, 1)
    prev_tok = tok_idx
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)

    for step in range(1, max_len):
        if finished.all():
            break
        kv_valid = torch.cat([kv_valid, torch.ones((B * beam_size, 1), dtype=torch.bool, device=device)], dim=1)
        step_mask = kv_valid.unsqueeze(1).unsqueeze(2)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, past_kvs = model.prefill_and_step(
                cur_tok, pos_offset=max_p + step - 1, past_kvs=past_kvs, attn_mask=step_mask
            )
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9

        forbid_eos = (sp_cnt < req_sp) | (prev_tok == SPACE_ID)
        log_probs[:, :, EOS_ID] = torch.where(forbid_eos, torch.full_like(log_probs[:, :, EOS_ID], -1e9), log_probs[:, :, EOS_ID])
        forbid_sp = (sp_cnt >= req_sp) | (prev_tok == SPACE_ID)
        log_probs[:, :, SPACE_ID] = torch.where(forbid_sp, torch.full_like(log_probs[:, :, SPACE_ID], -1e9), log_probs[:, :, SPACE_ID])

        if finished.any():
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), fin_lp, log_probs)

        cand_scores = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = cand_scores.view(B, -1).topk(beam_size, dim=-1)
        beam_idx = top_idx // VOCAB_SIZE
        tok_idx = top_idx % VOCAB_SIZE
        chosen_step_lp = top_scores - torch.gather(scores, 1, beam_idx)

        flat_b = (batch_offsets + beam_idx).view(-1)
        past_kvs = [(k.index_select(0, flat_b), v.index_select(0, flat_b)) for (k, v) in past_kvs]

        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        sp_cnt_prev = torch.gather(sp_cnt, 1, beam_idx)
        fin_prev = torch.gather(finished, 1, beam_idx)
        in_last_word = (sp_cnt_prev == req_sp) & (~fin_prev)
        lw_scores = torch.gather(lw_scores, 1, beam_idx) + torch.where(in_last_word, chosen_step_lp, torch.zeros_like(chosen_step_lp))

        sp_cnt = sp_cnt_prev + (tok_idx == SPACE_ID).long()
        finished = fin_prev | (tok_idx == EOS_ID)
        cur_tok = tok_idx.view(B * beam_size, 1)
        prev_tok = tok_idx
        scores = top_scores

    seqs_cpu, full_cpu, lw_cpu = seqs.cpu().tolist(), scores.cpu().tolist(), lw_scores.cpu().tolist()
    out = []
    for b in range(B):
        beams_b = []
        for k in range(beam_size):
            sent = decode_ids(seqs_cpu[b][k])
            parts = sent.split(" ")
            if not parts:
                continue
            last_w = parts[-1].strip()
            if not last_w:
                continue
            beams_b.append((last_w, float(full_cpu[b][k]), float(lw_cpu[b][k]), len(parts) == req_spaces_list[b] + 1))
        out.append(beams_b)
    return out

def run_tta_worker(model, items, n_tta=4, beam_size=6, batch_size=48, device="cuda:0"):
    tasks = []
    for idx, (rid, q_in, sup_pairs, tgt) in enumerate(items):
        req_sp = len(q_in.split(" ")) - 1
        for p_i in range(n_tta):
            sup_copy = list(sup_pairs)
            rng = random.Random(SEED * 1000 + idx * 17 + p_i)
            rng.shuffle(sup_copy)
            tasks.append((rid, build_causal_prompt(sup_copy, q_in), req_sp, p_i))
    tasks.sort(key=lambda x: (len(x[1]), x[2]))

    per_rid_perms = defaultdict(lambda: [[] for _ in range(n_tta)])
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start:start + batch_size]
        prompts = [c[1] for c in chunk]
        req_sps = [c[2] for c in chunk]
        max_gen = min(124, max(22, (max(req_sps) + 1) * 16 + 10))
        batch_beams = constrained_beam_search_batch(model, prompts, req_sps, beam_size=beam_size, max_len=max_gen, device=device)
        for (rid, _, _, p_i), b_list in zip(chunk, batch_beams):
            per_rid_perms[rid][p_i] = b_list
    return per_rid_perms

def aggregate_tta(per_rid_perms, items, score_mode="lw"):
    rows = []
    hit1 = hit2 = total = fb_cnt = 0
    for rid, _, _, tgt in items:
        prob_sum = defaultdict(float)
        for b_list in per_rid_perms[rid]:
            if not b_list:
                continue
            exact = [x for x in b_list if x[3]]
            use_b = exact if exact else b_list
            w_lps = defaultdict(list)
            for w, full_lp, lw_lp, _ in use_b:
                w_lps[w].append(lw_lp if score_mode == "lw" else full_lp)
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

def parallel_tta_eval(models, items, n_tta=4, beam_size=6, batch_size=48):
    if len(models) == 1:
        return run_tta_worker(models[0], items, n_tta=n_tta, beam_size=beam_size, batch_size=batch_size, device="cuda:0")
    mid = len(items) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_tta_worker, models[0], items[:mid], n_tta, beam_size, batch_size, "cuda:0")
        f1 = ex.submit(run_tta_worker, models[1], items[mid:], n_tta, beam_size, batch_size, "cuda:1")
        r0, r1 = f0.result(), f1.result()
    r0.update(r1)
    return r0

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    warm_ckpt = find_file("exp04_best.pt")
    n_gpus = torch.cuda.device_count()
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    print(f"EXP-04v2 Full Convergence | data={data_dir} | warm_ckpt={warm_ckpt} | n_gpus={n_gpus} | AMP={amp_dtype}")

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

    train_ds = TrainCausalEpisodeDataset(train_task_data, tasks_per_epoch_mult=2)
    train_dl = DataLoader(
        train_ds, batch_size=CFG["batch_size"], shuffle=True,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True
    )

    model = CausalMetaTransformer(
        vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"],
        d_ff=CFG["d_ff"], n_layers=CFG["n_layers"], dropout=CFG["dropout"],
        max_len=CFG["max_seq_len"] + 256,
    )
    if warm_ckpt and os.path.exists(warm_ckpt):
        model.load_state_dict(torch.load(warm_ckpt, map_location="cpu"))
        print(f"Warm-started from {warm_ckpt}!", flush=True)
    model = model.cuda()
    if n_gpus > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"], betas=(0.9, 0.95))
    total_steps = CFG["max_epochs"] * len(train_dl)
    warmup_steps = CFG["warmup_epochs"] * len(train_dl)
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(CFG["min_lr"] / CFG["lr"], 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_ckpt = "exp04v2_best.pt"
    val_unseen_fast = val_unseen[:300]
    val_seen_fast = val_seen[:150]

    for epoch in range(1, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        for ids, wgt in train_dl:
            ids = ids.cuda(non_blocking=True)
            wgt = wgt.cuda(non_blocking=True)
            inp, tgt = ids[:, :-1], ids[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(inp)
                per_tok = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1),
                    ignore_index=PAD_ID, reduction="none"
                ).view_as(tgt)
                loss = (per_tok * wgt).sum() / wgt.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()
            n_steps += 1

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] loss={loss_sum/max(1,n_steps):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            raw_m = model.module if hasattr(model, "module") else model
            raw_m.eval()
            u_raw = run_tta_worker(raw_m, val_unseen_fast, n_tta=1, beam_size=4, batch_size=64, device="cuda:0")
            s_raw = run_tta_worker(raw_m, val_seen_fast, n_tta=1, beam_size=4, batch_size=32, device="cuda:0")
            _, u1, u2, _ = aggregate_tta(u_raw, val_unseen_fast, score_mode="lw")
            _, s1, s2, _ = aggregate_tta(s_raw, val_seen_fast, score_mode="lw")
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> FastVal(1x,b4): TW-Acc@2={tw:.5f} | UnseenT(300)={u2:.5f} (Acc@1={u1:.5f}) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(raw_m.state_dict(), best_ckpt)
                print(f"  >> Saved new best ({best_score:.5f})", flush=True)

        if elapsed_min >= CFG["max_train_minutes"]:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping training.", flush=True)
            break

    # Load best checkpoint onto 2 GPUs for fast Dual-GPU 4x TTA evaluation!
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    state = torch.load(best_ckpt, map_location="cpu")
    eval_models = []
    for g in range(min(2, n_gpus)):
        m = CausalMetaTransformer(
            vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"],
            d_ff=CFG["d_ff"], n_layers=CFG["n_layers"], dropout=0.0, max_len=CFG["max_seq_len"] + 256
        )
        m.load_state_dict(state)
        m.to(f"cuda:{g}").eval()
        eval_models.append(m)

    print(f"Running FULL OOF CleanInfer (beam={CFG['beam_size']}, M={CFG['n_tta']} TTA)...", flush=True)
    oof_raw_u = parallel_tta_eval(eval_models, val_unseen, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=48)
    oof_raw_s = parallel_tta_eval(eval_models, val_seen, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=32)

    best_mode, best_tw = "lw", -1.0
    for mode in ("lw", "full"):
        df_u, u1, u2, fbu = aggregate_tta(oof_raw_u, val_unseen, score_mode=mode)
        df_s, s1, s2, fbs = aggregate_tta(oof_raw_s, val_seen, score_mode=mode)
        tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
        tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
        print(f"=== FINAL EXP-04v2 [mode={mode}] TW-CV Acc@2={tw2:.5f} (Acc@1={tw1:.5f}) | "
              f"UnseenT={u2:.5f} (fb={100*fbu:.2f}%) | SeenTR={s2:.5f} (fb={100*fbs:.2f}%) ===", flush=True)
        if tw2 > best_tw:
            best_tw = tw2
            best_mode = mode
            pd.concat([df_u, df_s], ignore_index=True).to_csv("exp04v2_val_oof.csv", index=False)

    print(f"Running FULL Test CleanInfer (mode={best_mode}, beam={CFG['beam_size']}, M={CFG['n_tta']} TTA)...", flush=True)
    test_raw = parallel_tta_eval(eval_models, test_items, n_tta=CFG["n_tta"], beam_size=CFG["beam_size"], batch_size=48)
    test_df_out, _, _, fbt = aggregate_tta(test_raw, test_items, score_mode=best_mode)
    test_df_out.to_csv("exp04v2_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp04v2_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp04v2_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp04v2_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | "
          f"fallback={100*fbt:.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()

