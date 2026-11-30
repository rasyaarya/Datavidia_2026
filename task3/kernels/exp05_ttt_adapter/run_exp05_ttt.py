#!/usr/bin/env python3
"""
EXP-05-TTT: Per-Machine Test-Time Training (Fast-Weight Adaptation) on EXP-04v2
For each machine (T 6-shot or TR 13-shot):
1. Build M_ttt=6 shuffled support-only episodes from that machine's support sentences
   (Leave-One-Out / Dense All-Sentence Loss across s2..sK!).
2. Run K_steps=6 lightweight AdamW updates (lr=4e-5, fp16, grad_clip=1.0) on a fresh
   copy of the base checkpoint weights -> forces the model to internalize that exact
   machine's character substitution & state rules!
3. Run Exact Word-Count Constrained Beam Search (beam=6) + M=4 Support-Order TTA
   on that machine's queries, then reset weights back to base checkpoint.
4. Evaluates on 400 validation machines (2,000 Unseen T queries + 900 Seen TR queries)
   FIRST to verify TTT CV gain vs base EXP-04v2, then runs full 1,000 test machines!
Datavidia 11.0 Task 3 (SEED=42, 100% non-LLM).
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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TTT_CFG = {
    "ttt_steps": 6,
    "ttt_batch_perms": 4,   # 4 shuffled support permutations per step
    "ttt_lr": 4e-5,
    "beam_size": 6,
    "n_tta": 4,
    "val_unseen_machines": 400,  # 2,000 queries for fast, low-variance TTT CV proof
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

def build_ttt_episode(support_pairs, rng):
    """Build a Leave-One-Out TTT episode from a machine's support sentences."""
    pairs = list(support_pairs)
    rng.shuffle(pairs)
    q_in, q_out = pairs[-1]
    ctx = pairs[:-1]
    toks = [BOS_ID]
    wgts = []
    for s_i, (sin, sout) in enumerate(ctx):
        in_t, out_t = encode_str(sin), encode_str(sout)
        toks.extend(in_t); wgts.extend([0.0] * len(in_t))
        toks.append(IO_ID); wgts.append(0.0)
        toks.extend(out_t); wgts.extend([0.0 if s_i == 0 else 1.0] * len(out_t))
        toks.append(SEP_ID); wgts.append(0.0 if s_i == 0 else 1.0)
    toks.append(Q_ID); wgts.append(0.0)
    qi_t, qo_t = encode_str(q_in), encode_str(q_out)
    toks.extend(qi_t); wgts.extend([0.0] * len(qi_t))
    toks.append(IO_ID); wgts.append(0.0)
    toks.extend(qo_t); wgts.extend([2.0] * len(qo_t))
    toks.append(EOS_ID); wgts.append(2.0)
    return toks[:2048], wgts[:2047]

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
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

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
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=(attn_mask is None))
        x = x + self.wo(out.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x, (k, v)

class CausalMetaTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1024, n_layers=10, max_len=2304):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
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
            logits, past_kvs = model.prefill_and_step(cur_tok, pos_offset=max_p + step - 1, past_kvs=past_kvs, attn_mask=step_mask)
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
        cand = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = cand.view(B, -1).topk(beam_size, dim=-1)
        beam_idx, tok_idx = top_idx // VOCAB_SIZE, top_idx % VOCAB_SIZE
        flat_b = (batch_offsets + beam_idx).view(-1)
        past_kvs = [(k.index_select(0, flat_b), v.index_select(0, flat_b)) for (k, v) in past_kvs]
        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        sp_cnt = torch.gather(sp_cnt, 1, beam_idx) + (tok_idx == SPACE_ID).long()
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)
        cur_tok = tok_idx.view(B * beam_size, 1)
        prev_tok = tok_idx
        scores = top_scores
    seqs_cpu, full_cpu = seqs.cpu().tolist(), scores.cpu().tolist()
    out = []
    for b in range(B):
        beams_b = []
        for k in range(beam_size):
            sent = decode_ids(seqs_cpu[b][k])
            parts = sent.split(" ")
            if parts and parts[-1].strip():
                beams_b.append((parts[-1].strip(), float(full_cpu[b][k]), len(parts) == req_spaces_list[b] + 1))
        out.append(beams_b)
    return out

def ttt_solve_machines_worker(base_state_cpu, machine_list, device="cuda:0"):
    """Runs per-machine TTT + 4x TTA constrained beam search on assigned machines."""
    model = CausalMetaTransformer(vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1024, n_layers=10, max_len=2304).to(device)
    base_state_gpu = {k: v.to(device) for k, v in base_state_cpu.items()}
    scaler = torch.amp.GradScaler("cuda")
    results = {}

    for m_idx, (tid, sup_pairs, queries) in enumerate(machine_list):
        # Reset weights to base checkpoint
        model.load_state_dict(base_state_gpu)
        rng = random.Random(SEED * 10000 + hash(tid) % 100000)

        # TTT Adaptation on this machine's support sentences
        if TTT_CFG["ttt_steps"] > 0 and len(sup_pairs) >= 2:
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=TTT_CFG["ttt_lr"], weight_decay=0.0, betas=(0.9, 0.95))
            for _ in range(TTT_CFG["ttt_steps"]):
                eps = [build_ttt_episode(sup_pairs, rng) for _ in range(TTT_CFG["ttt_batch_perms"])]
                max_l = max(len(t) for t, _ in eps)
                ids = torch.full((len(eps), max_l), PAD_ID, dtype=torch.long, device=device)
                wgt = torch.zeros((len(eps), max_l - 1), dtype=torch.float32, device=device)
                for i, (t, w) in enumerate(eps):
                    ids[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
                    wgt[i, :len(w)] = torch.tensor(w, dtype=torch.float32, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(ids[:, :-1])
                    per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1), ignore_index=PAD_ID, reduction="none").view_as(wgt)
                    loss = (per_tok * wgt).sum() / wgt.sum().clamp_min(1.0)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

        # Predict all queries for this machine with M=4 TTA
        model.eval()
        prompts, req_sps, q_meta = [], [], []
        for q_i, (rid, q_in, tgt) in enumerate(queries):
            req_sp = len(q_in.split(" ")) - 1
            for p_i in range(TTT_CFG["n_tta"]):
                sc = list(sup_pairs)
                rng_p = random.Random(SEED * 100 + q_i * 17 + p_i)
                rng_p.shuffle(sc)
                prompts.append(build_causal_prompt(sc, q_in))
                req_sps.append(req_sp)
                q_meta.append((rid, tgt, p_i))

        max_gen = min(124, max(22, (max(req_sps) + 1) * 16 + 10))
        all_beams = constrained_beam_search_batch(model, prompts, req_sps, beam_size=TTT_CFG["beam_size"], max_len=max_gen, device=device)

        per_rid = defaultdict(list)
        for (rid, tgt, _), bl in zip(q_meta, all_beams):
            per_rid[rid].append(bl)

        for rid, q_in, tgt in queries:
            prob_sum = defaultdict(float)
            for bl in per_rid[rid]:
                if not bl: continue
                exact = [x for x in bl if x[2]]
                use_b = exact if exact else bl
                w_lps = defaultdict(list)
                for w, lp, _ in use_b:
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
            elif len(ranked) == 1:
                alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
                ranked.append((alt if alt else "a", 1e-6))
            cands = [[w, round(math.log(max(p, 1e-9)), 4)] for w, p in ranked[:8]]
            results[rid] = {"row_id": rid, "pred_1": ranked[0][0], "pred_2": ranked[1][0], "cands": json.dumps(cands), "tgt": tgt}
    return results

def run_parallel_ttt(base_state_cpu, machine_list, n_gpus):
    if n_gpus < 2 or len(machine_list) < 2:
        return ttt_solve_machines_worker(base_state_cpu, machine_list, "cuda:0")
    mid = len(machine_list) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(ttt_solve_machines_worker, base_state_cpu, machine_list[:mid], "cuda:0")
        f1 = ex.submit(ttt_solve_machines_worker, base_state_cpu, machine_list[mid:], "cuda:1")
        r0, r1 = f0.result(), f1.result()
    r0.update(r1)
    return r0

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    ckpt_path = find_file("exp04v2_best.pt") or find_file("exp04_best.pt")
    n_gpus = torch.cuda.device_count()
    print(f"EXP-05-TTT | ckpt={ckpt_path} | n_gpus={n_gpus} | cfg={TTT_CFG}", flush=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)
    folds = build_folds(train_df, test_df, seed=SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    base_state_cpu = torch.load(ckpt_path, map_location="cpu")

    # Build Val Unseen T machines (first 400 machines = 2,000 queries) + Val Seen TR (300 machines = 900 queries)
    vu_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged.row_role == "val_support", "task_id"], merged.loc[merged.row_role == "val_support", "input"], merged.loc[merged.row_role == "val_support", "output"]):
        vu_sup[tid].append((inp, out))
    vu_q = defaultdict(list)
    for _, r in merged[merged.row_role == "val_query"].iterrows():
        vu_q[r["task_id"]].append((r["row_id"], r["input"], r["output"].split(" ")[-1]))
    vu_machines = [(tid, vu_sup[tid], vu_q[tid]) for tid in sorted(vu_q.keys())[:TTT_CFG["val_unseen_machines"]]]

    vs_sup = defaultdict(list)
    for tid, inp, out in zip(merged.loc[merged.row_role == "train_and_val_seen_support", "task_id"], merged.loc[merged.row_role == "train_and_val_seen_support", "input"], merged.loc[merged.row_role == "train_and_val_seen_support", "output"]):
        vs_sup[tid].append((inp, out))
    vs_q = defaultdict(list)
    for _, r in merged[merged.row_role == "val_seen_query"].iterrows():
        vs_q[r["task_id"]].append((r["row_id"], r["input"], r["output"].split(" ")[-1]))
    vs_machines = [(tid, vs_sup[tid], vs_q[tid]) for tid in sorted(vs_q.keys())]

    print(f"Running TTT validation on {len(vu_machines)} Unseen T machines + {len(vs_machines)} Seen TR machines...", flush=True)
    res_u = run_parallel_ttt(base_state_cpu, vu_machines, n_gpus)
    res_s = run_parallel_ttt(base_state_cpu, vs_machines, n_gpus)

    u1 = np.mean([r["pred_1"] == r["tgt"] for r in res_u.values()])
    u2 = np.mean([(r["pred_1"] == r["tgt"]) or (r["pred_2"] == r["tgt"]) for r in res_u.values()])
    s1 = np.mean([r["pred_1"] == r["tgt"] for r in res_s.values()])
    s2 = np.mean([(r["pred_1"] == r["tgt"]) or (r["pred_2"] == r["tgt"]) for r in res_s.values()])
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    print(f"=== EXP-05-TTT VAL (2,000 Unseen T + 900 Seen TR) ===", flush=True)
    print(f"TW-CV Acc@2={tw2:.5f} | UnseenT={u2:.5f} (Acc@1={u1:.5f}) | SeenTR={s2:.5f} (Acc@1={s1:.5f})", flush=True)

    oof_rows = [{k: v for k, v in r.items() if k != "tgt"} for r in list(res_u.values()) + list(res_s.values())]
    pd.DataFrame(oof_rows).to_csv("exp05_ttt_val_oof.csv", index=False)

    # Full Test (1,000 machines = 4,700 queries)
    test_sup = defaultdict(list)
    for _, r in test_df[test_df.role == "support"].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    tr_ids = set(test_df.loc[test_df.task_id.str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df.task_id.isin(tr_ids)].iterrows():
        test_sup[r["task_id"]].append((r["input"], r["output"]))
    test_q = defaultdict(list)
    for _, r in test_df[test_df.role == "query"].iterrows():
        test_q[r["task_id"]].append((r["row_id"], r["input"], ""))
    test_machines = [(tid, test_sup[tid], test_q[tid]) for tid in sorted(test_q.keys())]

    print(f"Running TTT on ALL {len(test_machines)} test machines...", flush=True)
    res_t = run_parallel_ttt(base_state_cpu, test_machines, n_gpus)
    test_rows = [{k: v for k, v in res_t[rid].items() if k != "tgt"} for rid in sub_sample["row_id"]]
    t_df = pd.DataFrame(test_rows)
    t_df.to_csv("exp05_ttt_test_beams.csv", index=False)
    sub = t_df[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp05_ttt_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp05_ttt_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp05_ttt_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
