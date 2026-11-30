#!/usr/bin/env python3
"""
EXP-06: Branch C (Orthogonal Inductive Bias) — Hybrid Support-Encoder + Recurrent GRU State-Tracker
1. Transformer Support Encoder (4 layers, d_model=384) encodes the 6..12 support (in->out) pairs.
2. Unidirectional Multi-Layer GRU Query State-Tracker (2 layers, d=512) reads query_in strictly
   left-to-right character-by-character with cross-attention to support memory -> explicit state tracking.
3. Recurrent GRU Decoder (2 layers, d=512) with dual cross-attention over query states & support memory
   decodes the target last word with Beam Search (beam_size=6).
Datavidia 11.0 Task 3 (100% trained from scratch, SEED=42, non-LLM).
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
    "d_ff": 1536,
    "num_sup_layers": 5,
    "gru_hidden": 512,
    "gru_layers": 2,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 8e-4,
    "min_lr": 3e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 2,
    "max_epochs": 35,
    "max_train_minutes": 60.0,
    "max_dec_len": 24,
    "beam_size": 4,
    "eval_every": 3,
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

def build_sup_tokens(support_pairs):
    toks = [BOS_ID]
    for sin, sout in support_pairs:
        toks.extend(encode_str(sin))
        toks.append(IO_ID)
        toks.extend(encode_str(sout))
        toks.append(SEP_ID)
    toks.append(EOS_ID)
    return toks

class TrainHybridDataset(Dataset):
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
            if random.random() < 0.80:
                q_item = rows[random.randint(8, 12)]
                q_in = q_item[1]
                q_target = q_item[2].split(" ")[-1]
                if random.random() < 0.82:
                    sup_chosen = random.sample(rows[:8], 6)
                else:
                    sup_pool = [r for r in rows if r[0] != q_item[0]]
                    sup_chosen = random.sample(sup_pool, random.choice([8, 10, 12]))
            else:
                q_item = rows[random.randint(0, 7)]
                wi, wo = q_item[1].split(" "), q_item[2].split(" ")
                cut = random.randint(1, len(wi))
                q_in, q_target = " ".join(wi[:cut]), wo[cut - 1]
                sup_pool = [r for r in rows[:8] if r[0] != q_item[0]]
                sup_chosen = random.sample(sup_pool, 6)
        else:
            q_item = rows[random.randint(0, n_rows - 1)]
            wi, wo = q_item[1].split(" "), q_item[2].split(" ")
            cut = random.randint(1, len(wi)) if random.random() < 0.5 else len(wi)
            q_in, q_target = " ".join(wi[:cut]), wo[cut - 1]
            sup_pool = [r for r in rows if r[0] != q_item[0]]
            sup_chosen = random.sample(sup_pool, 6 if random.random() < 0.7 else min(9, len(sup_pool)))

        random.shuffle(sup_chosen)
        sup_ids = build_sup_tokens([(r[1], r[2]) for r in sup_chosen])
        q_ids = [Q_ID] + encode_str(q_in) + [EOS_ID]
        dec_ids = [BOS_ID] + encode_str(q_target)[:CFG["max_dec_len"] - 2] + [EOS_ID]
        return sup_ids, q_ids, dec_ids

class EvalHybridDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rid, q_in, sup_pairs, tgt = self.items[idx]
        return rid, build_sup_tokens(sup_pairs), [Q_ID] + encode_str(q_in) + [EOS_ID], tgt

def collate_train(batch):
    s_l, q_l, d_l = zip(*batch)
    ms, mq, md = max(len(x) for x in s_l), max(len(x) for x in q_l), max(len(x) for x in d_l)
    sup = torch.full((len(batch), ms), PAD_ID, dtype=torch.long)
    qry = torch.full((len(batch), mq), PAD_ID, dtype=torch.long)
    dec = torch.full((len(batch), md), PAD_ID, dtype=torch.long)
    q_lens = torch.tensor([len(x) for x in q_l], dtype=torch.long)
    for i, (s, q, d) in enumerate(zip(s_l, q_l, d_l)):
        sup[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        qry[i, :len(q)] = torch.tensor(q, dtype=torch.long)
        dec[i, :len(d)] = torch.tensor(d, dtype=torch.long)
    return sup, qry, q_lens, dec

def collate_eval(batch):
    rids, s_l, q_l, tgts = zip(*batch)
    ms, mq = max(len(x) for x in s_l), max(len(x) for x in q_l)
    sup = torch.full((len(batch), ms), PAD_ID, dtype=torch.long)
    qry = torch.full((len(batch), mq), PAD_ID, dtype=torch.long)
    q_lens = torch.tensor([len(x) for x in q_l], dtype=torch.long)
    for i, (s, q) in enumerate(zip(s_l, q_l)):
        sup[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        qry[i, :len(q)] = torch.tensor(q, dtype=torch.long)
    return list(rids), sup, qry, q_lens, list(tgts)

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2560):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class HybridGRUTransducer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1536,
                 num_sup_layers=5, gru_hidden=512, gru_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pe = SinusoidalPE(d_model, max_len=2560)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.sup_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_sup_layers, norm=nn.LayerNorm(d_model))

        # Query cross-attention into support rule memory BEFORE recurrent state-tracking GRU
        self.q_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_gru = nn.GRU(
            input_size=d_model * 2, hidden_size=gru_hidden, num_layers=gru_layers,
            batch_first=True, dropout=dropout if gru_layers > 1 else 0.0, bidirectional=False
        )

        # Recurrent Decoder GRU with multi-head attention over BOTH support memory and query GRU states
        self.q_to_d = nn.Linear(gru_hidden, d_model)
        self.dec_gru = nn.GRU(
            input_size=d_model + d_model, hidden_size=gru_hidden, num_layers=gru_layers,
            batch_first=True, dropout=dropout if gru_layers > 1 else 0.0
        )
        self.dec_attn_sup = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dec_attn_qry = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dec_proj_h = nn.Linear(gru_hidden, d_model)
        self.dec_out_norm = nn.LayerNorm(d_model * 3)
        self.dec_out_proj = nn.Linear(d_model * 3, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def encode_context(self, sup, qry, q_lens):
        sup_pad = (sup == PAD_ID)
        s_x = self.drop(self.pe(self.embed(sup) * math.sqrt(self.d_model)))
        sup_mem = self.sup_encoder(s_x, src_key_padding_mask=sup_pad)  # (B, S, D)

        q_pad = (qry == PAD_ID)
        q_emb = self.drop(self.pe(self.embed(qry) * math.sqrt(self.d_model)))  # (B, Q, D)
        q_ctx, _ = self.q_cross_attn(q_emb, sup_mem, sup_mem, key_padding_mask=sup_pad, need_weights=False)
        q_in_gru = torch.cat([q_emb, self.q_norm(q_ctx)], dim=-1)  # (B, Q, 2D)

        # Strict left-to-right recurrent state tracking!
        q_out, _ = self.q_gru(q_in_gru)  # (B, Q, H)
        # Extract final valid state per batch item as decoder initial hidden state
        idx = (q_lens - 1).clamp_min(0).view(-1, 1, 1).expand(-1, 1, self.gru_hidden)
        last_state = q_out.gather(1, idx).squeeze(1)  # (B, H)
        h0 = last_state.unsqueeze(0).repeat(self.gru_layers, 1, 1).contiguous()
        q_mem = self.q_to_d(q_out)  # (B, Q, D)
        return sup_mem, sup_pad, q_mem, q_pad, h0

    def decode_step(self, tok_ids, h_prev, sup_mem, sup_pad, q_mem, q_pad):
        # tok_ids: (B, T)
        y_emb = self.drop(self.embed(tok_ids) * math.sqrt(self.d_model))
        # Context from previous hidden state (top layer)
        h_top = self.dec_proj_h(h_prev[-1]).unsqueeze(1).expand(-1, y_emb.size(1), -1)
        gru_in = torch.cat([y_emb, h_top], dim=-1)
        out, h_new = self.dec_gru(gru_in, h_prev)  # (B, T, H)
        q_vec = self.dec_proj_h(out)  # (B, T, D)
        c_sup, _ = self.dec_attn_sup(q_vec, sup_mem, sup_mem, key_padding_mask=sup_pad, need_weights=False)
        c_qry, _ = self.dec_attn_qry(q_vec, q_mem, q_mem, key_padding_mask=q_pad, need_weights=False)
        fused = self.dec_out_norm(torch.cat([q_vec, c_sup, c_qry], dim=-1))
        logits = self.lm_head(F.gelu(self.dec_out_proj(fused)))
        return logits, h_new

    def forward(self, sup, qry, q_lens, tgt_in):
        sup_mem, sup_pad, q_mem, q_pad, h0 = self.encode_context(sup, qry, q_lens)
        logits, _ = self.decode_step(tgt_in, h0, sup_mem, sup_pad, q_mem, q_pad)
        return logits

@torch.no_grad()
def gru_beam_search(model, sup, qry, q_lens, beam_size=6, max_len=22, amp_dtype=torch.float16):
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    B = sup.size(0)
    device = sup.device

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        sup_mem, sup_pad, q_mem, q_pad, h0 = raw.encode_context(sup, qry, q_lens)

    sup_mem = sup_mem.unsqueeze(1).expand(B, beam_size, -1, -1).reshape(B * beam_size, sup_mem.size(1), sup_mem.size(2))
    sup_pad = sup_pad.unsqueeze(1).expand(B, beam_size, -1).reshape(B * beam_size, sup_pad.size(1))
    q_mem = q_mem.unsqueeze(1).expand(B, beam_size, -1, -1).reshape(B * beam_size, q_mem.size(1), q_mem.size(2))
    q_pad = q_pad.unsqueeze(1).expand(B, beam_size, -1).reshape(B * beam_size, q_pad.size(1))
    h = h0.unsqueeze(2).expand(-1, B, beam_size, -1).reshape(h0.size(0), B * beam_size, h0.size(2)).contiguous()

    cur_tok = torch.full((B * beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    seqs = torch.full((B, beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((B, beam_size), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)

    for step in range(max_len):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits, h_new = raw.decode_step(cur_tok, h, sup_mem, sup_pad, q_mem, q_pad)
        log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, SPACE_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9

        if finished.any():
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), fin_lp, log_probs)

        cand = scores.unsqueeze(-1) + log_probs
        if step == 0:
            top_scores, top_idx = cand[:, 0, :].topk(beam_size, dim=-1)
            beam_idx = torch.zeros_like(top_idx)
            tok_idx = top_idx
        else:
            top_scores, top_idx = cand.view(B, -1).topk(beam_size, dim=-1)
            beam_idx = top_idx // VOCAB_SIZE
            tok_idx = top_idx % VOCAB_SIZE

        flat_b = (batch_offsets + beam_idx).view(-1)
        h = h_new.index_select(1, flat_b).contiguous()
        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        cur_tok = tok_idx.view(B * beam_size, 1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)
        if finished.all():
            break

    results = []
    seqs_cpu, scores_cpu = seqs.cpu().tolist(), scores.cpu().tolist()
    for b in range(B):
        seen = {}
        for k in range(beam_size):
            w = decode_ids(seqs_cpu[b][k][1:])
            if not w:
                continue
            sc = float(scores_cpu[b][k])
            if w not in seen or sc > seen[w]:
                seen[w] = sc
        ranked = sorted(seen.items(), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", -100.0), ("e", -101.0)]
        elif len(ranked) == 1:
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt else "a", ranked[0][1] - 10.0))
        results.append(ranked)
    return results

@torch.no_grad()
def evaluate_items(model, items, batch_size=64, beam_size=6, amp_dtype=torch.float16):
    ds = EvalHybridDataset(items)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_eval, num_workers=2)
    rows = []
    hit1_sum, hit2_sum, total = 0, 0, 0
    for rids, sup, qry, q_lens, tgts in dl:
        sup = sup.cuda(non_blocking=True)
        qry = qry.cuda(non_blocking=True)
        q_lens = q_lens.cuda(non_blocking=True)
        beams = gru_beam_search(model, sup, qry, q_lens, beam_size=beam_size, max_len=CFG["max_dec_len"] - 2, amp_dtype=amp_dtype)
        for rid, b_list, tgt in zip(rids, beams, tgts):
            p1, p2 = b_list[0][0], b_list[1][0]
            if tgt:
                total += 1
                if p1 == tgt:
                    hit1_sum += 1
                if p1 == tgt or p2 == tgt:
                    hit2_sum += 1
            rows.append({
                "row_id": rid, "pred_1": p1, "pred_2": p2,
                "cands": json.dumps([[w, round(s, 4)] for w, s in b_list[:beam_size]]),
            })
    return pd.DataFrame(rows), hit1_sum / max(1, total), hit2_sum / max(1, total)

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"EXP-06 Hybrid GRU State-Tracker (Branch C) | Data dir: {data_dir}")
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

    train_ds = TrainHybridDataset(train_task_data, tasks_per_epoch_mult=2)
    train_dl = DataLoader(
        train_ds, batch_size=CFG["batch_size"], shuffle=True,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True
    )

    model = HybridGRUTransducer(
        vocab_size=VOCAB_SIZE, d_model=CFG["d_model"], n_heads=CFG["n_heads"], d_ff=CFG["d_ff"],
        num_sup_layers=CFG["num_sup_layers"], gru_hidden=CFG["gru_hidden"], gru_layers=CFG["gru_layers"],
        dropout=CFG["dropout"]
    ).cuda()
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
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
    best_ckpt = "exp06_best.pt"
    val_unseen_fast = val_unseen_items[:1000]

    for epoch in range(1, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        for sup, qry, q_lens, dec in train_dl:
            sup, qry, q_lens, dec = sup.cuda(non_blocking=True), qry.cuda(non_blocking=True), q_lens.cuda(non_blocking=True), dec.cuda(non_blocking=True)
            tgt_in, tgt_out = dec[:, :-1], dec[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(sup, qry, q_lens, tgt_in)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1), ignore_index=PAD_ID)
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
            _, u1, u2 = evaluate_items(model, val_unseen_fast, batch_size=64, beam_size=4, amp_dtype=amp_dtype)
            _, s1, s2 = evaluate_items(model, val_seen_items[:300], batch_size=64, beam_size=4, amp_dtype=amp_dtype)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> FastVal: TW-Acc@2={tw:.5f} | UnseenT(1k) Acc@2={u2:.5f} (Acc@1={u1:.5f}) | SeenTR(300) Acc@2={s2:.5f}", flush=True)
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

    print("Running FULL OOF evaluation (beam=6)...", flush=True)
    oof_u, u1, u2 = evaluate_items(model, val_unseen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    oof_s, s1, s2 = evaluate_items(model, val_seen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([oof_u, oof_s], ignore_index=True).to_csv("exp06_val_oof.csv", index=False)

    print(f"\n=== FINAL EXP-06 FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f})", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f})", flush=True)

    print("Running FULL Test inference (beam=6)...", flush=True)
    test_beams, _, _ = evaluate_items(model, test_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    test_beams.to_csv("exp06_test_beams.csv", index=False)
    sub = test_beams[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp06_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp06_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp06_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
