#!/usr/bin/env python3
"""
EXP-01: Clean Baseline — Branch A (Character-Level Encoder-Decoder Transformer)
Direct Last-Word Decoding + Mixed-Shot (6..12) + Beam Search Top-6 -> (pred_1, pred_2)
Datavidia 11.0 Task 3 (100% trained from scratch, SEED=42, non-LLM).
"""

import os
import sys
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

# =============================================================================
# 1. REPRODUCIBILITY & CONFIG
# =============================================================================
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
    "num_enc_layers": 6,
    "num_dec_layers": 4,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 6e-4,
    "min_lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 2,
    "max_epochs": 35,
    "max_train_minutes": 72.0,
    "max_dec_len": 24,
    "beam_size": 6,
    "eval_every": 3,
    "num_workers": 2,
}

W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0

# Vocab: 0=PAD, 1=BOS, 2=EOS, 3=SEP, 4=IO, 5=Q, 6=' ', 7..32='a'..'z', 33=UNK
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
    candidates = [
        "/kaggle/input/task-3-datavidia-11-0",
        "/kaggle/input/competitions/task-3-datavidia-11-0",
        "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    # Fallback search under /kaggle/input
    for root, dirs, files in os.walk("/kaggle/input"):
        if "train.csv" in files and "test.csv" in files:
            return root
    raise FileNotFoundError("Could not locate train.csv and test.csv!")

# =============================================================================
# 2. DETERMINISTIC FOLDS (IDENTICAL TO local build_folds.py, SEED=42)
# =============================================================================
def build_folds(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = SEED):
    rng = np.random.RandomState(seed)
    test_tr_tasks = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    all_train_tasks = sorted(train_df["task_id"].unique())
    non_tr_tasks = np.array([t for t in all_train_tasks if t not in test_tr_tasks])
    rng.shuffle(non_tr_tasks)

    val_unseen_tasks = set(non_tr_tasks[:2000])
    val_seen_tasks = set(non_tr_tasks[2000:2300])

    val_support_indices = {}
    for tid in sorted(val_unseen_tasks):
        val_support_indices[tid] = set(rng.choice(8, size=6, replace=False).tolist())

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
        "task_id": task_ids,
        "row_id": train_df["row_id"].values,
        "row_idx": row_idx,
        "split_group": split_group,
        "row_role": row_role,
    })

# =============================================================================
# 3. EPISODE SERIALIZATION & DATASETS
# =============================================================================
def build_encoder_tokens(query_in: str, support_pairs):
    # Query FIRST so it is never truncated even on 13-shot TR
    toks = [Q_ID] + encode_str(query_in)
    for sin, sout in support_pairs:
        toks.append(SEP_ID)
        toks.extend(encode_str(sin))
        toks.append(IO_ID)
        toks.extend(encode_str(sout))
    toks.append(EOS_ID)
    return toks

class TrainEpisodeDataset(Dataset):
    """Dynamic meta-learning episodes: 28,600 tasks x 2 queries/epoch = 57,200 episodes/epoch."""
    def __init__(self, task_data: dict, tasks_per_epoch_mult: int = 1):
        self.task_ids = sorted(task_data.keys()) * tasks_per_epoch_mult
        self.task_data = task_data  # tid -> list of (row_idx, inp, out)

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows == 13:
            # 80% query from _08.._12 (exact test mirror), 20% prefix-truncated from _00.._07
            if random.random() < 0.80:
                q_item = rows[random.randint(8, 12)]
                q_in = q_item[1]
                q_target = q_item[2].split(" ")[-1]
                # 85% 6-shot from _00.._07 (mirror T), 15% 8..12-shot (mirror TR)
                if random.random() < 0.85:
                    sup_pool = rows[:8]
                    sup_chosen = random.sample(sup_pool, 6)
                else:
                    sup_pool = [r for r in rows if r[0] != q_item[0]]
                    k = random.choice([8, 10, 12])
                    sup_chosen = random.sample(sup_pool, k)
            else:
                q_idx = random.randint(0, 7)
                q_item = rows[q_idx]
                wi = q_item[1].split(" ")
                wo = q_item[2].split(" ")
                cut = random.randint(1, len(wi))
                q_in = " ".join(wi[:cut])
                q_target = wo[cut - 1]
                sup_pool = [r for r in rows[:8] if r[0] != q_item[0]]
                sup_chosen = random.sample(sup_pool, 6)
        else:
            # val_seen_TR tasks have 10 rows (_00.._09) in train
            q_idx = random.randint(0, n_rows - 1)
            q_item = rows[q_idx]
            wi = q_item[1].split(" ")
            wo = q_item[2].split(" ")
            if random.random() < 0.5:
                cut = random.randint(1, len(wi))
                q_in = " ".join(wi[:cut])
                q_target = wo[cut - 1]
            else:
                q_in = q_item[1]
                q_target = wo[-1]
            sup_pool = [r for r in rows if r[0] != q_item[0]]
            k = 6 if random.random() < 0.7 else min(9, len(sup_pool))
            sup_chosen = random.sample(sup_pool, k)

        random.shuffle(sup_chosen)
        enc_ids = build_encoder_tokens(q_in, [(r[1], r[2]) for r in sup_chosen])
        dec_ids = [BOS_ID] + encode_str(q_target)[:CFG["max_dec_len"] - 2] + [EOS_ID]
        return enc_ids, dec_ids

class EvalEpisodeDataset(Dataset):
    def __init__(self, items):
        # items: list of (row_id, query_in, support_pairs, target_last_word_or_empty)
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        row_id, q_in, sup_pairs, target = self.items[idx]
        enc_ids = build_encoder_tokens(q_in, sup_pairs)
        return row_id, enc_ids, target

def collate_train(batch):
    enc_list, dec_list = zip(*batch)
    max_e = max(len(x) for x in enc_list)
    max_d = max(len(x) for x in dec_list)
    enc = torch.full((len(batch), max_e), PAD_ID, dtype=torch.long)
    dec = torch.full((len(batch), max_d), PAD_ID, dtype=torch.long)
    for i, (e, d) in enumerate(zip(enc_list, dec_list)):
        enc[i, :len(e)] = torch.tensor(e, dtype=torch.long)
        dec[i, :len(d)] = torch.tensor(d, dtype=torch.long)
    return enc, dec

def collate_eval(batch):
    row_ids, enc_list, targets = zip(*batch)
    max_e = max(len(x) for x in enc_list)
    enc = torch.full((len(batch), max_e), PAD_ID, dtype=torch.long)
    for i, e in enumerate(enc_list):
        enc[i, :len(e)] = torch.tensor(e, dtype=torch.long)
    return list(row_ids), enc, list(targets)

# =============================================================================
# 4. MODEL: CHARACTER-LEVEL ENCODER-DECODER TRANSFORMER (FROM SCRATCH)
# =============================================================================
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

class CharEncDecTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1536,
                 num_enc_layers=6, num_dec_layers=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pe = SinusoidalPE(d_model, max_len=2560)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, norm=nn.LayerNorm(d_model))

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.zeros_(self.embed.weight[PAD_ID])

    def encode(self, src):
        src_pad = (src == PAD_ID)
        x = self.drop(self.pe(self.embed(src) * math.sqrt(self.d_model)))
        mem = self.encoder(x, src_key_padding_mask=src_pad)
        return mem, src_pad

    def decode(self, tgt_in, mem, src_pad):
        T = tgt_in.size(1)
        tgt_pad = (tgt_in == PAD_ID)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_in.device, dtype=torch.bool)
        y = self.drop(self.pe(self.embed(tgt_in) * math.sqrt(self.d_model)))
        out = self.decoder(
            y, mem,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.lm_head(out)

    def forward(self, src, tgt_in):
        mem, src_pad = self.encode(src)
        return self.decode(tgt_in, mem, src_pad)

# =============================================================================
# 5. BATCHED BEAM SEARCH (TOP-K DISTINCT CANDIDATES FOR ACCURACY@2)
# =============================================================================
@torch.no_grad()
def batched_beam_search(model, src, beam_size=6, max_len=22, amp_dtype=torch.float16):
    """Returns list of lists of (word_str, log_prob) sorted descending."""
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()
    B = src.size(0)
    device = src.device

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        mem, src_pad = raw_model.encode(src)

    # Expand memory for beams: (B * beam_size, S, D)
    mem_exp = mem.unsqueeze(1).expand(B, beam_size, mem.size(1), mem.size(2)).reshape(B * beam_size, mem.size(1), mem.size(2))
    src_pad_exp = src_pad.unsqueeze(1).expand(B, beam_size, src_pad.size(1)).reshape(B * beam_size, src_pad.size(1))

    seqs = torch.full((B, beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((B, beam_size), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)

    for step in range(max_len):
        inp = seqs.reshape(B * beam_size, -1)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = raw_model.decode(inp, mem_exp, src_pad_exp)[:, -1, :]  # (B*K, V)
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)

        # Prevent PAD/BOS/SEP/IO/Q/UNK generation
        log_probs[:, :, PAD_ID] = -1e9
        log_probs[:, :, BOS_ID] = -1e9
        log_probs[:, :, SEP_ID] = -1e9
        log_probs[:, :, IO_ID] = -1e9
        log_probs[:, :, Q_ID] = -1e9
        log_probs[:, :, SPACE_ID] = -1e9  # target is single last word!
        log_probs[:, :, UNK_ID] = -1e9

        # For already finished beams, only allow EOS with 0 cost
        if finished.any():
            fin_mask = finished.unsqueeze(-1)
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(fin_mask, fin_lp, log_probs)

        cand_scores = scores.unsqueeze(-1) + log_probs  # (B, K, V)
        if step == 0:
            cand_scores = cand_scores[:, 0, :]  # (B, V)
            top_scores, top_idx = cand_scores.topk(beam_size, dim=-1)
            beam_idx = torch.zeros_like(top_idx)
            tok_idx = top_idx
        else:
            flat = cand_scores.view(B, -1)
            top_scores, top_idx = flat.topk(beam_size, dim=-1)
            beam_idx = top_idx // VOCAB_SIZE
            tok_idx = top_idx % VOCAB_SIZE

        # Gather sequences
        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.gather(seqs, 1, gather_idx)
        seqs = torch.cat([seqs, tok_idx.unsqueeze(-1)], dim=-1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)
        if finished.all():
            break

    results = []
    seqs_cpu = seqs.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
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
    ds = EvalEpisodeDataset(items)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_eval, num_workers=2)
    rows = []
    hit1_sum, hit2_sum, total = 0, 0, 0
    for row_ids, enc, targets in dl:
        enc = enc.cuda(non_blocking=True)
        beams = batched_beam_search(model, enc, beam_size=beam_size, max_len=CFG["max_dec_len"] - 2, amp_dtype=amp_dtype)
        for rid, b_list, tgt in zip(row_ids, beams, targets):
            p1 = b_list[0][0]
            p2 = b_list[1][0]
            if tgt:
                total += 1
                if p1 == tgt:
                    hit1_sum += 1
                if p1 == tgt or p2 == tgt:
                    hit2_sum += 1
            rows.append({
                "row_id": rid,
                "pred_1": p1,
                "pred_2": p2,
                "cands": json.dumps([[w, round(s, 4)] for w, s in b_list[:beam_size]]),
            })
    acc1 = hit1_sum / max(1, total)
    acc2 = hit2_sum / max(1, total)
    return pd.DataFrame(rows), acc1, acc2

# =============================================================================
# 6. MAIN TRAINING & INFERENCE LOOP
# =============================================================================
def main():
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"Data dir: {data_dir}")
    print(f"CUDA available: {torch.cuda.is_available()}, count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"GPU 0: {torch.cuda.get_device_name(0)}")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    print(f"Using AMP dtype={amp_dtype}, scaler={use_scaler}")

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = build_folds(train_df, test_df, seed=SEED)
    merged = train_df.merge(folds[["row_id", "row_idx", "split_group", "row_role"]], on="row_id")

    # Build train task dictionary
    train_rows = merged[merged["row_role"].isin(["train", "train_and_val_seen_support"])]
    train_task_data = defaultdict(list)
    for tid, ridx, inp, out in zip(train_rows["task_id"], train_rows["row_idx"], train_rows["input"], train_rows["output"]):
        train_task_data[tid].append((int(ridx), inp, out))
    for tid in train_task_data:
        train_task_data[tid].sort(key=lambda x: x[0])
    print(f"Train tasks: {len(train_task_data)} (total rows: {len(train_rows)})")

    # Build Val Unseen T (10,000 queries) and Val Seen TR (900 queries)
    vu_sup_map = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "val_support", "task_id"],
        merged.loc[merged["row_role"] == "val_support", "input"],
        merged.loc[merged["row_role"] == "val_support", "output"],
    ):
        vu_sup_map[tid].append((inp, out))

    val_unseen_items = []
    for _, r in merged[merged["row_role"] == "val_query"].iterrows():
        val_unseen_items.append((r["row_id"], r["input"], vu_sup_map[r["task_id"]], r["output"].split(" ")[-1]))

    vs_sup_map = defaultdict(list)
    for tid, inp, out in zip(
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "task_id"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "input"],
        merged.loc[merged["row_role"] == "train_and_val_seen_support", "output"],
    ):
        vs_sup_map[tid].append((inp, out))

    val_seen_items = []
    for _, r in merged[merged["row_role"] == "val_seen_query"].iterrows():
        val_seen_items.append((r["row_id"], r["input"], vs_sup_map[r["task_id"]], r["output"].split(" ")[-1]))

    # Fast 1,000-query subset for periodic epoch validation
    val_unseen_fast = val_unseen_items[:1000]
    print(f"Val unseen T: {len(val_unseen_items)}, Val seen TR: {len(val_seen_items)}")

    # Build Test items (4,700 queries)
    test_sup_map = defaultdict(list)
    for _, r in test_df[test_df["role"] == "support"].iterrows():
        test_sup_map[r["task_id"]].append((r["input"], r["output"]))
    tr_test_ids = set(test_df.loc[test_df["task_id"].str.startswith("TR"), "task_id"].unique())
    for _, r in train_df[train_df["task_id"].isin(tr_test_ids)].iterrows():
        test_sup_map[r["task_id"]].append((r["input"], r["output"]))

    test_q_map = {}
    for _, r in test_df[test_df["role"] == "query"].iterrows():
        test_q_map[r["row_id"]] = (r["row_id"], r["input"], test_sup_map[r["task_id"]], "")
    test_items = [test_q_map[rid] for rid in sub_sample["row_id"]]
    print(f"Test queries: {len(test_items)} (aligned with sample_submission.csv)")

    # Dataset & Loader
    train_ds = TrainEpisodeDataset(train_task_data, tasks_per_epoch_mult=2)  # 57,200 episodes/epoch
    train_dl = DataLoader(
        train_ds, batch_size=CFG["batch_size"], shuffle=True,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True
    )

    model = CharEncDecTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=CFG["d_model"],
        n_heads=CFG["n_heads"],
        d_ff=CFG["d_ff"],
        num_enc_layers=CFG["num_enc_layers"],
        num_dec_layers=CFG["num_dec_layers"],
        dropout=CFG["dropout"],
    ).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M")

    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"], betas=(0.9, 0.98))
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
    global_step = 0
    best_ckpt_path = "exp01_best.pt"

    for epoch in range(1, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_steps = 0

        for src, dec in train_dl:
            src = src.cuda(non_blocking=True)
            dec = dec.cuda(non_blocking=True)
            tgt_in = dec[:, :-1]
            tgt_out = dec[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(src, tgt_in)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1), ignore_index=PAD_ID)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item()
            n_steps += 1
            global_step += 1

        ep_loss = loss_sum / max(1, n_steps)
        elapsed_min = (time.time() - t0) / 60.0
        cur_lr = scheduler.get_last_lr()[0]
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] loss={ep_loss:.4f} | lr={cur_lr:.2e} | "
              f"ep_time={time.time()-ep_t0:.1f}s | total={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            _, u_acc1, u_acc2 = evaluate_items(model, val_unseen_fast, batch_size=64, beam_size=4, amp_dtype=amp_dtype)
            _, s_acc1, s_acc2 = evaluate_items(model, val_seen_items[:300], batch_size=64, beam_size=4, amp_dtype=amp_dtype)
            tw_fast = W_UNSEEN_T * u_acc2 + W_SEEN_TR * s_acc2
            print(f"  >> FastVal: TW-Acc@2={tw_fast:.5f} | UnseenT(1k) Acc@2={u_acc2:.5f} (Acc@1={u_acc1:.5f}) "
                  f"| SeenTR(300) Acc@2={s_acc2:.5f}", flush=True)
            if tw_fast > best_score:
                best_score = tw_fast
                raw = model.module if hasattr(model, "module") else model
                torch.save(raw.state_dict(), best_ckpt_path)
                print(f"  >> Saved new best checkpoint ({best_score:.5f})", flush=True)

        if elapsed_min >= CFG["max_train_minutes"]:
            print(f"Reached time budget ({elapsed_min:.1f}m >= {CFG['max_train_minutes']}m). Stopping training.", flush=True)
            break

    # Load best checkpoint for full OOF + Test Beam Search (beam_size=6)
    raw = model.module if hasattr(model, "module") else model
    if os.path.exists(best_ckpt_path):
        raw.load_state_dict(torch.load(best_ckpt_path, map_location="cuda"))
        print(f"Loaded best checkpoint for final evaluation (fast_val={best_score:.5f})", flush=True)

    print("Running FULL OOF evaluation (10,000 Unseen T + 900 Seen TR, beam=6)...", flush=True)
    oof_u, u_acc1, u_acc2 = evaluate_items(model, val_unseen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    oof_s, s_acc1, s_acc2 = evaluate_items(model, val_seen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    tw_acc2 = W_UNSEEN_T * u_acc2 + W_SEEN_TR * s_acc2
    tw_acc1 = W_UNSEEN_T * u_acc1 + W_SEEN_TR * s_acc1

    oof_all = pd.concat([oof_u, oof_s], ignore_index=True)
    oof_all.to_csv("exp01_val_oof.csv", index=False)

    print(f"\n=== FINAL EXP-01 FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw_acc2:.5f} (Acc@1: {tw_acc1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u_acc2:.5f} (Acc@1: {u_acc1:.5f})", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s_acc2:.5f} (Acc@1: {s_acc1:.5f})", flush=True)

    print("Running FULL Test inference (4,700 queries, beam=6)...", flush=True)
    test_beams, _, _ = evaluate_items(model, test_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    test_beams.to_csv("exp01_test_beams.csv", index=False)

    sub = test_beams[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp01_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp01_test_sub.csv", "rb").read()).hexdigest()
    distinct_rate = (sub["pred_1"] != sub["pred_2"]).mean()
    print(f"Saved exp01_test_sub.csv | rows={len(sub)} | distinct={100*distinct_rate:.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f} minutes", flush=True)


if __name__ == "__main__":
    main()
