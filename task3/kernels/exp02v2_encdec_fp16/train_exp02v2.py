#!/usr/bin/env python3
"""
EXP-02: Branch A — Full-Sentence Left-to-Right CoT Transduction (State-Tracking Scratchpad)
Character-Level Encoder-Decoder Transformer with KV-Cached Beam Search + 2x Last-Word Loss Weight
+ Mixed-Shot (6..12) + Prefix-Truncation Augmentation.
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
    "num_enc_layers": 6,
    "num_dec_layers": 6,
    "dropout": 0.0,
    "batch_size": 64,
    "lr": 1e-3,
    "min_lr": 3e-5,
    "weight_decay": 0.01,
    "warmup_epochs": 1,
    "max_epochs": 45,
    "max_train_minutes": 100.0,
    "max_dec_len": 132,
    "beam_size": 4,
    "eval_every": 3,
    "last_word_weight": 2.0,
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

def build_encoder_tokens(query_in: str, support_pairs):
    toks = [Q_ID] + encode_str(query_in)
    for sin, sout in support_pairs:
        toks.append(SEP_ID)
        toks.extend(encode_str(sin))
        toks.append(IO_ID)
        toks.extend(encode_str(sout))
    toks.append(EOS_ID)
    return toks

class TrainFullSentDataset(Dataset):
    """Full-Sentence CoT Transduction episodes with 2x weight on the final word."""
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
                wi = q_item[1].split(" ")
                wo = q_item[2].split(" ")
                cut = random.randint(1, len(wi))
                q_in = " ".join(wi[:cut])
                q_out = " ".join(wo[:cut])
                sup_pool = [r for r in rows[:8] if r[0] != q_item[0]]
                sup_chosen = random.sample(sup_pool, 6)
        else:
            q_item = rows[random.randint(0, n_rows - 1)]
            wi = q_item[1].split(" ")
            wo = q_item[2].split(" ")
            if random.random() < 0.5:
                cut = random.randint(1, len(wi))
                q_in = " ".join(wi[:cut])
                q_out = " ".join(wo[:cut])
            else:
                q_in, q_out = q_item[1], q_item[2]
            sup_pool = [r for r in rows if r[0] != q_item[0]]
            k = 6 if random.random() < 0.7 else min(9, len(sup_pool))
            sup_chosen = random.sample(sup_pool, k)

        random.shuffle(sup_chosen)
        enc_ids = build_encoder_tokens(q_in, [(r[1], r[2]) for r in sup_chosen])

        # Build full sentence target + per-token loss weight (2.0 on last word + EOS)
        out_toks = encode_str(q_out)[:CFG["max_dec_len"] - 2]
        dec_ids = [BOS_ID] + out_toks + [EOS_ID]
        # Find index of last space in out_toks (positions after it belong to target last word)
        last_sp = -1
        for i, t in enumerate(out_toks):
            if t == SPACE_ID:
                last_sp = i
        # weights aligned with dec_ids[1:] = out_toks + [EOS_ID]
        weights = [CFG["last_word_weight"] if i > last_sp else 1.0 for i in range(len(out_toks))] + [CFG["last_word_weight"]]
        return enc_ids, dec_ids, weights

class EvalEpisodeDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        row_id, q_in, sup_pairs, target = self.items[idx]
        enc_ids = build_encoder_tokens(q_in, sup_pairs)
        return row_id, enc_ids, target, len(q_in.split(" "))

def collate_train(batch):
    enc_list, dec_list, w_list = zip(*batch)
    max_e = max(len(x) for x in enc_list)
    max_d = max(len(x) for x in dec_list)
    enc = torch.full((len(batch), max_e), PAD_ID, dtype=torch.long)
    dec = torch.full((len(batch), max_d), PAD_ID, dtype=torch.long)
    wgt = torch.zeros((len(batch), max_d - 1), dtype=torch.float32)
    for i, (e, d, w) in enumerate(zip(enc_list, dec_list, w_list)):
        enc[i, :len(e)] = torch.tensor(e, dtype=torch.long)
        dec[i, :len(d)] = torch.tensor(d, dtype=torch.long)
        wgt[i, :len(w)] = torch.tensor(w, dtype=torch.float32)
    return enc, dec, wgt

def collate_eval(batch):
    row_ids, enc_list, targets, n_words = zip(*batch)
    max_e = max(len(x) for x in enc_list)
    enc = torch.full((len(batch), max_e), PAD_ID, dtype=torch.long)
    for i, e in enumerate(enc_list):
        enc[i, :len(e)] = torch.tensor(e, dtype=torch.long)
    return list(row_ids), enc, list(targets), list(n_words)

# =============================================================================
# CUSTOM KV-CACHED ENCODER-DECODER TRANSFORMER (FAST BEAM SEARCH)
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

    def forward(self, x, offset: int = 0):
        return x + self.pe[:, offset:offset + x.size(1)]

class CachedDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_out = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def _split_heads(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        B, H, T, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * Dh)

    def forward(self, x, mem, src_pad_mask=None, self_kv=None, cross_kv=None):
        # Self-attention (causal)
        h = self.norm1(x)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        if self_kv is not None:
            k = torch.cat([self_kv[0], k], dim=2)
            v = torch.cat([self_kv[1], v], dim=2)
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        new_self_kv = (k, v)
        x = x + self.drop(self.self_out(self._merge_heads(attn_out)))

        # Cross-attention
        h2 = self.norm2(x)
        cq = self._split_heads(self.cross_q(h2))
        if cross_kv is None:
            ck, cv = self.cross_kv(mem).chunk(2, dim=-1)
            ck, cv = self._split_heads(ck), self._split_heads(cv)
            cross_kv = (ck, cv)
        else:
            ck, cv = cross_kv

        # src_pad_mask: (B, S) True where padded -> attn_mask True where ALLOWED (or -inf float)
        attn_mask = None
        if src_pad_mask is not None:
            attn_mask = (~src_pad_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
        cout = F.scaled_dot_product_attention(
            cq, ck, cv, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.drop(self.cross_out(self._merge_heads(cout)))

        # FFN
        h3 = self.norm3(x)
        x = x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(h3)))))
        return x, new_self_kv, cross_kv

class CachedEncDecTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=384, n_heads=6, d_ff=1536,
                 num_enc_layers=6, num_dec_layers=6, dropout=0.1):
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
        self.dec_layers = nn.ModuleList([
            CachedDecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.zeros_(self.embed.weight[PAD_ID])

    def encode(self, src):
        src_pad = (src == PAD_ID)
        x = self.drop(self.pe(self.embed(src) * math.sqrt(self.d_model), offset=0))
        mem = self.encoder(x, src_key_padding_mask=src_pad)
        return mem, src_pad

    def forward(self, src, tgt_in):
        mem, src_pad = self.encode(src)
        y = self.drop(self.pe(self.embed(tgt_in) * math.sqrt(self.d_model), offset=0))
        for layer in self.dec_layers:
            y, _, _ = layer(y, mem, src_pad_mask=src_pad)
        return self.lm_head(self.dec_norm(y))

    def decode_step(self, tok_ids, mem, src_pad, step, past_self_kvs, past_cross_kvs):
        # tok_ids: (BK, 1)
        y = self.pe(self.embed(tok_ids) * math.sqrt(self.d_model), offset=step)
        new_self_kvs = []
        new_cross_kvs = []
        for i, layer in enumerate(self.dec_layers):
            skv = past_self_kvs[i] if past_self_kvs is not None else None
            ckv = past_cross_kvs[i] if past_cross_kvs is not None else None
            y, n_skv, n_ckv = layer(y, mem, src_pad_mask=src_pad, self_kv=skv, cross_kv=ckv)
            new_self_kvs.append(n_skv)
            new_cross_kvs.append(n_ckv)
        logits = self.lm_head(self.dec_norm(y))[:, -1, :]
        return logits, new_self_kvs, new_cross_kvs

@torch.no_grad()
def kv_cached_beam_search(model, src, beam_size=6, max_len=128, amp_dtype=torch.float16):
    """Fast KV-cached beam search for full-sentence generation, aggregating by last word."""
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    B = src.size(0)
    device = src.device

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        mem, src_pad = raw.encode(src)

    mem_exp = mem.unsqueeze(1).expand(B, beam_size, mem.size(1), mem.size(2)).reshape(B * beam_size, mem.size(1), mem.size(2))
    src_pad_exp = src_pad.unsqueeze(1).expand(B, beam_size, src_pad.size(1)).reshape(B * beam_size, src_pad.size(1))

    cur_tok = torch.full((B * beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    seqs = torch.full((B, beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((B, beam_size), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((B, beam_size), dtype=torch.bool, device=device)

    past_self_kvs = None
    past_cross_kvs = None
    batch_offsets = (torch.arange(B, device=device) * beam_size).unsqueeze(1)  # (B, 1)

    for step in range(max_len):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits, past_self_kvs, past_cross_kvs = raw.decode_step(
                cur_tok, mem_exp, src_pad_exp, step, past_self_kvs, past_cross_kvs
            )
        log_probs = F.log_softmax(logits.float(), dim=-1).view(B, beam_size, VOCAB_SIZE)
        for bad_id in (PAD_ID, BOS_ID, SEP_ID, IO_ID, Q_ID, UNK_ID):
            log_probs[:, :, bad_id] = -1e9

        if finished.any():
            fin_mask = finished.unsqueeze(-1)
            fin_lp = torch.full_like(log_probs, -1e9)
            fin_lp[:, :, EOS_ID] = 0.0
            log_probs = torch.where(fin_mask, fin_lp, log_probs)

        cand_scores = scores.unsqueeze(-1) + log_probs
        if step == 0:
            top_scores, top_idx = cand_scores[:, 0, :].topk(beam_size, dim=-1)
            beam_idx = torch.zeros_like(top_idx)
            tok_idx = top_idx
        else:
            top_scores, top_idx = cand_scores.view(B, -1).topk(beam_size, dim=-1)
            beam_idx = top_idx // VOCAB_SIZE
            tok_idx = top_idx % VOCAB_SIZE

        # Reorder KV caches according to selected beams
        flat_beam_idx = (batch_offsets + beam_idx).view(-1)
        past_self_kvs = [
            (k.index_select(0, flat_beam_idx), v.index_select(0, flat_beam_idx))
            for (k, v) in past_self_kvs
        ]

        gather_idx = beam_idx.unsqueeze(-1).expand(B, beam_size, seqs.size(2))
        seqs = torch.cat([torch.gather(seqs, 1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        cur_tok = tok_idx.view(B * beam_size, 1)
        scores = top_scores
        finished = torch.gather(finished, 1, beam_idx) | (tok_idx == EOS_ID)
        if finished.all():
            break

    # Extract LAST WORD from each full-sentence beam and aggregate via logsumexp
    results = []
    seqs_cpu = seqs.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
    for b in range(B):
        word_lps = defaultdict(list)
        for k in range(beam_size):
            sent = decode_ids(seqs_cpu[b][k][1:])
            if not sent:
                continue
            last_w = sent.split(" ")[-1].strip()
            if not last_w:
                continue
            word_lps[last_w].append(float(scores_cpu[b][k]))
        agg = []
        for w, lps in word_lps.items():
            m = max(lps)
            lse = m + math.log(sum(math.exp(x - m) for x in lps))
            agg.append((w, lse))
        agg.sort(key=lambda x: -x[1])
        if not agg:
            agg = [("a", -100.0), ("e", -101.0)]
        elif len(agg) == 1:
            alt = agg[0][0] + "a" if len(agg[0][0]) < 18 else agg[0][0][:-1]
            agg.append((alt if alt else "a", agg[0][1] - 10.0))
        results.append(agg)
    return results

@torch.no_grad()
def evaluate_items(model, items, batch_size=64, beam_size=6, amp_dtype=torch.float16):
    # Sort by query n_words so batches have similar decoding lengths (much faster!)
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    sorted_items = [items[i] for i in order]
    ds = EvalEpisodeDataset(sorted_items)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_eval, num_workers=2)

    out_map = {}
    hit1_sum, hit2_sum, total = 0, 0, 0
    for row_ids, enc, targets, n_words in dl:
        enc = enc.cuda(non_blocking=True)
        # Dynamic max_len bound for batch
        max_gen = min(CFG["max_dec_len"] - 2, max(24, max(n_words) * 16 + 12))
        beams = kv_cached_beam_search(model, enc, beam_size=beam_size, max_len=max_gen, amp_dtype=amp_dtype)
        for rid, b_list, tgt in zip(row_ids, beams, targets):
            p1, p2 = b_list[0][0], b_list[1][0]
            if tgt:
                total += 1
                if p1 == tgt:
                    hit1_sum += 1
                if p1 == tgt or p2 == tgt:
                    hit2_sum += 1
            out_map[rid] = {
                "row_id": rid,
                "pred_1": p1,
                "pred_2": p2,
                "cands": json.dumps([[w, round(s, 4)] for w, s in b_list[:beam_size]]),
            }
    rows = [out_map[it[0]] for it in items]
    return pd.DataFrame(rows), hit1_sum / max(1, total), hit2_sum / max(1, total)

def main():
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"EXP-02v2 Native FP16 Full-Sentence CoT | Data dir: {data_dir}")
    print(f"CUDA: {torch.cuda.is_available()}, count: {torch.cuda.device_count()}, GPU0: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    print(f"Using AMP={amp_dtype}, scaler={use_scaler}")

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

    train_ds = TrainFullSentDataset(train_task_data, tasks_per_epoch_mult=2)
    train_dl = DataLoader(
        train_ds, batch_size=CFG["batch_size"], shuffle=True,
        collate_fn=collate_train, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True
    )

    model = CachedEncDecTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=CFG["d_model"],
        n_heads=CFG["n_heads"],
        d_ff=CFG["d_ff"],
        num_enc_layers=CFG["num_enc_layers"],
        num_dec_layers=CFG["num_dec_layers"],
        dropout=CFG["dropout"],
    ).cuda()
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    if torch.cuda.device_count() > 1:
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
    best_ckpt = "exp02v2_best.pt"
    val_unseen_fast = val_unseen_items[:300]

    for epoch in range(1, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        for src, dec, wgt in train_dl:
            src = src.cuda(non_blocking=True)
            dec = dec.cuda(non_blocking=True)
            wgt = wgt.cuda(non_blocking=True)
            tgt_in, tgt_out = dec[:, :-1], dec[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(src, tgt_in)
                per_tok = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1),
                    ignore_index=PAD_ID, reduction="none"
                ).view_as(tgt_out)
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

    print("Running FULL OOF evaluation (beam=6)...", flush=True)
    oof_u, u1, u2 = evaluate_items(model, val_unseen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    oof_s, s1, s2 = evaluate_items(model, val_seen_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([oof_u, oof_s], ignore_index=True).to_csv("exp02v2_val_oof.csv", index=False)

    print(f"\n=== FINAL EXP-02v2 FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f})", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f})", flush=True)

    print("Running FULL Test inference (beam=4)...", flush=True)
    test_beams, _, _ = evaluate_items(model, test_items, batch_size=64, beam_size=CFG["beam_size"], amp_dtype=amp_dtype)
    test_beams.to_csv("exp02v2_test_beams.csv", index=False)
    sub = test_beams[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("exp02v2_test_sub.csv", index=False)
    md5 = hashlib.md5(open("exp02v2_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved exp02v2_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | MD5={md5}", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
