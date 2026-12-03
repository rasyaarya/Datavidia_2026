#!/usr/bin/env python3
"""
ENC-05 SC-CTC+mod67: 100% Pure Bidirectional Transformer Encoder (12L d512, RoPE+SwiGLU, ~39M)
        + Alignment-Free 28-Slot CTC Head (CTCLoss + CTC Prefix Beam Search)
        + Rich Automatic FAQ #18 State-Transition & Support-Alignment Features (341-d + 13 discrete)
        + Target-Focused Multi-Query Packing (Up to 10 target queries/ep, ~2x faster than ENC-02!)
        + Full 48-Epoch Cosine Annealing + Anti-Overfitting Stack (dropout=0.15, wd=0.08, EMA)

Combines BOTH proven breakthroughs from our Pure Encoder experiments:
- ENC-02 proved Alignment-Free CTC beats Position-CE by +3.56% (+14.9% shrink, +8.3% grow>=+3, Top8=0.7442)
- DGP Forensics proved 341-d per-letter mod-{2,3,4,5} prefix counters + prev boundary + support shift
  features (FAQ #18) directly expose FSM state transitions, while target-focused packing doubles speed!

100% COMPLIANT with Datavidia 11.0 Task 3 Official Rules & FAQ #1-#19 (Pure Encoder-Only, ZERO decoder).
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
TRAIN_SEED = 888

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
    "dropout": 0.15,
    "n_slots": 28,          # >= max_len(20) + adjacent duplicates -> 0% CTC truncation
    "max_seq_len": 1920,
    "batch_size": 16,       # 8/GPU on 2x T4 (or 8 on 1 GPU)
    "grad_accum": 4,        # effective batch = 64
    "lr": 3.0e-4,           # Warm-start LR from ENC-04 Ep21 -> cosine anneals to 1.5e-5!
    "min_lr": 1.5e-5,
    "weight_decay": 0.08,
    "ema_decay": 0.996,     # Faster EMA catch-up for 13-epoch warm-start run
    "warmup_epochs": 1,
    "max_epochs": 13,       # ~7.5h on 1x T4 (11:35 -> 19:05 WIB) + full cosine cooldown!
    "max_train_minutes": 450.0,
    "n_tta": 12,            # Test M=12 TTA (~18m)
    "oof_tta": 8,           # OOF M=8 TTA (~25m)
    "eval_every": 2,
    "num_workers": 2,
}

W_UNSEEN_T = 4250.0 / 4700.0
W_SEEN_TR = 450.0 / 4700.0

PAD_ID, CLS_ID, SEP_ID, IO_ID, Q_ID, WSEP_ID, MASK_ID = 0, 1, 2, 3, 4, 5, 6
UNK_ID = 33
VOCAB_SIZE = 34
BLANK_CLS = 26
OUT_CLASSES = 27
N_SLOTS = CFG["n_slots"]
VOWELS = set("aeiou")
ALPHA19 = "abdeghiklmnoprstuwy"
ALPHA19_IDX = {ch: i for i, ch in enumerate(ALPHA19)}
N_ALPHA19 = len(ALPHA19)

CHAR2ID = {}
ID2CHAR = {}
for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    CHAR2ID[ch] = 7 + i
    ID2CHAR[i] = ch

# 13 discrete structural & FAQ #18 alignment features per token
# char_pos up to 27 (28=spec), rev_pos up to 20 (21=spec/mask)
FEAT_SIZES = (6, 29, 22, 9, 22, 3, 20, 27, 27, 27, 27, 27, 6)
SPEC_FEAT = (0, 28, 21, 8, 21, 0, 19, 26, 26, 26, 26, 26, 5)
N_DISC_FEATS = len(FEAT_SIZES)

VOWEL2IDX = {"a": 0, "e": 1, "i": 2, "o": 3, "u": 4}
N_COUNTERS = 24
CONT_DIM = N_COUNTERS * 14 + 41 + 60  # 437 (adds mod 6 & mod 7 harmonics -> +13% pure-partition machines!)
ZERO_CONT = np.zeros(CONT_DIM, dtype=np.float32)

_TRIG_TABLE = np.zeros((128, 14), dtype=np.float32)
for _c in range(128):
    _TRIG_TABLE[_c, 0] = 1.0 if _c > 0 else 0.0
    _TRIG_TABLE[_c, 1] = 1.0 if _c >= 2 else 0.0
    _TRIG_TABLE[_c, 2] = min(_c, 10) / 10.0
    _TRIG_TABLE[_c, 3] = 1.0 if (_c % 2 == 0) else -1.0
    _TRIG_TABLE[_c, 4] = math.sin(2.0 * math.pi * _c / 3.0)
    _TRIG_TABLE[_c, 5] = math.cos(2.0 * math.pi * _c / 3.0)
    _TRIG_TABLE[_c, 6] = math.sin(2.0 * math.pi * _c / 4.0)
    _TRIG_TABLE[_c, 7] = math.cos(2.0 * math.pi * _c / 4.0)
    _TRIG_TABLE[_c, 8] = math.sin(2.0 * math.pi * _c / 5.0)
    _TRIG_TABLE[_c, 9] = math.cos(2.0 * math.pi * _c / 5.0)
    _TRIG_TABLE[_c, 10] = math.sin(2.0 * math.pi * _c / 6.0)
    _TRIG_TABLE[_c, 11] = math.cos(2.0 * math.pi * _c / 6.0)
    _TRIG_TABLE[_c, 12] = math.sin(2.0 * math.pi * _c / 7.0)
    _TRIG_TABLE[_c, 13] = math.cos(2.0 * math.pi * _c / 7.0)

def compute_word_cont_vec(counters, prev_w: str, cur_w: str) -> np.ndarray:
    vec = np.zeros(CONT_DIM, dtype=np.float32)
    idx_c = np.clip(counters, 0, 127)
    vec[:336] = _TRIG_TABLE[idx_c].reshape(-1)
    if prev_w:
        p0 = ALPHA19_IDX.get(prev_w[0], 19)
        p1 = ALPHA19_IDX.get(prev_w[-1], 19)
        vec[336 + p0] = 1.0
        vec[356 + p1] = 1.0
        vec[376] = min(len(prev_w), 12) / 12.0
    else:
        vec[336 + 19] = 1.0
        vec[356 + 19] = 1.0
    if cur_w:
        c0 = ALPHA19_IDX.get(cur_w[0], 19)
        c1 = ALPHA19_IDX.get(cur_w[-1], 19)
        c2 = ALPHA19_IDX.get(cur_w[1], 19) if len(cur_w) > 1 else 19
        vec[377 + c0] = 1.0
        vec[397 + c1] = 1.0
        vec[417 + c2] = 1.0
    return vec

def get_last_vowel_idx(w: str) -> int:
    for ch in reversed(w):
        if ch in VOWEL2IDX:
            return VOWEL2IDX[ch]
    return 5

def find_data_dir():
    for c in [
        "/content/data",
        "/kaggle/input/task-3-datavidia-11-0",
        "/kaggle/input/competitions/task-3-datavidia-11-0",
        "/home/hilal/kuliah/datavidia/task3/data",
        "./data",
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

def encode_support_sentence_rich(sin: str, sout: str):
    toks, dfeats, wvecs, wmap = [], [], [ZERO_CONT], []
    wi, wo = sin.split(" "), sout.split(" ")
    n_w = len(wi)
    counters = np.zeros(N_COUNTERS, dtype=np.int32)
    prev_w = ""

    for w_i, (a, b) in enumerate(zip(wi, wo)):
        w_idx_c = min(w_i, 7)
        a_len, b_len = len(a), len(b)
        a_len_c = min(a_len, 20)
        ldiff_c = max(0, min(18, (b_len - a_len) + 6))
        lv_idx = get_last_vowel_idx(a)

        counters[23] = w_i
        wvec_id = len(wvecs)
        wvecs.append(compute_word_cont_vec(counters, prev_w, a))

        for c_i, ch in enumerate(a):
            toks.append(CHAR2ID.get(ch, UNK_ID))
            cc = 1 if ch in VOWELS else 2
            dfeats.append((1, min(c_i, 27), min(a_len - 1 - c_i, 20), w_idx_c, a_len_c, cc, ldiff_c, 26, 26, 26, 26, 26, lv_idx))
            wmap.append(wvec_id)

        toks.append(IO_ID)
        dfeats.append((0, 28, 21, w_idx_c, a_len_c, 0, ldiff_c, 26, 26, 26, 26, 26, lv_idx))
        wmap.append(wvec_id)

        for c_i, ch in enumerate(b):
            o_ord = ord(ch) - 97 if ("a" <= ch <= "z") else -1
            f_sh = r_sh = m_sh = 26
            al_in = mi_in = 26
            if o_ord >= 0:
                if c_i < a_len:
                    w_ord = ord(a[c_i]) - 97
                    f_sh = (o_ord - w_ord) % 26
                    al_in = w_ord
                    m_ord = ord(a[a_len - 1 - c_i]) - 97
                    m_sh = (o_ord - m_ord) % 26
                    mi_in = m_ord
                rev_from_end = b_len - 1 - c_i
                if rev_from_end < a_len:
                    wr_ord = ord(a[a_len - 1 - rev_from_end]) - 97
                    r_sh = (o_ord - wr_ord) % 26
            toks.append(CHAR2ID.get(ch, UNK_ID))
            cc = 1 if ch in VOWELS else 2
            dfeats.append((2, min(c_i, 27), min(b_len - 1 - c_i, 20), w_idx_c, a_len_c, cc, ldiff_c, f_sh, r_sh, m_sh, al_in, mi_in, lv_idx))
            wmap.append(wvec_id)

        toks.append(SEP_ID if w_i == n_w - 1 else WSEP_ID)
        dfeats.append(SPEC_FEAT)
        wmap.append(0)

        counters[19] += a_len + 1
        counters[20] += a_len
        for ch in a:
            ai = ALPHA19_IDX.get(ch)
            if ai is not None:
                counters[ai] += 1
            if ch in VOWELS:
                counters[21] += 1
            else:
                counters[22] += 1
        prev_w = a

    return toks, dfeats, wvecs, wmap

def encode_query_ctc_target_focused(inp_sent: str, out_last_word: str = None, n_slots: int = N_SLOTS):
    """
    Target-Focused Pure Encoder CTC Query Representation:
      [Q] q_0 <WSEP> q_1 <WSEP> ... q_{M-1} <IO> [MASK]*28 <SEP>
    Proportional input-char & mirror-char alignment injected directly onto all 28 CTC slots!
    """
    toks, dfeats, wvecs, wmap = [Q_ID], [SPEC_FEAT], [ZERO_CONT], [0]
    wi = inp_sent.split(" ")
    n_w = len(wi)
    counters = np.zeros(N_COUNTERS, dtype=np.int32)
    prev_w = ""
    last_slot_start = 0
    tgt_ids = None

    for w_i, a in enumerate(wi):
        is_last = (w_i == n_w - 1)
        w_idx_c = min(w_i, 7)
        a_len = len(a)
        a_len_c = min(a_len, 20)
        lv_idx = get_last_vowel_idx(a)

        counters[23] = w_i
        wvec_id = len(wvecs)
        wvecs.append(compute_word_cont_vec(counters, prev_w, a))

        role_in = 4 if is_last else 3
        for c_i, ch in enumerate(a):
            toks.append(CHAR2ID.get(ch, UNK_ID))
            cc = 1 if ch in VOWELS else 2
            dfeats.append((role_in, min(c_i, 27), min(a_len - 1 - c_i, 20), w_idx_c, a_len_c, cc, 19, 26, 26, 26, 26, 26, lv_idx))
            wmap.append(wvec_id)

        if not is_last:
            toks.append(WSEP_ID)
            dfeats.append(SPEC_FEAT)
            wmap.append(0)
        else:
            toks.append(IO_ID)
            dfeats.append((0, 28, 21, w_idx_c, a_len_c, 0, 19, 26, 26, 26, 26, 26, lv_idx))
            wmap.append(wvec_id)

            last_slot_start = len(toks)
            for s_i in range(n_slots):
                # Proportional mapping across the 28 CTC slots for both forward & mirrored input chars!
                p_idx = min(a_len - 1, int(s_i * a_len / n_slots)) if a_len > 0 else -1
                al_in = (ord(a[p_idx]) - 97) if (p_idx >= 0 and "a" <= a[p_idx] <= "z") else 26
                mi_in = (ord(a[a_len - 1 - p_idx]) - 97) if (p_idx >= 0 and "a" <= a[a_len - 1 - p_idx] <= "z") else 26
                toks.append(MASK_ID)
                dfeats.append((5, s_i, 21, w_idx_c, a_len_c, 0, 19, 26, 26, 26, al_in, mi_in, lv_idx))
                wmap.append(wvec_id)

            if out_last_word is not None:
                tgt_ids = [ord(ch) - 97 for ch in out_last_word if "a" <= ch <= "z"]

            toks.append(SEP_ID)
            dfeats.append(SPEC_FEAT)
            wmap.append(0)

        counters[19] += a_len + 1
        counters[20] += a_len
        for ch in a:
            ai = ALPHA19_IDX.get(ch)
            if ai is not None:
                counters[ai] += 1
            if ch in VOWELS:
                counters[21] += 1
            else:
                counters[22] += 1
        prev_w = a

    return toks, dfeats, wvecs, wmap, last_slot_start, tgt_ids

def assemble_support_prefix(support_pairs):
    toks, dfeats, wvecs, wmap = [CLS_ID], [SPEC_FEAT], [ZERO_CONT], [0]
    for sin, sout in support_pairs:
        st, sd, sw, sm = encode_support_sentence_rich(sin, sout)
        off = len(wvecs) - 1
        wvecs.extend(sw[1:])
        toks.extend(st); dfeats.extend(sd)
        wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in sm])
    return toks, dfeats, wvecs, wmap

# =============================================================================
# TARGET-FOCUSED MULTI-QUERY RICH-EDA CTC DATASET
# =============================================================================
class RichEDACTCEncoderDataset(Dataset):
    def __init__(self, task_data: dict, max_seq_len: int = 1920):
        self.task_ids = sorted(task_data.keys())
        self.task_data = task_data
        self.max_seq_len = max_seq_len
        self.est_lens = [sum(len(r[1]) + len(r[2]) for r in task_data[tid]) for tid in self.task_ids]

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, idx):
        tid = self.task_ids[idx]
        rows = self.task_data[tid]
        n_rows = len(rows)

        if n_rows == 13:
            r = random.random()
            if r < 0.55:
                sup_chosen = random.sample(rows[:8], 6)
                sup_ridx = {x[0] for x in sup_chosen}
                q_rows = [x for x in rows if x[0] not in sup_ridx]
            elif r < 0.70:
                k = random.choice([4, 5])
                sup_chosen = random.sample(rows[:8], k)
                sup_ridx = {x[0] for x in sup_chosen}
                q_rows = [x for x in rows if x[0] not in sup_ridx]
            else:
                k = random.choice([7, 8, 9, 10, 11, 12])
                sup_chosen = random.sample(rows, k)
                sup_ridx = {x[0] for x in sup_chosen}
                q_rows = [x for x in rows if x[0] not in sup_ridx]
        else:
            k = min(random.choice([4, 5, 6, 6, 6, 7, 8, 9]), n_rows - 1)
            sup_chosen = random.sample(rows, k)
            sup_ridx = {x[0] for x in sup_chosen}
            q_rows = [x for x in rows if x[0] not in sup_ridx]

        random.shuffle(sup_chosen)
        toks, dfeats, wvecs, wmap = assemble_support_prefix([(x[1], x[2]) for x in sup_chosen])
        sup_len = len(toks)
        pos_ids = list(range(sup_len))
        seg_ids = [0] * sup_len
        spans = []

        cand_queries = []
        for ridx, q_in, q_out in q_rows:
            wi, wo = q_in.split(" "), q_out.split(" ")
            cand_queries.append((q_in, wo[-1], 0 if ridx >= 8 else 1))
            if len(wi) >= 2:
                cut = random.randint(1, len(wi) - 1)
                cand_queries.append((" ".join(wi[:cut]), wo[cut - 1], 2))
                if len(wi) >= 5:
                    cut2 = random.randint(1, len(wi) - 1)
                    if cut2 != cut:
                        cand_queries.append((" ".join(wi[:cut2]), wo[cut2 - 1], 2))

        q_prio0 = [x for x in cand_queries if x[2] == 0]
        q_rest = [x for x in cand_queries if x[2] > 0]
        random.shuffle(q_prio0); random.shuffle(q_rest)
        ordered_q = q_prio0 + q_rest

        q_seg = 0
        for q_in, q_tgt_w, prio in ordered_q:
            qt, qd, qw, qm, rel_slot, tids = encode_query_ctc_target_focused(q_in, q_tgt_w, n_slots=N_SLOTS)
            if not tids or len(toks) + len(qt) > self.max_seq_len:
                continue
            q_offset = len(toks)
            q_seg += 1
            off = len(wvecs) - 1
            wvecs.extend(qw[1:])
            toks.extend(qt); dfeats.extend(qd)
            wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in qm])
            pos_ids.extend(range(sup_len, sup_len + len(qt)))
            seg_ids.extend([q_seg] * len(qt))
            spans.append((q_offset + rel_slot, tids, 1.5 if prio == 0 else 1.0))
            if q_seg >= 10:
                break

        cont_arr = np.asarray(wvecs, dtype=np.float32)
        tok_cont = cont_arr[np.asarray(wmap, dtype=np.int64)]
        return toks, dfeats, tok_cont, pos_ids, seg_ids, spans

class LengthBucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size: int, mega_mult: int = 32):
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_mult

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        random.shuffle(indices)
        batches = []
        for start in range(0, len(indices), self.mega_size):
            chunk = indices[start:start + self.mega_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                batches.append(chunk[b_start:b_start + self.batch_size])
        random.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return len(self.lengths) // self.batch_size

def build_pure_bidirectional_mask(seg_ids: torch.Tensor) -> torch.Tensor:
    """100% PURE BIDIRECTIONAL ENCODER MASK (ZERO CAUSAL MASK ANYWHERE!)."""
    B, T = seg_ids.shape
    device = seg_ids.device
    q_seg = seg_ids.unsqueeze(2)
    k_seg = seg_ids.unsqueeze(1)
    is_q_sup = (q_seg == 0)
    is_k_sup = (k_seg == 0)
    is_q_qry = (q_seg > 0)
    mask = (is_q_sup & is_k_sup) | (is_q_qry & is_k_sup) | (is_q_qry & (q_seg == k_seg))
    diag = torch.eye(T, dtype=torch.bool, device=device).unsqueeze(0)
    mask = mask | ((q_seg < 0) & diag)
    return mask.unsqueeze(1)

def collate_rich_ctc_train(batch):
    tok_l, df_l, cf_l, pos_l, seg_l, span_l = zip(*batch)
    raw_max = max(len(x) for x in tok_l)
    max_t = ((raw_max + 7) // 8) * 8
    B = len(batch)

    ids = torch.full((B, max_t), PAD_ID, dtype=torch.long)
    dfeats = torch.zeros((B, max_t, N_DISC_FEATS), dtype=torch.long)
    for f_i, sv in enumerate(SPEC_FEAT):
        dfeats[:, :, f_i] = sv
    cfeats = torch.zeros((B, max_t, CONT_DIM), dtype=torch.float16)
    pos = torch.zeros((B, max_t), dtype=torch.long)
    seg = torch.full((B, max_t), -1, dtype=torch.long)

    span_b, span_s, flat_tgts, tgt_lens, span_w = [], [], [], [], []
    for i, (tk, df, cf, ps, sg, sp) in enumerate(zip(tok_l, df_l, cf_l, pos_l, seg_l, span_l)):
        L = len(tk)
        ids[i, :L] = torch.tensor(tk, dtype=torch.long)
        dfeats[i, :L] = torch.tensor(df, dtype=torch.long)
        cfeats[i, :L] = torch.from_numpy(cf).to(torch.float16)
        pos[i, :L] = torch.tensor(ps, dtype=torch.long)
        seg[i, :L] = torch.tensor(sg, dtype=torch.long)
        for s_start, tids, w in sp:
            span_b.append(i)
            span_s.append(s_start)
            flat_tgts.extend(tids)
            tgt_lens.append(len(tids))
            span_w.append(w)

    attn_mask = build_pure_bidirectional_mask(seg)
    return (
        ids, dfeats, cfeats, pos, attn_mask,
        torch.tensor(span_b, dtype=torch.long),
        torch.tensor(span_s, dtype=torch.long),
        torch.tensor(flat_tgts, dtype=torch.long),
        torch.tensor(tgt_lens, dtype=torch.long),
        torch.tensor(span_w, dtype=torch.float32),
    )

# =============================================================================
# MODEL: 100% PURE BIDIRECTIONAL RICH-EDA CTC ENCODER + EMA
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

class BidirectionalEncoderBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1408, dropout=0.15):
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

    def forward(self, x, cos, sin, attn_mask):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope_pos(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope_pos(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        x = x + self.drop(self.wo(out.transpose(1, 2).contiguous().view(B, T, D)))
        h2 = self.norm2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x

class RichEDAPureCTCEncoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, out_classes=OUT_CLASSES,
                 d_model=512, n_heads=8, d_ff=1408, n_layers=12, dropout=0.15, max_len=2560):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.feat_embeds = nn.ModuleList([nn.Embedding(sz, d_model) for sz in FEAT_SIZES])
        self.cont_proj = nn.Sequential(
            nn.Linear(CONT_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.emb_norm = RMSNorm(d_model)
        self.emb_drop = nn.Dropout(dropout * 0.5)
        self.layers = nn.ModuleList([BidirectionalEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.ctc_head = nn.Linear(d_model, out_classes)
        self.sc_proj = nn.Linear(out_classes, d_model, bias=False)  # Self-Conditioned CTC (Nozaki & Komatsu 2021)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])
        for fe in self.feat_embeds:
            nn.init.normal_(fe.weight, std=0.01)
        with torch.no_grad():
            self.ctc_head.bias[BLANK_CLS] = 2.0

    def forward(self, ids, dfeats, cfeats, pos_ids, attn_mask):
        x = self.tok_embed(ids)
        for i, fe in enumerate(self.feat_embeds):
            x = x + fe(dfeats[:, :, i])
        x = x + self.cont_proj(cfeats.to(x.dtype))
        x = self.emb_drop(self.emb_norm(x))

        pos_c = pos_ids.clamp(0, self.rope_cos.size(0) - 1)
        cos = self.rope_cos[pos_c].unsqueeze(1)
        sin = self.rope_sin[pos_c].unsqueeze(1)
        inter_logits = []
        for idx_l, layer in enumerate(self.layers):
            x = layer(x, cos, sin, attn_mask=attn_mask)
            if idx_l in (3, 7):  # Self-Conditioned InterCTC at layers 4 & 8 (100% Pure Encoder-Only!)
                il = self.ctc_head(self.norm(x))
                inter_logits.append(il)
                x = x + self.sc_proj(F.softmax(il.float(), dim=-1).to(x.dtype))
        final_logits = self.ctc_head(self.norm(x))
        if self.training:
            return final_logits, inter_logits
        return final_logits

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
# CTC PREFIX BEAM SEARCH + SINGLE-PASS TTA INFERENCE
# =============================================================================
NEG_INF = -1e18

def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF / 2: return b
    if b <= NEG_INF / 2: return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))

def ctc_prefix_beam_search(lp_np: np.ndarray, beam_size: int = 12, top_sym: int = 8):
    T = lp_np.shape[0]
    beam = {"": (0.0, NEG_INF)}
    for t in range(T):
        row = lp_np[t]
        top_idx = np.argpartition(row, -top_sym)[-top_sym:]
        syms = set(int(c) for c in top_idx)
        syms.add(BLANK_CLS)
        next_beam = {}
        for pref, (pb, pnb) in beam.items():
            p_tot = _logaddexp(pb, pnb)
            for s in syms:
                p_s = float(row[s])
                if s == BLANK_CLS:
                    nb_b, nb_nb = next_beam.get(pref, (NEG_INF, NEG_INF))
                    next_beam[pref] = (_logaddexp(nb_b, p_tot + p_s), nb_nb)
                else:
                    ch = ID2CHAR[s]
                    if len(pref) > 0 and pref[-1] == ch:
                        nb_b, nb_nb = next_beam.get(pref, (NEG_INF, NEG_INF))
                        next_beam[pref] = (nb_b, _logaddexp(nb_nb, pnb + p_s))
                        npref = pref + ch
                        nb_b2, nb_nb2 = next_beam.get(npref, (NEG_INF, NEG_INF))
                        next_beam[npref] = (nb_b2, _logaddexp(nb_nb2, pb + p_s))
                    else:
                        npref = pref + ch
                        nb_b2, nb_nb2 = next_beam.get(npref, (NEG_INF, NEG_INF))
                        next_beam[npref] = (nb_b2, _logaddexp(nb_nb2, p_tot + p_s))
        ranked = sorted(next_beam.items(), key=lambda kv: -_logaddexp(kv[1][0], kv[1][1]))
        beam = dict(ranked[:beam_size])
    out = [(pref, _logaddexp(pb, pnb)) for pref, (pb, pnb) in beam.items() if pref]
    out.sort(key=lambda x: -x[1])
    return out[:beam_size]

@torch.no_grad()
def run_rich_ctc_tta_worker(model, items, n_tta=12, batch_size=32, amp_dtype=torch.float16, device="cuda:0"):
    use_amp = str(device).startswith("cuda")
    sent_cache = {}
    def get_sup_enc(sin, sout):
        k = (sin, sout)
        v = sent_cache.get(k)
        if v is None:
            v = encode_support_sentence_rich(sin, sout)
            sent_cache[k] = v
        return v

    tasks = []
    for idx, (rid, q_in, sup_pairs, tgt) in enumerate(items):
        qt, qd, qw, qm, last_rel, _ = encode_query_ctc_target_focused(q_in, out_last_word=None, n_slots=N_SLOTS)
        for p_i in range(n_tta):
            sup_copy = list(sup_pairs)
            random.Random(FOLD_SEED * 1000 + idx * 19 + p_i).shuffle(sup_copy)
            toks = [CLS_ID]; dfeats = [SPEC_FEAT]; wvecs = [ZERO_CONT]; wmap = [0]
            for sin, sout in sup_copy:
                st, sd, sw, sm = get_sup_enc(sin, sout)
                off = len(wvecs) - 1
                wvecs.extend(sw[1:])
                toks.extend(st); dfeats.extend(sd)
                wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in sm])
            sup_len = len(toks)
            off = len(wvecs) - 1
            wvecs.extend(qw[1:])
            toks.extend(qt); dfeats.extend(qd)
            wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in qm])
            last_abs = sup_len + last_rel
            tasks.append((rid, p_i, toks, dfeats, wvecs, wmap, sup_len, last_abs))

    tasks.sort(key=lambda x: len(x[2]))
    per_rid_perms = defaultdict(lambda: [[] for _ in range(n_tta)])

    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start:start + batch_size]
        B = len(chunk)
        raw_max = max(len(c[2]) for c in chunk)
        max_t = ((raw_max + 7) // 8) * 8

        ids = torch.full((B, max_t), PAD_ID, dtype=torch.long)
        dfeats = torch.zeros((B, max_t, N_DISC_FEATS), dtype=torch.long)
        for f_i, sv in enumerate(SPEC_FEAT):
            dfeats[:, :, f_i] = sv
        cfeats = torch.zeros((B, max_t, CONT_DIM), dtype=torch.float16)
        pos = torch.zeros((B, max_t), dtype=torch.long)
        seg = torch.full((B, max_t), -1, dtype=torch.long)

        for i, (_, _, tk, df, wv, wm, sl, _) in enumerate(chunk):
            L = len(tk)
            ids[i, :L] = torch.tensor(tk, dtype=torch.long)
            dfeats[i, :L] = torch.tensor(df, dtype=torch.long)
            carr = np.asarray(wv, dtype=np.float32)
            cfeats[i, :L] = torch.from_numpy(carr[np.asarray(wm, dtype=np.int64)]).to(torch.float16)
            pos[i, :L] = torch.arange(L, dtype=torch.long)
            seg[i, :sl] = 0
            seg[i, sl:L] = 1

        ids = ids.to(device, non_blocking=True)
        dfeats = dfeats.to(device, non_blocking=True)
        cfeats = cfeats.to(device, non_blocking=True)
        pos = pos.to(device, non_blocking=True)
        attn_mask = build_pure_bidirectional_mask(seg.to(device, non_blocking=True))

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(ids, dfeats, cfeats, pos, attn_mask)
        else:
            logits = model(ids, dfeats, cfeats, pos, attn_mask)

        for i, (rid, p_i, _, _, _, _, _, last_abs) in enumerate(chunk):
            slot_lp = F.log_softmax(logits[i, last_abs:last_abs + N_SLOTS].float(), dim=-1).cpu().numpy()
            per_rid_perms[rid][p_i] = ctc_prefix_beam_search(slot_lp, beam_size=16, top_sym=8)

    return per_rid_perms

def aggregate_tta(per_rid_perms, items, top_k=16):
    rows = []
    hit1 = hit2 = total = fb_cnt = 0
    for rid, _, _, tgt in items:
        perms = per_rid_perms[rid]
        n_valid = 0
        prob_sum = defaultdict(float)
        for b_list in perms:
            if not b_list: continue
            n_valid += 1
            w_lps = defaultdict(list)
            for w, lp in b_list: w_lps[w].append(lp)
            for w, lps in w_lps.items():
                mx = max(lps)
                lp_tot = mx + math.log(sum(math.exp(x - mx) for x in lps))
                prob_sum[w] += math.exp(min(0.0, lp_tot))
        denom = float(max(1, n_valid))
        ranked = sorted(((w, p / denom) for w, p in prob_sum.items()), key=lambda x: -x[1])
        if not ranked:
            ranked = [("a", 0.5), ("e", 0.1)]; fb_cnt += 1
        elif len(ranked) == 1:
            fb_cnt += 1
            alt = ranked[0][0] + "a" if len(ranked[0][0]) < 18 else ranked[0][0][:-1]
            ranked.append((alt if alt else "a", 1e-6))
        p1, p2 = ranked[0][0], ranked[1][0]
        if tgt:
            total += 1
            if p1 == tgt: hit1 += 1
            if p1 == tgt or p2 == tgt: hit2 += 1
        cands = [[w, round(math.log(max(p, 1e-12)), 5)] for w, p in ranked[:top_k]]
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps(cands)})
    return pd.DataFrame(rows), hit1 / max(1, total), hit2 / max(1, total), fb_cnt / max(1, len(items))

def parallel_tta_eval(models, items, n_tta=12, batch_size=32, amp_dtype=torch.float16):
    if len(models) == 1:
        return run_rich_ctc_tta_worker(models[0], items, n_tta=n_tta, batch_size=batch_size, amp_dtype=amp_dtype, device="cuda:0")
    mid = len(items) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_rich_ctc_tta_worker, models[0], items[:mid], n_tta, batch_size, amp_dtype, "cuda:0")
        f1 = ex.submit(run_rich_ctc_tta_worker, models[1], items[mid:], n_tta, batch_size, amp_dtype, "cuda:1")
        r0, r1 = f0.result(), f1.result()
    r0.update(r1)
    return r0

def compute_batch_ctc_loss(logits, span_b, span_s, flat_tgts, tgt_lens, span_w):
    N = span_b.size(0)
    if N == 0:
        return logits.sum() * 0.0
    device = logits.device
    offsets = torch.arange(N_SLOTS, device=device).unsqueeze(0)
    pos_idx = span_s.unsqueeze(1) + offsets
    b_idx = span_b.unsqueeze(1).expand(N, N_SLOTS)
    word_logits = logits[b_idx, pos_idx]
    log_probs = F.log_softmax(word_logits.float(), dim=-1).transpose(0, 1)
    in_lens = torch.full((N,), N_SLOTS, dtype=torch.long, device=device)
    per_word = F.ctc_loss(log_probs, flat_tgts, in_lens, tgt_lens, blank=BLANK_CLS, reduction="none", zero_infinity=True)
    denom = (span_w * tgt_lens.float()).sum().clamp_min(1.0)
    return (per_word * span_w).sum() / denom

def main():
    seed_everything(TRAIN_SEED)
    t0 = time.time()
    data_dir = find_data_dir()
    n_gpus = torch.cuda.device_count()
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16
    use_scaler = (amp_dtype == torch.float16)

    micro_bs = CFG["batch_size"] if n_gpus >= 2 else 8
    grad_accum = CFG["grad_accum"] if n_gpus >= 2 else 8
    print(f"ENC-05 SC-CTC+mod67 Rich-EDA Pure CTC Encoder 12L d512 (ZERO DECODER) | data={data_dir} | n_gpus={n_gpus} | AMP={amp_dtype} | bs={micro_bs}x{grad_accum}=64 | seed={TRAIN_SEED}", flush=True)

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

    train_ds = RichEDACTCEncoderDataset(train_task_data, max_seq_len=CFG["max_seq_len"])
    batch_sampler = LengthBucketBatchSampler(train_ds.est_lens, batch_size=micro_bs, mega_mult=32)
    train_dl = DataLoader(
        train_ds, batch_sampler=batch_sampler,
        collate_fn=collate_rich_ctc_train, num_workers=CFG["num_workers"], pin_memory=True,
    )

    base_model = RichEDAPureCTCEncoder(
        vocab_size=VOCAB_SIZE, out_classes=OUT_CLASSES,
        d_model=CFG["d_model"], n_heads=CFG["n_heads"], d_ff=CFG["d_ff"],
        n_layers=CFG["n_layers"], dropout=CFG["dropout"], max_len=CFG["max_seq_len"] + 256,
    ).cuda()
    print(f"Rich-EDA Pure CTC Encoder params: {sum(p.numel() for p in base_model.parameters())/1e6:.2f}M", flush=True)

    decay_params, no_decay_params = [], []
    for n, p in base_model.named_parameters():
        if not p.requires_grad: continue
        if p.dim() >= 2 and "embed" not in n:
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
    best_ckpt = "enc05_best.pt"
    last_ckpt = "enc05_last.pt"
    enc04_init_ckpt = "enc04_best.pt"
    start_epoch = 1
    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.shadow = {k: v.to(next(base_model.parameters()).device) for k, v in ck["ema"].items()}
        if "opt" in ck:
            optimizer.load_state_dict(ck["opt"])
        if "sched" in ck:
            scheduler.load_state_dict(ck["sched"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck.get("best_score", -1.0))
        print(f"Auto-resumed ENC-05 SC-CTC+mod67 from {last_ckpt} epoch {ck['epoch']} (best={best_score:.5f})!", flush=True)
    elif os.path.exists(best_ckpt):
        st = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(st)
        ema.shadow = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        print(f"Resumed ENC-05 SC-CTC+mod67 weights from {best_ckpt}!", flush=True)
    elif os.path.exists(enc04_init_ckpt):
        # Zero-Init ControlNet-style exact transfer from ENC-04 (341-d) -> ENC-05 (437-d + InterCTC)
        st04 = torch.load(enc04_init_ckpt, map_location="cpu", weights_only=False)
        if isinstance(st04, dict) and "model" in st04:
            st04 = st04.get("ema", st04["model"])
        st05 = base_model.state_dict()
        loaded = 0
        for k, v in st04.items():
            if k in st05 and st05[k].shape == v.shape:
                st05[k] = v.to(st05[k].dtype)
                loaded += 1
        # Exact column-aligned copy for cont_proj.0.weight: [d_model, 341] -> [d_model, 437]
        old_w = st04["cont_proj.0.weight"].to(st05["cont_proj.0.weight"].dtype)
        new_w = torch.zeros_like(st05["cont_proj.0.weight"])
        for c_k in range(N_COUNTERS):
            new_w[:, 14 * c_k : 14 * c_k + 10] = old_w[:, 10 * c_k : 10 * c_k + 10]
        new_w[:, 336:437] = old_w[:, 240:341]
        st05["cont_proj.0.weight"] = new_w
        # Zero-init Self-Conditioned InterCTC residual projection -> mathematically identical to ENC-04 at step 0!
        st05["sc_proj.weight"] = torch.zeros_like(st05["sc_proj.weight"])
        base_model.load_state_dict(st05)
        ema.shadow = {k: v.detach().clone().to(next(base_model.parameters()).device) for k, v in base_model.state_dict().items()}
        torch.save(base_model.state_dict(), best_ckpt)
        print(f"ZERO-INIT WARM-STARTED ENC-05 from {enc04_init_ckpt} ({loaded} exact tensors + 341->437 aligned cont_proj + zero sc_proj)!", flush=True)
    val_unseen_fast = val_unseen[:600]
    val_seen_fast = val_seen[:200]

    for epoch in range(start_epoch, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (ids, dfeats, cfeats, pos, attn_mask, span_b, span_s, flat_tgts, tgt_lens, span_w) in enumerate(train_dl, 1):
            ids = ids.cuda(non_blocking=True)
            dfeats = dfeats.cuda(non_blocking=True)
            cfeats = cfeats.cuda(non_blocking=True)
            pos = pos.cuda(non_blocking=True)
            attn_mask = attn_mask.cuda(non_blocking=True)
            span_b = span_b.cuda(non_blocking=True)
            span_s = span_s.cuda(non_blocking=True)
            flat_tgts = flat_tgts.cuda(non_blocking=True)
            tgt_lens = tgt_lens.cuda(non_blocking=True)
            span_w = span_w.cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, inter_list = model(ids, dfeats, cfeats, pos, attn_mask)
            loss = compute_batch_ctc_loss(logits, span_b, span_s, flat_tgts, tgt_lens, span_w)
            if inter_list:
                inter_l = sum(compute_batch_ctc_loss(il, span_b, span_s, flat_tgts, tgt_lens, span_w) for il in inter_list) / len(inter_list)
                loss = 0.7 * loss + 0.3 * inter_l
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
            if step_i % 500 == 0:
                print(f"  [Ep {epoch:02d} step {step_i}/{len(train_dl)}] loss={loss_sum/n_steps:.4f} | elap={time.time()-ep_t0:.0f}s", flush=True)

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] ctc_loss={loss_sum/max(1,n_steps):.4f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            ema.apply_to(ema_eval_model)
            ema_eval_model.eval()
            u_raw = run_rich_ctc_tta_worker(ema_eval_model, val_unseen_fast, n_tta=2, batch_size=32, amp_dtype=amp_dtype, device="cuda:0")
            s_raw = run_rich_ctc_tta_worker(ema_eval_model, val_seen_fast, n_tta=2, batch_size=24, amp_dtype=amp_dtype, device="cuda:0")
            _, u1, u2, fbu = aggregate_tta(u_raw, val_unseen_fast)
            _, s1, s2, _ = aggregate_tta(s_raw, val_seen_fast)
            tw = W_UNSEEN_T * u2 + W_SEEN_TR * s2
            print(f"  >> EMA FastVal(2x): TW-Acc@2={tw:.5f} | UnseenT(600)={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(200)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_eval_model.state_dict(), best_ckpt)
                print(f"  >> Saved new best EMA checkpoint ({best_score:.5f})", flush=True)

        # Save resumable last_ckpt EVERY epoch (~3s) so disconnects never lose >1 epoch!
        torch.save({
            "epoch": epoch,
            "model": base_model.state_dict(),
            "ema": ema.shadow,
            "opt": optimizer.state_dict(),
            "sched": scheduler.state_dict(),
            "best_score": best_score,
        }, last_ckpt)

        if elapsed_min >= CFG["max_train_minutes"]:
            print(f"Reached time budget ({elapsed_min:.1f}m). Stopping training.", flush=True)
            break

    del model, base_model, ema_eval_model, optimizer, scheduler, ema
    torch.cuda.empty_cache()

    state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    eval_models = []
    for g in range(min(2, n_gpus)):
        m = RichEDAPureCTCEncoder(
            vocab_size=VOCAB_SIZE, out_classes=OUT_CLASSES,
            d_model=CFG["d_model"], n_heads=CFG["n_heads"], d_ff=CFG["d_ff"],
            n_layers=CFG["n_layers"], dropout=0.0, max_len=CFG["max_seq_len"] + 256,
        )
        m.load_state_dict(state)
        m.to(f"cuda:{g}").eval()
        eval_models.append(m)

    print(f"[PRIORITY 1] Running FULL Test ENC-05 SC-CTC+mod67 FIRST (M={CFG['n_tta']} TTA, bs=16, Top-16)...", flush=True)
    test_raw = parallel_tta_eval(eval_models, test_items, n_tta=CFG["n_tta"], batch_size=16, amp_dtype=amp_dtype)
    test_df_out, _, _, fbt = aggregate_tta(test_raw, test_items, top_k=16)
    test_df_out.to_csv("enc05_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("enc05_test_sub.csv", index=False)
    md5 = hashlib.md5(open("enc05_test_sub.csv", "rb").read()).hexdigest()
    print(f"Saved enc05_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | "
          f"fallback={100*fbt:.2f}% | MD5={md5}", flush=True)

    print(f"[PRIORITY 2] Running FULL OOF ENC-05 SC-CTC+mod67 (M={CFG['oof_tta']} TTA, bs=16, Top-16)...", flush=True)
    oof_raw_u = parallel_tta_eval(eval_models, val_unseen, n_tta=CFG["oof_tta"], batch_size=16, amp_dtype=amp_dtype)
    oof_raw_s = parallel_tta_eval(eval_models, val_seen, n_tta=CFG["oof_tta"], batch_size=16, amp_dtype=amp_dtype)
    df_u, u1, u2, fbu = aggregate_tta(oof_raw_u, val_unseen, top_k=16)
    df_s, s1, s2, fbs = aggregate_tta(oof_raw_s, val_seen, top_k=16)
    tw2 = W_UNSEEN_T * u2 + W_SEEN_TR * s2
    tw1 = W_UNSEEN_T * u1 + W_SEEN_TR * s1
    pd.concat([df_u, df_s], ignore_index=True).to_csv("enc05_val_oof.csv", index=False)

    print("\n=== FINAL ENC-05 SC-CTC+mod67 RICH-EDA PURE CTC ENCODER FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)

if __name__ == "__main__":
    main()
