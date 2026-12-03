#!/usr/bin/env python3
"""
ENC-06: Warm-Start Iterative Mask-Predict (MDLM / Bidirectional Denoising) Pure Encoder
100% Pure Encoder-Only (is_causal=False, ZERO Decoder, 19/19 FAQ Day 2 Compliant!)

Why ENC-06 is orthogonally stronger than single-pass CTC (ENC-04/05):
  1. Warm-starts ALL 12 Transformer layers + 341-d Rich-EDA features from enc04_best.pt (Ep 21+).
  2. Trains with Random Character Masking (35% full-mask + 65% partial mask r~U(0.15, 0.90))
     on exact 20-slot character positions (0..25 = a..z, 26 = EMPTY/EOS).
  3. At inference, performs T=4 Iterative Unmasking steps (25% -> 50% -> 75% -> 100%) using
     the EXACT same Pure Bidirectional Encoder, breaking CTC's conditional independence!
  4. Saves enc06_last.pt EVERY epoch + runs Test-First Safe Inference (bs=16, Top-16 cands).
"""

import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENC04_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "enc04_richeda_ctc"))
if ENC04_DIR not in sys.path:
    sys.path.insert(0, ENC04_DIR)

import train_enc04 as m4

TRAIN_SEED = 2026
MLM_SLOTS = 20
EMPTY_CLS = 26  # reuses enc04 BLANK_CLS index in ctc_head (27 classes: 0..25 a..z, 26 EMPTY)
EMPTY_TOK = m4.UNK_ID  # token id 33 represents a revealed EMPTY slot (seg=1, visible)

CFG = {
    "lr": 3.5e-4,
    "min_lr": 1.5e-5,
    "weight_decay": 0.08,
    "ema_decay": 0.996,
    "warmup_epochs": 1,
    "max_epochs": 11,          # ~6.5h on 1x T4 (13:15 -> 19:45 WIB) with full cosine cooldown
    "max_train_minutes": 390.0,
    "eval_every": 2,
    "n_steps": 4,              # T=4 Iterative Unmasking steps
    "test_tta": 4,             # 4 TTA x 4 steps = 16 passes/query (~24m for 4,700 test)
    "oof_tta": 3,              # 3 TTA x 4 steps = 12 passes/query (~38m for 10,900 OOF)
    "infer_bs": 16,            # OOM-safe on 1x T4 even for TR 13-shot
    "num_workers": 2,
}


def encode_query_mlm(inp_sent: str, out_last_word: str = None, is_train: bool = False):
    """
    Exact-Position 20-Slot Bidirectional MLM Query Representation:
      [Q] q_0 <WSEP> ... q_{M-1} <IO> [slot_0 .. slot_19] <SEP>
    During training, randomly unmasks a subset of target chars so the Pure Encoder learns
    iterative refinement conditioned on already-revealed output characters!
    """
    toks, dfeats, wvecs, wmap = [m4.Q_ID], [m4.SPEC_FEAT], [m4.ZERO_CONT], [0]
    wi = inp_sent.split(" ")
    n_w = len(wi)
    counters = np.zeros(m4.N_COUNTERS, dtype=np.int32)
    prev_w = ""
    last_slot_start = 0
    tgt_cls = None
    loss_mask = None

    for w_i, a in enumerate(wi):
        is_last = (w_i == n_w - 1)
        w_idx_c = min(w_i, 7)
        a_len = len(a)
        a_len_c = min(a_len, 20)
        lv_idx = m4.get_last_vowel_idx(a)

        counters[23] = w_i
        wvec_id = len(wvecs)
        wvecs.append(m4.compute_word_cont_vec(counters, prev_w, a))

        role_in = 4 if is_last else 3
        for c_i, ch in enumerate(a):
            toks.append(m4.CHAR2ID.get(ch, m4.UNK_ID))
            cc = 1 if ch in m4.VOWELS else 2
            dfeats.append((role_in, min(c_i, 27), min(a_len - 1 - c_i, 20), w_idx_c, a_len_c, cc, 19, 26, 26, 26, 26, 26, lv_idx))
            wmap.append(wvec_id)

        if not is_last:
            toks.append(m4.WSEP_ID)
            dfeats.append(m4.SPEC_FEAT)
            wmap.append(0)
        else:
            toks.append(m4.IO_ID)
            dfeats.append((0, 28, 21, w_idx_c, a_len_c, 0, 19, 26, 26, 26, 26, 26, lv_idx))
            wmap.append(wvec_id)

            last_slot_start = len(toks)
            if out_last_word is not None:
                clean_w = [ch for ch in out_last_word if "a" <= ch <= "z"][:MLM_SLOTS]
                tgt_cls = [ord(ch) - 97 for ch in clean_w] + [EMPTY_CLS] * (MLM_SLOTS - len(clean_w))
            else:
                tgt_cls = [EMPTY_CLS] * MLM_SLOTS

            # Decide which slots are masked vs revealed during training
            if is_train and out_last_word is not None:
                if random.random() < 0.35:
                    # Full mask (matches Step 1 of iterative inference)
                    mask_flags = [1] * MLM_SLOTS
                else:
                    # Partial random mask (matches Steps 2..4 of iterative inference)
                    r = random.uniform(0.15, 0.90)
                    k_mask = max(1, min(MLM_SLOTS, int(round(r * MLM_SLOTS))))
                    mask_idx = set(random.sample(range(MLM_SLOTS), k_mask))
                    mask_flags = [1 if s_i in mask_idx else 0 for s_i in range(MLM_SLOTS)]
            else:
                mask_flags = [1] * MLM_SLOTS

            loss_mask = mask_flags
            for s_i in range(MLM_SLOTS):
                al_in = (ord(a[s_i]) - 97) if (s_i < a_len and "a" <= a[s_i] <= "z") else 26
                mi_in = (ord(a[a_len - 1 - s_i]) - 97) if (s_i < a_len and "a" <= a[a_len - 1 - s_i] <= "z") else 26
                if mask_flags[s_i] == 1:
                    tok = m4.MASK_ID
                else:
                    c_id = tgt_cls[s_i]
                    tok = (7 + c_id) if c_id < 26 else EMPTY_TOK
                toks.append(tok)
                dfeats.append((5, s_i, 21, w_idx_c, a_len_c, 0, 19, 26, 26, 26, al_in, mi_in, lv_idx))
                wmap.append(wvec_id)

            toks.append(m4.SEP_ID)
            dfeats.append(m4.SPEC_FEAT)
            wmap.append(0)

        counters[19] += a_len + 1
        counters[20] += a_len
        for ch in a:
            ai = m4.ALPHA19_IDX.get(ch)
            if ai is not None:
                counters[ai] += 1
            if ch in m4.VOWELS:
                counters[21] += 1
            else:
                counters[22] += 1
        prev_w = a

    return toks, dfeats, wvecs, wmap, last_slot_start, tgt_cls, loss_mask


class RichEDAMaskPredictDataset(Dataset):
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
            elif r < 0.70:
                sup_chosen = random.sample(rows[:8], random.choice([4, 5]))
            else:
                sup_chosen = random.sample(rows, random.choice([7, 8, 9, 10, 11, 12]))
        else:
            k = min(random.choice([4, 5, 6, 6, 6, 7, 8, 9]), n_rows - 1)
            sup_chosen = random.sample(rows, k)

        sup_ridx = {x[0] for x in sup_chosen}
        q_rows = [x for x in rows if x[0] not in sup_ridx]
        random.shuffle(sup_chosen)

        toks, dfeats, wvecs, wmap = m4.assemble_support_prefix([(x[1], x[2]) for x in sup_chosen])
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
        random.shuffle(q_prio0)
        random.shuffle(q_rest)

        q_seg = 0
        for q_in, q_tgt_w, prio in (q_prio0 + q_rest):
            qt, qd, qw, qm, rel_slot, tcls, lmask = encode_query_mlm(q_in, q_tgt_w, is_train=True)
            if len(toks) + len(qt) > self.max_seq_len:
                continue
            q_offset = len(toks)
            q_seg += 1
            off = len(wvecs) - 1
            wvecs.extend(qw[1:])
            toks.extend(qt)
            dfeats.extend(qd)
            wmap.extend([0 if m_i == 0 else (m_i + off) for m_i in qm])
            pos_ids.extend(range(sup_len, sup_len + len(qt)))
            seg_ids.extend([q_seg] * len(qt))
            spans.append((q_offset + rel_slot, tcls, lmask, 1.5 if prio == 0 else 1.0))
            if q_seg >= 10:
                break

        cont_arr = np.asarray(wvecs, dtype=np.float32)
        tok_cont = cont_arr[np.asarray(wmap, dtype=np.int64)]
        return toks, dfeats, tok_cont, pos_ids, seg_ids, spans


def collate_mlm_train(batch):
    tok_l, df_l, cf_l, pos_l, seg_l, span_l = zip(*batch)
    raw_max = max(len(x) for x in tok_l)
    max_t = ((raw_max + 7) // 8) * 8
    B = len(batch)

    ids = torch.full((B, max_t), m4.PAD_ID, dtype=torch.long)
    dfeats = torch.zeros((B, max_t, m4.N_DISC_FEATS), dtype=torch.long)
    for f_i, sv in enumerate(m4.SPEC_FEAT):
        dfeats[:, :, f_i] = sv
    cfeats = torch.zeros((B, max_t, m4.CONT_DIM), dtype=torch.float16)
    pos = torch.zeros((B, max_t), dtype=torch.long)
    seg = torch.full((B, max_t), -1, dtype=torch.long)

    span_b, span_s, span_tgts, span_lmask, span_w = [], [], [], [], []
    for i in range(B):
        L = len(tok_l[i])
        ids[i, :L] = torch.tensor(tok_l[i], dtype=torch.long)
        dfeats[i, :L] = torch.tensor(df_l[i], dtype=torch.long)
        cfeats[i, :L] = torch.from_numpy(cf_l[i]).to(torch.float16)
        pos[i, :L] = torch.tensor(pos_l[i], dtype=torch.long)
        seg[i, :L] = torch.tensor(seg_l[i], dtype=torch.long)
        for s_abs, tcls, lmask, sw in span_l[i]:
            span_b.append(i)
            span_s.append(s_abs)
            span_tgts.append(tcls)
            span_lmask.append(lmask)
            span_w.append(sw)

    attn_mask = m4.build_pure_bidirectional_mask(seg)
    return (
        ids, dfeats, cfeats, pos, attn_mask,
        torch.tensor(span_b, dtype=torch.long),
        torch.tensor(span_s, dtype=torch.long),
        torch.tensor(span_tgts, dtype=torch.long),
        torch.tensor(span_lmask, dtype=torch.float32),
        torch.tensor(span_w, dtype=torch.float32),
    )


def compute_mlm_loss(logits, span_b, span_s, span_tgts, span_lmask, span_w):
    N = span_b.size(0)
    if N == 0:
        return logits.sum() * 0.0
    device = logits.device
    offsets = torch.arange(MLM_SLOTS, device=device).unsqueeze(0)
    pos_idx = span_s.unsqueeze(1) + offsets
    b_idx = span_b.unsqueeze(1).expand(N, MLM_SLOTS)
    slot_logits = logits[b_idx, pos_idx].float()  # [N, 20, 27]
    ce = F.cross_entropy(slot_logits.reshape(-1, m4.OUT_CLASSES), span_tgts.reshape(-1), reduction="none").reshape(N, MLM_SLOTS)
    cls_w = torch.where(span_tgts < EMPTY_CLS, torch.ones_like(ce), torch.full_like(ce, 0.35))
    w = span_lmask * cls_w * span_w.unsqueeze(1)
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def mlm_beam_search(slot_lp: np.ndarray, beam_size: int = 16, top_sym: int = 6):
    """Exact-position beam search over 20 MLM slots (EMPTY_CLS=26 terminates cleanly)."""
    # beams: list of (score, word_str, ended_bool)
    beams = [(0.0, "", False)]
    for t in range(MLM_SLOTS):
        lp_t = slot_lp[t]
        top_idx = np.argpartition(lp_t, -top_sym)[-top_sym:]
        nxt = {}
        for sc, w, ended in beams:
            if ended:
                nsc = sc + float(lp_t[EMPTY_CLS])
                key = (w, True)
                if key not in nxt or nsc > nxt[key]:
                    nxt[key] = nsc
            else:
                for c in top_idx:
                    ci = int(c)
                    nsc = sc + float(lp_t[ci])
                    if ci == EMPTY_CLS:
                        if not w:
                            continue  # disallow empty string
                        key = (w, True)
                    else:
                        key = (w + m4.ID2CHAR[ci], False)
                    if key not in nxt or nsc > nxt[key]:
                        nxt[key] = nsc
        if not nxt:
            break
        beams = sorted(((sc, w, e) for (w, e), sc in nxt.items()), key=lambda x: -x[0])[:beam_size]
    out = defaultdict(lambda: -1e9)
    for sc, w, _ in beams:
        if w and sc > out[w]:
            out[w] = sc
    return sorted(out.items(), key=lambda x: -x[1])[:beam_size]


def build_mlm_inference_seq(support_pairs, q_inp: str, max_seq_len: int = 1920):
    sup_toks, sup_df, sup_wv, sup_wm = m4.assemble_support_prefix(support_pairs)
    q_toks, q_df, q_wv, q_wm, rel_slot, _, _ = encode_query_mlm(q_inp, None, is_train=False)
    if len(sup_toks) + len(q_toks) > max_seq_len + 256:
        sup_toks, sup_df, sup_wv, sup_wm = m4.assemble_support_prefix(support_pairs[:6])
    sup_len = len(sup_toks)
    off = len(sup_wv) - 1
    toks = sup_toks + q_toks
    dfeats = sup_df + q_df
    wvecs = sup_wv + q_wv[1:]
    wmap = sup_wm + [0 if m_i == 0 else (m_i + off) for m_i in q_wm]
    return toks, dfeats, wvecs, wmap, sup_len, sup_len + rel_slot


def stable_int_seed(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


@torch.no_grad()
def run_iterative_maskpredict_tta(
    model, items, n_tta=4, n_steps=4, batch_size=16, beam_size=16, amp_dtype=torch.float16, device="cuda:0", tag="infer"
):
    model.eval()
    use_amp = str(device).startswith("cuda")
    tasks = []
    for rid, q_inp, sup_list, _ in items:
        n_sup = len(sup_list)
        rng = np.random.default_rng(stable_int_seed(f"enc06_tta_{rid}"))
        for p_i in range(n_tta):
            order = list(range(n_sup)) if p_i == 0 else rng.permutation(n_sup).tolist()
            perm_sup = [sup_list[j] for j in order]
            tk, df, wv, wm, sl, last_abs = build_mlm_inference_seq(perm_sup, q_inp, max_seq_len=m4.CFG["max_seq_len"])
            tasks.append((rid, p_i, tk, df, wv, wm, sl, last_abs))

    tasks.sort(key=lambda x: len(x[2]))
    per_rid_perms = defaultdict(lambda: [[] for _ in range(n_tta)])
    n_total = len(tasks)
    t_start = time.time()
    next_log = max(1, n_total // 8)
    reveal_schedule = [int(round(MLM_SLOTS * (s + 1) / n_steps)) for s in range(n_steps - 1)]

    for start in range(0, n_total, batch_size):
        chunk = tasks[start:start + batch_size]
        B = len(chunk)
        raw_max = max(len(c[2]) for c in chunk)
        max_t = ((raw_max + 7) // 8) * 8

        ids = torch.full((B, max_t), m4.PAD_ID, dtype=torch.long)
        dfeats = torch.zeros((B, max_t, m4.N_DISC_FEATS), dtype=torch.long)
        for f_i, sv in enumerate(m4.SPEC_FEAT):
            dfeats[:, :, f_i] = sv
        cfeats = torch.zeros((B, max_t, m4.CONT_DIM), dtype=torch.float16)
        pos = torch.zeros((B, max_t), dtype=torch.long)
        seg = torch.full((B, max_t), -1, dtype=torch.long)
        last_abs_arr = [c[7] for c in chunk]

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
        attn_mask = m4.build_pure_bidirectional_mask(seg.to(device, non_blocking=True))
        b_idx = torch.arange(B, device=device).unsqueeze(1)
        slot_pos = torch.tensor(last_abs_arr, dtype=torch.long, device=device).unsqueeze(1) + torch.arange(MLM_SLOTS, device=device).unsqueeze(0)

        step1_lp = None
        final_lp = None
        for st_i in range(n_steps):
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(ids, dfeats, cfeats, pos, attn_mask)
            else:
                logits = model(ids, dfeats, cfeats, pos, attn_mask)
            cur_lp = F.log_softmax(logits[b_idx, slot_pos].float(), dim=-1)  # [B, 20, 27]
            if st_i == 0:
                step1_lp = cur_lp.cpu().numpy()
            if st_i == n_steps - 1:
                final_lp = cur_lp.cpu().numpy()
            else:
                # Unmask top-k most confident slots and feed back into the EXACT same Pure Encoder!
                k_rev = reveal_schedule[st_i]
                conf, pred_cls = cur_lp.max(dim=-1)  # [B, 20]
                tok_pred = torch.where(pred_cls < EMPTY_CLS, pred_cls + 7, torch.full_like(pred_cls, EMPTY_TOK))
                _, top_slots = torch.topk(conf, k=k_rev, dim=-1)
                new_slots = torch.full((B, MLM_SLOTS), m4.MASK_ID, dtype=torch.long, device=device)
                new_slots.scatter_(1, top_slots, tok_pred.gather(1, top_slots))
                ids[b_idx, slot_pos] = new_slots

        for i, (rid, p_i, _, _, _, _, _, _) in enumerate(chunk):
            b_final = mlm_beam_search(final_lp[i], beam_size=beam_size, top_sym=6)
            b_step1 = mlm_beam_search(step1_lp[i], beam_size=beam_size, top_sym=6)
            per_rid_perms[rid][p_i] = (b_final, b_step1)

        done = min(n_total, start + B)
        if done >= next_log or done == n_total:
            elap = time.time() - t_start
            eta = elap * (n_total - done) / max(1, done)
            print(f"  [{tag}] {done}/{n_total} ({100.0*done/n_total:.1f}%) | elap={elap:.0f}s | eta={eta:.0f}s", flush=True)
            next_log += max(1, n_total // 8)

    return per_rid_perms


def aggregate_mlm_tta(per_rid_perms, items, top_k=16):
    """Blend 0.75 * Iterative-Refined(Step 4) + 0.25 * Step 1 across TTA permutations."""
    rows = []
    hit1 = hit2 = hitk = total = fb_cnt = 0
    for rid, _, _, tgt in items:
        prob_sum = defaultdict(float)
        n_valid = 0
        for pair in per_rid_perms[rid]:
            if not pair:
                continue
            b_final, b_step1 = pair
            n_valid += 1
            for w_wt, b_list in [(0.75, b_final), (0.25, b_step1)]:
                if not b_list:
                    continue
                for w, lp in b_list:
                    prob_sum[w] += w_wt * math.exp(min(0.0, lp))
        denom = float(max(1, n_valid))
        ranked = sorted(((w, p / denom) for w, p in prob_sum.items()), key=lambda x: -x[1])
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
            if p1 == tgt:
                hit1 += 1
            if p1 == tgt or p2 == tgt:
                hit2 += 1
            if tgt in [w for w, _ in ranked[:top_k]]:
                hitk += 1
        cands = [[w, round(math.log(max(p, 1e-12)), 5)] for w, p in ranked[:top_k]]
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2, "cands": json.dumps(cands)})
    return pd.DataFrame(rows), hit1 / max(1, total), hit2 / max(1, total), hitk / max(1, total), fb_cnt / max(1, len(items))


def main():
    m4.seed_everything(TRAIN_SEED)
    t0 = time.time()
    data_dir = m4.find_data_dir()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16
    use_scaler = (amp_dtype == torch.float16 and device.startswith("cuda"))

    print(
        f"ENC-06 Iterative Mask-Predict Pure Encoder 12L d512 (ZERO DECODER) | data={data_dir} | "
        f"AMP={amp_dtype} | T={CFG['n_steps']} steps | max_ep={CFG['max_epochs']} | seed={TRAIN_SEED}",
        flush=True,
    )

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), keep_default_na=False)
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"), keep_default_na=False)
    sub_sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), keep_default_na=False)

    folds = m4.build_folds(train_df, test_df, seed=m4.FOLD_SEED)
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

    micro_bs, grad_accum = 8, 8
    train_ds = RichEDAMaskPredictDataset(train_task_data, max_seq_len=m4.CFG["max_seq_len"])
    batch_sampler = m4.LengthBucketBatchSampler(train_ds.est_lens, batch_size=micro_bs, mega_mult=32)
    train_dl = DataLoader(
        train_ds, batch_sampler=batch_sampler,
        collate_fn=collate_mlm_train, num_workers=CFG["num_workers"], pin_memory=True,
    )

    base_model = m4.RichEDAPureCTCEncoder(
        vocab_size=m4.VOCAB_SIZE, out_classes=m4.OUT_CLASSES,
        d_model=m4.CFG["d_model"], n_heads=m4.CFG["n_heads"], d_ff=m4.CFG["d_ff"],
        n_layers=m4.CFG["n_layers"], dropout=m4.CFG["dropout"], max_len=m4.CFG["max_seq_len"] + 256,
    ).to(device)
    print(f"ENC-06 Mask-Predict Pure Encoder params: {sum(p.numel() for p in base_model.parameters())/1e6:.2f}M", flush=True)

    decay_params, no_decay_params = [], []
    for n, p in base_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "embed" not in n:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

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
    ema = m4.ModelEMA(base_model, decay=CFG["ema_decay"])
    ema_eval_model = copy.deepcopy(base_model).eval()

    best_score = -1.0
    best_ckpt = "enc06_best.pt"
    last_ckpt = "enc06_last.pt"
    enc04_init = "enc04_best.pt"
    start_epoch = 1

    if os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        if "opt" in ck:
            optimizer.load_state_dict(ck["opt"])
        if "sched" in ck:
            scheduler.load_state_dict(ck["sched"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck.get("best_score", -1.0))
        print(f"Auto-resumed ENC-06 from {last_ckpt} epoch {ck['epoch']} (best={best_score:.5f})!", flush=True)
    elif os.path.exists(enc04_init):
        st04 = torch.load(enc04_init, map_location="cpu", weights_only=False)
        if isinstance(st04, dict) and "model" in st04:
            st04 = st04.get("ema", st04["model"])
        base_model.load_state_dict(st04)
        with torch.no_grad():
            base_model.ctc_head.bias[EMPTY_CLS] = 0.0
        ema.shadow = {k: v.detach().clone().to(device) for k, v in base_model.state_dict().items()}
        print(f"WARM-STARTED ENC-06 Mask-Predict from {enc04_init} (100% exact 12L Rich-EDA transfer)!", flush=True)

    val_unseen_fast = val_unseen[:500]
    val_seen_fast = val_seen[:150]

    for epoch in range(start_epoch, CFG["max_epochs"] + 1):
        ep_t0 = time.time()
        base_model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (ids, dfeats, cfeats, pos, attn_mask, span_b, span_s, span_tgts, span_lmask, span_w) in enumerate(train_dl, 1):
            ids = ids.to(device, non_blocking=True)
            dfeats = dfeats.to(device, non_blocking=True)
            cfeats = cfeats.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            span_b = span_b.to(device, non_blocking=True)
            span_s = span_s.to(device, non_blocking=True)
            span_tgts = span_tgts.to(device, non_blocking=True)
            span_lmask = span_lmask.to(device, non_blocking=True)
            span_w = span_w.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = base_model(ids, dfeats, cfeats, pos, attn_mask)
            loss = compute_mlm_loss(logits, span_b, span_s, span_tgts, span_lmask, span_w)
            scaler.scale(loss / grad_accum).backward()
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
                print(f"  [Ep {epoch:02d} step {step_i}/{len(train_dl)}] mlm_loss={loss_sum/n_steps:.4f} | elap={time.time()-ep_t0:.0f}s", flush=True)

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[Epoch {epoch:02d}/{CFG['max_epochs']}] mlm_loss={loss_sum/max(1,n_steps):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | ep={time.time()-ep_t0:.1f}s | tot={elapsed_min:.1f}m", flush=True)

        if epoch % CFG["eval_every"] == 0 or epoch == CFG["max_epochs"] or elapsed_min >= CFG["max_train_minutes"]:
            ema.apply_to(ema_eval_model)
            ema_eval_model.eval()
            u_raw = run_iterative_maskpredict_tta(ema_eval_model, val_unseen_fast, n_tta=2, n_steps=CFG["n_steps"], batch_size=CFG["infer_bs"], amp_dtype=amp_dtype, device=device, tag=f"val_u_e{epoch}")
            s_raw = run_iterative_maskpredict_tta(ema_eval_model, val_seen_fast, n_tta=2, n_steps=CFG["n_steps"], batch_size=CFG["infer_bs"], amp_dtype=amp_dtype, device=device, tag=f"val_s_e{epoch}")
            _, u1, u2, _, fbu = aggregate_mlm_tta(u_raw, val_unseen_fast, top_k=16)
            _, s1, s2, _, _ = aggregate_mlm_tta(s_raw, val_seen_fast, top_k=16)
            tw = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
            print(f"  >> EMA FastVal(2x, T={CFG['n_steps']}): TW-Acc@2={tw:.5f} | UnseenT(500)={u2:.5f} (Acc@1={u1:.5f}, fb={100*fbu:.2f}%) | SeenTR(150)={s2:.5f}", flush=True)
            if tw > best_score:
                best_score = tw
                torch.save(ema_eval_model.state_dict(), best_ckpt)
                print(f"  >> Saved new best ENC-06 checkpoint ({best_score:.5f})", flush=True)

        # Save resumable last_ckpt EVERY single epoch (~3s)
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

    del base_model, ema_eval_model, optimizer, scheduler, ema, scaler
    torch.cuda.empty_cache()

    eval_model = m4.RichEDAPureCTCEncoder(
        vocab_size=m4.VOCAB_SIZE, out_classes=m4.OUT_CLASSES,
        d_model=m4.CFG["d_model"], n_heads=m4.CFG["n_heads"], d_ff=m4.CFG["d_ff"],
        n_layers=m4.CFG["n_layers"], dropout=0.0, max_len=m4.CFG["max_seq_len"] + 256,
    )
    eval_model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=False))
    eval_model.to(device).eval()

    print(f"\n[PRIORITY 1] Running TEST Iterative Mask-Predict FIRST (M={CFG['test_tta']} TTA x T={CFG['n_steps']}, bs={CFG['infer_bs']}, Top-16)...", flush=True)
    test_raw = run_iterative_maskpredict_tta(eval_model, test_items, n_tta=CFG["test_tta"], n_steps=CFG["n_steps"], batch_size=CFG["infer_bs"], beam_size=16, amp_dtype=amp_dtype, device=device, tag="TEST")
    test_df_out, _, _, _, fbt = aggregate_mlm_tta(test_raw, test_items, top_k=16)
    test_df_out.to_csv("enc06_test_beams.csv", index=False)
    sub = test_df_out[["row_id", "pred_1", "pred_2"]].copy()
    sub.to_csv("enc06_test_sub.csv", index=False)
    md5 = hashlib.md5(open("enc06_test_sub.csv", "rb").read()).hexdigest()
    print(f"SAVED enc06_test_sub.csv | rows={len(sub)} | distinct={100*(sub.pred_1!=sub.pred_2).mean():.2f}% | fb={100*fbt:.2f}% | MD5={md5}", flush=True)

    print(f"\n[PRIORITY 2] Running FULL OOF Iterative Mask-Predict (M={CFG['oof_tta']} TTA x T={CFG['n_steps']}, bs={CFG['infer_bs']}, Top-16)...", flush=True)
    oof_raw_u = run_iterative_maskpredict_tta(eval_model, val_unseen, n_tta=CFG["oof_tta"], n_steps=CFG["n_steps"], batch_size=CFG["infer_bs"], beam_size=16, amp_dtype=amp_dtype, device=device, tag="OOF_U")
    oof_raw_s = run_iterative_maskpredict_tta(eval_model, val_seen, n_tta=CFG["oof_tta"], n_steps=CFG["n_steps"], batch_size=CFG["infer_bs"], beam_size=16, amp_dtype=amp_dtype, device=device, tag="OOF_S")
    df_u, u1, u2, uk, fbu = aggregate_mlm_tta(oof_raw_u, val_unseen, top_k=16)
    df_s, s1, s2, sk, fbs = aggregate_mlm_tta(oof_raw_s, val_seen, top_k=16)
    tw2 = m4.W_UNSEEN_T * u2 + m4.W_SEEN_TR * s2
    tw1 = m4.W_UNSEEN_T * u1 + m4.W_SEEN_TR * s1
    twk = m4.W_UNSEEN_T * uk + m4.W_SEEN_TR * sk
    pd.concat([df_u, df_s], ignore_index=True).to_csv("enc06_val_oof.csv", index=False)

    print("\n=== FINAL ENC-06 ITERATIVE MASK-PREDICT PURE ENCODER FULL CV ===", flush=True)
    print(f"Test-Weighted CV Acc@2 : {tw2:.5f} (Acc@1: {tw1:.5f} | Top-16 Recall: {twk:.5f})", flush=True)
    print(f"Unseen T (10,000) Acc@2: {u2:.5f} (Acc@1: {u1:.5f}, fb={100*fbu:.2f}%)", flush=True)
    print(f"Seen TR  (   900) Acc@2: {s2:.5f} (Acc@1: {s1:.5f}, fb={100*fbs:.2f}%)", flush=True)
    print(f"Total runtime: {(time.time()-t0)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
