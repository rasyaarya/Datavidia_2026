#!/usr/bin/env python3
"""
Shared EDA Feature Extractor (100% Legal per Datavidia 11.0 Task 3 FAQ #18).

Computes deterministic, zero-leakage per-token feature vectors (FEAT_DIM = 42)
strictly from raw strings for ALL data (train & test):
  - Role indicators (5 dims): sup_in, sup_out, q_in, target_slot, special_sep
  - Within-word positional & vowel features (4 dims)
  - Input-prefix modular state counters mod p for p in {2,3,4,5,6} (21 dims):
      word_idx, prefix_char_len, prefix_vowels, prefix_cons
  - Support-output aligned shift & length-diff features (12 dims):
      STRICTLY ZERO on query_in, target_slot, sup_in, and separators!

Also provides vocabulary & sequence builders for:
  - Scenario 2: Pure Encoder-Only (MDLM-BiEncoder, 20 fixed [MASK] slots)
  - Scenario 1: Non-Autoregressive (NAR-CMLM, Encoder + Parallel 20-slot NAR)
"""

import math
import numpy as np

# Vocabulary (35 tokens: 0..34)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2     # Also used as <END_OF_WORD> inside 20-slot target
SEP_ID = 3     # Sentence separator
IO_ID = 4      # Input -> Output separator
Q_ID = 5       # Query sentence marker
WSEP_ID = 6    # Word separator
# 7..32 = 'a'..'z'
UNK_ID = 33
MASK_ID = 34
VOCAB_SIZE = 35

SLOT_LEN = 20  # 100.00% of all output words in train.csv have len <= 20
FEAT_DIM = 42

VOWELS = frozenset("aeiou")
CHAR2ID = {" ": WSEP_ID}
ID2CHAR = {WSEP_ID: " "}
for _i, _ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    CHAR2ID[_ch] = 7 + _i
    ID2CHAR[7 + _i] = _ch

TWO_PI_OVER_26 = 2.0 * math.pi / 26.0
MOD_PRIMES = (2, 3, 4, 5, 6)


def encode_word(w: str):
    return [CHAR2ID.get(c, UNK_ID) for c in w]


def decode_slots(slot_ids):
    """Convert 20 slot token IDs to predicted word string (stops at EOS_ID or PAD_ID)."""
    out = []
    for idx in slot_ids:
        if idx in (EOS_ID, PAD_ID, SEP_ID, WSEP_ID):
            break
        if 7 <= idx <= 32:
            out.append(ID2CHAR[idx])
    return "".join(out).strip()


def encode_target_slots(word: str):
    """Encode target word into fixed SLOT_LEN=20 IDs padded with EOS_ID."""
    ids = encode_word(word)[:SLOT_LEN]
    if len(ids) < SLOT_LEN:
        ids = ids + [EOS_ID] * (SLOT_LEN - len(ids))
    return ids


def _prefix_mod_feats(word_idx: int, pref_chars: int, pref_vowels: int, pref_cons: int):
    """21 dims: word_idx/8 + mod p (p=2,3,4,5,6) for 4 prefix counters (input-only, zero leakage)."""
    out = [min(word_idx, 10) / 8.0]
    for val in (word_idx, pref_chars, pref_vowels, pref_cons):
        for p in MOD_PRIMES:
            out.append((val % p) / float(p))
    return out


def _special_feat(pref_feats):
    """42-dim feature vector for separator/special tokens."""
    f = [0.0] * FEAT_DIM
    f[4] = 1.0  # is_special_sep
    f[9:30] = pref_feats
    return f


def _input_char_feats(word: str, role_idx: int, pref_feats):
    """Build per-char 42-dim features for support_input (role_idx=0) or query_input (role_idx=2)."""
    L = len(word)
    inv_L = L / 20.0
    feats = []
    for j, ch in enumerate(word):
        f = [0.0] * FEAT_DIM
        f[role_idx] = 1.0
        f[5] = min(j, 19) / 20.0
        f[6] = min(L - 1 - j, 19) / 20.0
        f[7] = inv_L
        f[8] = 1.0 if ch in VOWELS else 0.0
        f[9:30] = pref_feats
        # f[30:42] strictly 0.0 (no target alignment info on input tokens!)
        feats.append(f)
    return feats


def _support_output_char_feats(in_word: str, out_word: str, pref_feats):
    """Build per-char 42-dim features for support_output (role_idx=1) with aligned char-shift (FAQ #18)."""
    Li = len(in_word)
    Lo = len(out_word)
    len_diff = max(-5, min(10, Lo - Li)) / 10.0
    same_len = 1.0 if Lo == Li else 0.0
    in_set = set(in_word)
    feats = []
    for j, ch in enumerate(out_word):
        f = [0.0] * FEAT_DIM
        f[1] = 1.0  # is_sup_out
        f[5] = min(j, 19) / 20.0
        f[6] = min(Lo - 1 - j, 19) / 20.0
        f[7] = Lo / 20.0
        f[8] = 1.0 if ch in VOWELS else 0.0
        f[9:30] = pref_feats

        # Support-only alignment & Caesar/Vigenere shift features (dims 30..41)
        f[30] = len_diff
        f[31] = same_len
        o_ord = ord(ch)
        if j < Li:
            i_fwd = in_word[j]
            sf = (o_ord - ord(i_fwd)) % 26
            f[32] = math.sin(sf * TWO_PI_OVER_26)
            f[33] = math.cos(sf * TWO_PI_OVER_26)
            f[38] = 1.0 if ch == i_fwd else 0.0

            i_rev = in_word[Li - 1 - j]
            sr = (o_ord - ord(i_rev)) % 26
            f[34] = math.sin(sr * TWO_PI_OVER_26)
            f[35] = math.cos(sr * TWO_PI_OVER_26)
            f[39] = 1.0 if ch == i_rev else 0.0

        end_idx = Li - Lo + j
        if 0 <= end_idx < Li:
            i_end = in_word[end_idx]
            se = (o_ord - ord(i_end)) % 26
            f[36] = math.sin(se * TWO_PI_OVER_26)
            f[37] = math.cos(se * TWO_PI_OVER_26)
            f[40] = 1.0 if ch == i_end else 0.0

        f[41] = 1.0 if ch in in_set else 0.0
        feats.append(f)
    return feats


def _target_slot_feats(in_last_word: str, pref_feats):
    """
    Build 20-slot 42-dim features for target prediction slots (role_idx=3).
    STRICTLY ZERO-LEAKAGE: uses ONLY in_last_word length/chars and input prefix counters!
    """
    Li = len(in_last_word)
    feats = []
    for j in range(SLOT_LEN):
        f = [0.0] * FEAT_DIM
        f[3] = 1.0  # is_target_slot
        f[5] = j / 20.0
        f[6] = 0.0  # unknown target length
        f[7] = Li / 20.0  # source last-word length hint (100% input-only)
        f[8] = 1.0 if (j < Li and in_last_word[j] in VOWELS) else 0.0
        f[9:30] = pref_feats
        # f[30:42] MUST remain strictly 0.0!
        feats.append(f)
    return feats


def build_support_tokens_and_feats(support_pairs):
    """Encode Word-Interleaved support pairs into (toks, feats)."""
    zero_pref = _prefix_mod_feats(0, 0, 0, 0)
    toks = [BOS_ID]
    feats = [_special_feat(zero_pref)]

    for sin, sout in support_pairs:
        wi = sin.split(" ")
        wo = sout.split(" ")
        pref_chars = 0
        pref_vowels = 0
        pref_cons = 0
        n = len(wi)
        for idx, (a, b) in enumerate(zip(wi, wo)):
            pf = _prefix_mod_feats(idx, pref_chars, pref_vowels, pref_cons)
            in_t = encode_word(a)
            out_t = encode_word(b)
            toks.extend(in_t)
            feats.extend(_input_char_feats(a, 0, pf))

            toks.append(IO_ID)
            feats.append(_special_feat(pf))

            toks.extend(out_t)
            feats.extend(_support_output_char_feats(a, b, pf))

            sep_tok = SEP_ID if idx == n - 1 else WSEP_ID
            toks.append(sep_tok)
            feats.append(_special_feat(pf))

            # Update prefix counters strictly from INPUT word + space
            pref_chars += len(a) + 1
            for c in a:
                if c in VOWELS:
                    pref_vowels += 1
                else:
                    pref_cons += 1

    return toks, feats


def append_query_with_slots(toks, feats, query_in: str, slot_tokens=None):
    """
    Append one query sentence + 20 target slots to (toks, feats).
    Returns: (slot_start_idx, last_word_pref_feats)
    """
    wi = query_in.split(" ")
    pref_chars = 0
    pref_vowels = 0
    pref_cons = 0
    n = len(wi)
    zero_pref = _prefix_mod_feats(0, 0, 0, 0)

    toks.append(Q_ID)
    feats.append(_special_feat(zero_pref))

    last_pf = zero_pref
    for idx, a in enumerate(wi):
        pf = _prefix_mod_feats(idx, pref_chars, pref_vowels, pref_cons)
        last_pf = pf
        toks.extend(encode_word(a))
        feats.extend(_input_char_feats(a, 2, pf))
        if idx < n - 1:
            toks.append(WSEP_ID)
            feats.append(_special_feat(pf))
            pref_chars += len(a) + 1
            for c in a:
                if c in VOWELS:
                    pref_vowels += 1
                else:
                    pref_cons += 1

    toks.append(IO_ID)
    feats.append(_special_feat(last_pf))

    slot_start = len(toks)
    if slot_tokens is None:
        slot_tokens = [MASK_ID] * SLOT_LEN
    assert len(slot_tokens) == SLOT_LEN
    toks.extend(slot_tokens)
    feats.extend(_target_slot_feats(wi[-1], last_pf))

    toks.append(SEP_ID)
    feats.append(_special_feat(last_pf))
    return slot_start, last_pf


def append_query_encoder_only_for_nar(toks, feats, query_in: str):
    """
    For Scenario 1 (NAR-CMLM): append query input ONLY to encoder (no slots in encoder),
    and return the 20-slot feature matrix for the parallel NAR decoder.
    """
    wi = query_in.split(" ")
    pref_chars = 0
    pref_vowels = 0
    pref_cons = 0
    n = len(wi)
    zero_pref = _prefix_mod_feats(0, 0, 0, 0)

    toks.append(Q_ID)
    feats.append(_special_feat(zero_pref))

    last_pf = zero_pref
    for idx, a in enumerate(wi):
        pf = _prefix_mod_feats(idx, pref_chars, pref_vowels, pref_cons)
        last_pf = pf
        toks.extend(encode_word(a))
        feats.extend(_input_char_feats(a, 2, pf))
        if idx < n - 1:
            toks.append(WSEP_ID)
            feats.append(_special_feat(pf))
            pref_chars += len(a) + 1
            for c in a:
                if c in VOWELS:
                    pref_vowels += 1
                else:
                    pref_cons += 1

    toks.append(IO_ID)
    feats.append(_special_feat(last_pf))
    slot_feats = _target_slot_feats(wi[-1], last_pf)
    return slot_feats


def run_gate1_audit():
    """Gate 1: Zero-leakage, shape, and determinism verification on synthetic & real samples."""
    sup = [("ora nobelatde", "aro belatdeno"), ("goso ora", "sogo aro")]
    q_in = "ora goso tekla"

    toks, feats = build_support_tokens_and_feats(sup)
    slot_start, _ = append_query_with_slots(toks, feats, q_in)
    arr = np.asarray(feats, dtype=np.float32)

    assert len(toks) == arr.shape[0], "Token/feature length mismatch!"
    assert arr.shape[1] == FEAT_DIM, f"Expected FEAT_DIM={FEAT_DIM}, got {arr.shape[1]}"
    assert not np.isnan(arr).any() and not np.isinf(arr).any(), "NaN/Inf detected!"

    # ZERO-LEAKAGE CHECK: dims 30..41 MUST be strictly 0.0 on all non-sup_out tokens!
    non_sup_out = arr[:, 1] == 0.0
    leak_max = np.abs(arr[non_sup_out, 30:42]).max()
    assert leak_max == 0.0, f"LEAKAGE DETECTED in dims 30..41: max={leak_max}"

    # Verify target slots have role_idx=3 and dims 30..41 == 0.0
    slot_arr = arr[slot_start:slot_start + SLOT_LEN]
    assert np.all(slot_arr[:, 3] == 1.0), "Target slot role flag broken!"
    assert np.abs(slot_arr[:, 30:42]).max() == 0.0, "Target slot leakage!"

    # Verify support outputs actually populated non-zero alignment/shift features
    sup_out_arr = arr[arr[:, 1] == 1.0]
    assert np.abs(sup_out_arr[:, 30:42]).max() > 0.0, "Support output shift features empty!"

    # Verify encode/decode roundtrip
    for w in ["a", "zimotin", "abcdefghijklmnopqrst"]:
        assert decode_slots(encode_target_slots(w)) == w

    print(f"[GATE 1 PASS] eda_features_faq18.py verified! seq_len={len(toks)}, FEAT_DIM={FEAT_DIM}, zero_leak_max={leak_max}")


if __name__ == "__main__":
    run_gate1_audit()
