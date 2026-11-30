# Experiment Ledger (Append-Only)

- **Competition**: Datavidia 11.0 — Task 3 (`task-3-datavidia-11-0`)
- **Metric**: `Accuracy@2` (exact match kata terakhir query, case-sensitive, strip spasi, 2 tebakan `pred_1`, `pred_2`)
- **Surrogate Loss**: Character-level Cross-Entropy (NLL)
- **CV Scheme**: `folds_seed42.parquet` (`Test-Weighted CV = 0.9043 * Unseen_T_6shot + 0.0957 * Seen_TR`)

| Exp ID | Branch / Paradigm | Key Change | Test-Weighted CV (Acc@2) | Unseen `T` (6-shot) Acc@2 | Seen `TR` Acc@2 | Acc@1 CV | 1-Word / Multi-Word Acc@2 | Surrogate Loss | Public LB | MD5 | Decision |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| EXP-01 | Jalur A (Enc-Dec Direct) | 6E+4D d384 (20.1M), direct last-word (7 tok/ep), T4 emulated bf16 (only 8 ep in 77m) | 0.00018 | 0.00020 | 0.00000 | 0.00018 | — | 2.5311 | — | `d0e209f149632757487e458896438b1c` | **FALSIFIED** (bf16 slow + sparse 7-tok loss; stuck at unigram entropy) |
| EXP-02 | Jalur A (Enc-Dec Full-Sent CoT) | 6E+6D d384 (24.9M), full-sentence CoT + 2x last-word weight, T4 emulated bf16 (only 9 ep in 90m, still dropping) | 0.07065 | 0.07190 | 0.05889 | 0.04296 | 0.0736 / 0.0715 | 1.4059 | — | `44ae2b55a857973907277c42f29e5b12` | **PROVEN** (392x vs EXP-01) |
| EXP-02v2 | Jalur A (Enc-Dec Full-Sent FP16) | 6E+6D d384 (24.9M), native T4 fp16, dropout=0, lr=1e-3, 65/35 mixed-shot (11 ep in 100m) | 0.13451 | 0.13440 | 0.13556 | 0.09609 | 0.1244 / 0.1370 | 1.0396 | — | `0d65894a820a79283427f4c783b5514c` | **SUPERSEDED** (2x EXP-02, namun kalah jauh vs Jalur B) |
| EXP-04 | Jalur B (Causal Meta-Transformer) | 10L d384 RoPE+SwiGLU (17.7M), **Dense All-Sentence Loss**, native T4 fp16, dropout=0, lr=1e-3 (ONLY 6 ep in 76m, still plunging!) | 0.64242 | 0.63750 | 0.68889 | 0.52687 | 0.7541 / 0.6071 | 0.3725 | — | `321c154b144db4c5c7a179b64666df9c` | Superseded by CleanInfer |
| **EXP-04-CleanInfer** | **Jalur B (Inferensi Bersih + 4x TTA)** | **Checkpoint `exp04_best.pt` (0 retrain) + Exact Word-Count Constrained `beam=6` + 4x Support-Order TTA (fb `22.5% -> 9.5%`)** | **0.66606** | **0.66200** | **0.70444** | **0.53352** | **0.7590 / 0.6368** | 0.3725 | — | **`7037541b814a9a4e301dad342edf5a64`** | **CHAMPION (+2.36% gratis; Submit #1 Ready)** |
| ENS-01 | Ensemble A+B | Prob-mixture `EXP-04 (0.95) + EXP-02v2 (0.05)` | 0.64159 | 0.63670 | 0.68778 | 0.52639 | 0.7522 / 0.6066 | — | — | — | **REJECTED** (`EXP-02v2` terlalu jauh di bawah `EXP-04`) |
| EXP-04-Clean | Jalur B (CleanInfer 4x TTA) | Same 6ep ckpt + Exact Word-Count Constrained Beam=6 + 4x Support-Order TTA (fb 22.5% -> 9.5%) | **0.66606** | **0.66200** | **0.70444** | **0.53352** | **0.7590 / 0.6368** | 0.3725 | — | `7037541b814a9a4e301dad342edf5a64` | **NEW CHAMPION (+2.36% gratis!)** |
| EXP-04v2 | Jalur B (Causal 20ep + 4x TTA) | Warm-start 6ep + 14ep peak (20ep total, overfit >ep14 karena dropout=0), 65/35 mixed-shot, Constrained beam=6 + 4x TTA | **0.71645** | **0.71160** | **0.76222** | **0.59357** | **0.8020 / 0.6881** | 0.1822 | **0.75319** | `5b00023e3de77b9242d939b2b52ddea8` | **SUBMIT #1 CALIBRATED (Rank #11; LB = CV +3.67%)** |
