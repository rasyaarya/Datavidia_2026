# Hypothesis Queue — Datavidia 11.0 Task 3 (Diperbarui Setelah Blok 5 Jam)

> Diurutkan ulang berdasarkan bukti empiris Blok 5 Jam (`EXP-04` Causal Meta-Transformer = **0.64242 CV Acc@2** hanya dalam 6 epoch!).

| Priority | Exp ID | Branch | Hipotesis | Expected Impact | Biaya | Status |
|---:|---|---|---|---|---|---|
| **0** | **SUB-01** | **Kalibrasi LB** | **Submit #1 (`exp04_causal_meta.csv`, CV `0.64242`, MD5 `321c154b144db4c5c7a179b64666df9c`)** untuk mengkalibrasi pipeline & titik jangkar Public LB (wajib sebelum >2 iterasi lanjutan — Anti-Goodhart Guard) | Wajib (Kalibrasi LB) | 1 kuota submit | **Menunggu Izin User** |
| 1 | `EXP-04-TTA` | Jalur B | **Support-Order Permutation TTA (`M=6` permutasi support acak, `beam=6`)** langsung pada checkpoint `exp04_best.pt` — menargetkan 47% error *1-char off* tanpa training ulang | Tinggi (+3%–6% Acc@2 gratis) | ~25 mnt GPU | Ready |
| 2 | `EXP-04v2` | Jalur B | **Full Convergence Causal Meta-Transformer** (lanjutkan/latih penuh **25–30 epoch** dengan *cosine decay*, `d_model=384` 10L dan/atau **Scale-Up `d_model=512` 12L ~38M param** di 2x T4, ~5–6 jam GPU) | **Sangat Tinggi (+15%–25% Acc@2 -> 80%+)** | ~5–6 jam GPU | Ready |
| 3 | `EXP-05` | Jalur B (TTT) | **Test-Time Training (TTT)** berbasis *Leave-One-Out* khusus 150 mesin `TR` (13 kalimat) & uji pada `T` (6 kalimat) | Tinggi (khusus `TR` -> 90%+) | ~30 mnt GPU | Queued |
| 4 | `EXP-07` | Jalur B/C Ortogonal | **Causal Meta-Transformer Format Word-Interleaved** (`w1>o1 w2>o2 ...`) atau **Hybrid GRU-Attention dengan Dense All-Sentence Loss** untuk keragaman ensemble sejati | Tinggi (+2%–4% Ensemble Acc@2) | ~4 jam GPU | Queued |
| 5 | `EXP-08` | Ensemble | **Calibrated Probability Mixture / MBR Reranking** lintas `EXP-04v2` (10L + 12L) + `EXP-07` + Support-Order TTA + TTT | Tinggi (Final Champion + Shield) | 15 mnt CPU | Queued |
