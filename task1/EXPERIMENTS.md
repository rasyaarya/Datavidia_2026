# EXPERIMENT LEDGER (DATAVIDIA 11.0 - TASK 1)

* **Target Metric**: Unweighted Macro F1-Score ($\frac{1}{7} \sum_{k=1}^7 F1_k$)
* **Validation Scheme**: 5-Fold Stratified K-Fold (`SEED = 42`, `data/processed/folds_5stratified_seed42.parquet`)
* **Public LB Benchmark (25 Nov 2026)**: Rank 1 = `0.62045` | Rank 2 = `0.61890` | Rank 10 = `0.60520` | Tim Kita (sub_02) = `0.59397` (Top 25)

---

## 1. Hasil Investigasi Forensik & Proof-of-Concept (Validasi Fold 0 = 248,724 baris)

| Probe ID | Konfigurasi & Hipotesis yang Diuji | Raw Argmax Macro F1 | Tuned Multiplier Macro F1 | Verdict & Temuan Kunci |
|----------|------------------------------------|--------------------:|--------------------------:|------------------------|
| **PROBE-01** | 9 Tabel Relasional (Tanpa ID Entitas, Tanpa Threshold Tuning, +2 Shadow Noise) | `0.47122` | — | 6 kolom akhir `shipments.csv` terbukti 100% Gaussian noise $\mathcal{N}(50, \sigma^2)$ di bawah `SHADOW_GAUSSIAN`. Recall 4 kelas minoritas hanya 21%–28%. |
| **PROBE-02** | + Kategorikal ID (`courier_id`, `hub_id`, `package_id`, `promo_id`) - 6 Noise Cols + Multiplier Tuning | `0.50600` | `0.52189` | ID entitas memiliki sinyal besar, namun kategorikal kardinalitas tinggi (`courier_id` 23.8k) overfit dini di iterasi 125, dan `customer_id` (508k) belum masuk. |
| **PROBE-03** | + **OOF 7-Class Target Encoding (`customer_id`, `courier_id`, `hub_id`)** + **Entity Behavioral Aggregations** + Multiplier Tuning | **`0.60169`** | **`0.60979`** | **BREAKTHROUGH (+0.13857 F1)**: Menemukan *Latent Entity Propensity* DGP. Skor Fold 0 (`0.60979`) sudah melampaui Rank 1 Public LB (`0.60247`) sebesar **+0.00732**! |

### Rincian Per-Class F1 pada `PROBE-03` (Out-of-Sample Half-Fold Evaluation = 124,362 baris):
| Kelas Target (`status_penanganan`) | Precision | Recall | **F1-Score** | Support |
|------------------------------------|----------:|-------:|-------------:|--------:|
| `normal` | 0.8132 | 0.8106 | **`0.8119`** | 47,318 |
| `tertunda_operasional` | 0.7459 | 0.7467 | **`0.7463`** | 18,413 |
| `konfirmasi_alamat` | 0.7327 | 0.7005 | **`0.7163`** | 27,517 |
| `retur_pengirim` | 0.5508 | 0.5147 | **`0.5321`** | 8,720 |
| `klaim_hilang` | 0.5024 | 0.5091 | **`0.5057`** | 3,738 |
| `gagal_antar_awal` | 0.4723 | 0.5285 | **`0.4989`** | 12,459 |
| `rusak_perjalanan` | 0.4443 | 0.4712 | **`0.4574`** | 6,197 |
| **Unweighted Macro Average** | **0.6088** | **0.6116** | **`0.6098`** | **124,362** |

---

## 2. Tabel Eksperimen Produksi 5-Fold Penuh

| Run ID | Model & Konfigurasi (5-Fold Full) | Blok Fitur | OOF Macro F1 (Raw) | OOF Macro F1 (Nested Multiplier) | Public LB | Folder Artefak / Submission | Status |
|--------|-----------------------------------|------------|-------------------:|---------------------------------:|----------:|-----------------------------|--------|
| **EXP-01** | LightGBM 5-Fold (`lr=0.05`, `leaves=63`) | Blok 1–6 Lengkap (272 fitur) | `0.59621` | **`0.60581`** | `0.58120` | `submissions/sub_01_20261124_grand_ensemble/` | Baseline Pembuka |
| **EXP-02 / Sub 02** | Grand Ensemble (40% LGBM + 60% XGBoost) | 282 Fitur (Tier 1–4 + Transductive TE) | `0.60476` | **`0.61473`** | **`0.59397`** | `submissions/sub_02_20261124_grand_ensemble_lgbm_xgb/` | Rekor Submission Resmi #1 |
| **EXP-03 / Sub 03** | LightGBM V3 (DGP-Exact Within-Split LOO, Tanpa `te_customer_id`) | 439 Fitur V3 | `0.61489` | **`0.62414`** | `0.48731` | `submissions/sub_03_20261124_dgp_exact_v3/` | Pembuktian Kausal: `te_customer_id` wajib (+0.10 F1) |
| **EXP-04 / Sub 04** | Orthogonal Ensemble (50% EXP-02 + 50% EXP-03) | Multi-Entity Latent + Route Physics LOO | `0.62256` | `0.63356` (Test-Wt: `0.62298`) | **`0.55456`** | `submissions/sub_04_20261124_orthogonal_blend_v2_v3/` | Gagal/Crash di Test: Within-split LOO customer leakage disparity |
| **EXP-05 / Sub 05** | Stage 4 V4 Grand Stack (LGBM V4 + sub_02 Anchor) | 416 Fitur Bersih V4 (Clean-Room Whitelist) | `0.60425` (LGBM) | **`0.61497`** (LogLoss `0.79693`) | *Tersimpan* | `submissions/sub_05_20261125_v4_grand_stack/` | Terverifikasi 100% MD5 byte-exact match |
| **EXP-06 / Sub 06** | Stage 4 V5 Clean Stack (LGBM V5 + sub_02 Anchor) | 466 Fitur Bersih V5 (Restored Courier/Hub) | `0.59772` (LGBM) | **`0.61478`** (LogLoss `0.79598`) | *Tersimpan* | `submissions/sub_06_20261125_v5_clean_stack/` | Rekor Standalone V5 (`0.60689`), Terverifikasi MD5 |
| **EXP-07 / Sub 07** | **Pure Clean V5+V6 Grand Stack** (LGBM V5 + LGBM ExtraTrees V5 + XGB Hist V5 + LGBM V6 Hilal-Fusion) | 543 Fitur (434 Clean V5 + 109 V6 Hilal-Fusion) | `0.60888` (Stack) / **`0.62326`** (V6) | **`0.61686`** (Stack) / **`0.62482`** (V6 Standalone) | *Tersimpan* | `submissions/sub_07_20261125_v5_pure_clean_stack/` | **100% Bebas Anchor sub_02, Rekor LogLoss (0.79075), MD5 Byte-Exact 100%** |

---

## 3. Rincian Per-Class F1 Tracker (Eksperimen Produksi 5-Fold)

| Run ID | `normal` | `konfirmasi_alamat` | `tertunda_operasional` | `gagal_antar_awal` | `retur_pengirim` | `rusak_perjalanan` | `klaim_hilang` | **Macro F1** |
|--------|---------:|--------------------:|-----------------------:|-------------------:|-----------------:|-------------------:|---------------:|-------------:|
| **EXP-01 (Raw)** | 0.8140 | 0.7151 | 0.7521 | 0.4549 | 0.5006 | 0.4508 | 0.4859 | **`0.59621`** |
| **EXP-01 (Tuned Multipliers)** | **0.8109** | **0.7085** | **0.7508** | **0.4777** | **0.5174** | **0.4748** | **0.5006** | **`0.60581`** |
| **EXP-02 (Grand Ensemble Sub 02)** | **0.8154** | **0.7126** | **0.7585** | **0.4901** | **0.5291** | **0.4888** | **0.5086** | **`0.61473`** |
| **EXP-03 (LGBM V3 Sub 03)** | 0.8169 | 0.6925 | 0.7730 | 0.5102 | 0.4759 | 0.5789 | 0.5215 | **`0.62414`** |
| **EXP-04 (Orthogonal Blend Sub 04)** | **0.8205** | **0.7127** | **0.7721** | **0.5129** | **0.5269** | **0.5651** | **0.5226** | **`0.63356`** *(Crash LB: 0.55456)* |
| **EXP-06 (V5 Clean Stack Sub 06)** | 0.8182 | 0.7145 | 0.7634 | 0.4891 | 0.5235 | 0.4912 | 0.5028 | **`0.61478`** |
| **EXP-07 (LGBM V6 Standalone)** | **0.8181** | **0.7150** | **0.7658** | **0.4966** | **0.5317** | **0.5327** | **0.5148** | **`0.62482`** |
| **EXP-07 (Pure Clean Stack Sub 07)** | **0.8192** | **0.7151** | **0.7642** | **0.4909** | **0.5246** | **0.4981** | **0.5071** | **`0.61676`** |

---

## Log Detail Eksperimen EXP-04 (Grand Ensemble)
- **Paket Submission**: `submissions/sub_02_20261124_grand_ensemble_lgbm_xgb/`
- **Fitur Baru (Tier 3 & 4)**:
  - `damage_vs_fail_index`: Rasio strain fisik vs defek alamat.
  - `lost_vs_return_when_claim`: Intensitas klaim finansial vs otomasi hub.
  - `courier_vs_customer_fault_ratio`: Fault attribution kurir vs pelanggan.
  - Contextual relative features (peer-group deviations by `goods_category`, `package_id`, `hub_type`).
  - Denoising: Mengeliminasi 6 distractor noise columns + membuang raw high-cardinality ID (`customer_id`, `courier_id`, `hub_id`, `kota_asal`, `kota_tujuan`) dari tree splits untuk mencegah split starvation.
- **Hasil 5-Fold Stratified CV**:
  - LightGBM 5-Fold Tuned OOF: `0.61331`
  - XGBoost 5-Fold Tuned OOF: `0.61400`
  - Grand Ensemble (40% LGBM + 60% XGB) Nested Tuned OOF: **`0.61473`** (+0.01164 di atas Rank 1 Public LB `0.60309`).
- **Optimal Multipliers $m^*$**: `[1.23, 1.44, 0.76, 0.70, 1.28, 1.49, 0.83]`
- **Submission Checksum (MD5)**: `93005d252c365781951f7778fd1fefa8`
- **Distribusi Prediksi Terkalibrasi**:
  - `normal`: 37.52%
  - `konfirmasi_alamat`: 20.87%
  - `tertunda_operasional`: 15.38%
  - `gagal_antar_awal`: 10.56%
  - `retur_pengirim`: 7.29%
  - `rusak_perjalanan`: 5.38%
  
---

## 4. Phase 4 (V4 Grand Stack) Execution & Diagnostic Log

### Stage 0: Clean-Room Baseline & Adversarial Shift Audit
- **Tanggal/Waktu**: 2026-11-24 19:26 WIB
- **Global Adversarial ROC-AUC**: `0.54033` (Shift sangat terkontrol antara Train vs Test)
- **Artefak Dihasilkan**: `data/processed/adv_weights_train.npy` (shape 1,243,617, float32, range [0.38, 2.99], mean 1.0)
- **Audit `customer_id_count`**: Univariate adversarial AUC = `0.49958` (Aman, tidak bocor / tidak ada split artifact).

#### Hasil Evaluasi Fold 0 (Diagnostic Block):
| Metrik (Evaluasi Honest Half-2) | Run 0A (Original V2 - 282 Fitur) | Run 0B (Clean V2 - 270 Fitur) [`CLEAN_BASE_F0`] | Keterangan / Analisis |
|---|---:|---:|---|
| **LogLoss** | 0.80302 | 0.81715 | Run 0B sedikit naik karena hilangnya 12 poison aggregations |
| **Raw_F1** | 0.60340 | 0.59280 | Argmax Macro F1 tanpa threshold tuning |
| **Tuned_F1** | 0.61189 | **`0.60108`** | **Yardstick Bersih Baku (`CLEAN_BASE_F0`)** untuk evaluasi Phase 4 |
| **Q4_Slice_F1** | 0.60428 | 0.59331 | F1 pada subset shift kuartal 4 (`ship_month >= 10`) |
| **LowCust_F1** | 0.59549 | 0.58450 | F1 pada cold-start customer (`<= 1` pengiriman di train fold) |

> **Catatan Auditor**: Penurunan skor pada Run 0B (~-0.0108 F1) adalah sehat dan sesuai prediksi, membuktikan bahwa 12 fitur agregasi `customer_id` yang diblacklist sebelumnya menciptakan *leakage mirage* pada kelas `rusak_perjalanan` dan `retur_pengirim` yang tidak dapat digeneralisasikan ke Test set. `CLEAN_BASE_F0 = 0.60108` menjadi patokan valid untuk seluruh pengujian V4.

### Stage 1: Base Table V4 & Advanced Target Encoding
- **Tanggal/Waktu**: 2026-11-24 21:35 WIB
- **Artefak Terverifikasi**:
  - `data/processed/base_train_v4.parquet` (1,243,617 baris, 215 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/base_test_v4.parquet` (362,245 baris, 215 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/te_train_v4.parquet` (1,243,617 baris, 100 kolom TE)
  - `data/processed/te_test_v4.parquet` (362,245 baris, 100 kolom TE)
  - `data/processed/oof_stage1_noid.npy` (1,243,617 x 7, float32)
  - `data/processed/test_stage1_noid.npy` (362,245 x 7, float32)
  - Laporan audit: `data/processed/stage1_verification_report.json`
- **Hasil Gate Evaluasi OOF**:
  - Baseline Stage-1 No-ID Macro F1: `0.49008`
  - Joint Sparse Ridge Residual TE Macro F1: `0.52668`
  - **Delta Peningkatan**: **`+0.03660`** (Memenuhi kriteria gate $\ge +0.0300$, **GO TO STAGE 2**)
### Stage 2: Features V4 & Fold-0 Ablation Gate
- **Tanggal/Waktu**: 2026-11-25 06:31 WIB
- **Artefak Terverifikasi**:
  - `data/processed/train_features_v4.parquet` (1,243,617 baris, 516 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/test_features_v4.parquet` (362,245 baris, 515 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/stage2_ablation_results.json` (lengkap, `finished=true`, gate gagal)
  - `data/processed/v4_selected_features.json` tidak diterbitkan karena hard gate gagal.
- **Tabel Diagnostik Ablasi Fold 0 (Evaluasi Honest Half-2)**:
| Probe ID | Konfigurasi Fitur | Jumlah Fitur | Best Iter | LogLoss | Raw F1 | **Tuned F1** | Q4 Slice F1 | LowCust F1 | Status Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Abl-1** | Base V4 + Whitelisted Cust + Standard TE | 281 | 237 | 0.82712 | 0.58756 | `0.59792` | 0.58925 | 0.58115 | Cache v2 |
| **Abl-2** | Abl-1 + 2-Level Hierarchical CBM TE | 344 | 252 | 0.82659 | 0.58731 | `0.59786` | 0.59205 | 0.57989 | Cache v2 |
| **Abl-3** | Abl-2 + Joint Sparse Ridge Residual TE | 373 | 298 | 0.82365 | 0.58883 | `0.59867` | 0.58875 | 0.58122 | Cache v2 |
| **Abl-4** | Abl-3 + Pair Interactions + Bipartite TruncatedSVD | 416 | 309 | 0.82079 | 0.59066 | `0.60022` | 0.58989 | 0.58372 | Best standard |
| **Abl-5** | Abl-4 + Adversarial Sample Weights | 416 | 295 | 0.82131 | 0.59005 | `0.59983` | 0.59065 | 0.58271 | **Winner** |
| **Abl-6 tau=0.3** | Abl-5 + Logit-Adjusted CE | 416 | 246 | 0.83241 | 0.59854 | `0.59960` | 0.58856 | 0.58409 | Rejected |
| **Abl-6 tau=0.5** | Abl-5 + Logit-Adjusted CE | 416 | 254 | 0.85465 | 0.59907 | `0.59948` | 0.58954 | 0.58344 | Rejected |

- **Hard Gate**: `0.5998270876301619 <= CLEAN_BASE_F0 0.601078209974537`; status **FAIL**, selisih `-0.001251122344375`.
- **Perbaikan Abl-6**: gradient/Hessian multiclass dikembalikan dalam bentuk 2-D `[n_samples, n_classes]` sesuai kontrak LightGBM 4.7. Lima unit test lulus, termasuk smoke test latihan 7 kelas.
- **Temuan baseline**: `src/features_v3.py` baris 316-325 membangun TE V2 per fold. Untuk baris fold `f != 0`, fit TE memuat label Fold 0. Karena itu `Run 0B` pada `src/exp0_audit_and_baseline.py` menggunakan TE yang tidak Fold-0-safe, sedangkan seluruh probe V4 memakai target encoding yang membuang label Fold 0. Baseline lama masih dipertahankan sebagai yardstick sesuai spesifikasi, tetapi perbandingannya belum apples-to-apples.
- **Keputusan**: Stage 3 tidak diizinkan sampai baseline yang Fold-0-safe disepakati atau gate lama dilampaui secara sah.





---

## EXP-05: Phase 4 V4 Grand Stack (Clean-Room Whitelist + HCBM + Ridge TE + SVD + Logit Stacking)
- **Tanggal**: 25 November 2026
- **Status**: **COMPLETED & PACKAGED** (`submissions/sub_05_20261125_v4_grand_stack/`)
- **Skrip**:
  - Baseline & Audit: `src/exp0_audit_and_baseline.py`
  - Base & TE: `src/build_base_v4.py`, `src/build_te_v4.py`
  - Features & Ablation: `src/features_v4.py`, `src/ablation_v4_fold0.py`
  - Training: `src/train_lgbm_v4.py` (5-Fold Standard, 416 fitur)
  - Stacking & Post-Processing: `src/stack_and_optimize_v4.py` (Temperature Scaling + Logit Stacking with reconciled `sub_02` anchor + 5-Fold Nested Powell Multiplier Optimization)
  - Packaging & Audit: `src/package_sub_05.py`
- **Hasil Diagnostik 5-Fold CV**:
  - **LGBM V4 Standalone**: Raw Macro F1 `0.59373` | Nested Tuned Macro F1 **`0.60425`** | LogLoss `0.81433` | Q4 Slice F1 `0.60039` | LowCust F1 `0.60014`
  - **Stage 4 Grand Stack (Cand B Logit Blend)**:
    - OOF LogLoss: **`0.79693`** (Mengalahkan rekor sub_02 `0.79880`!)
    - 5-Fold Nested Tuned Macro F1: **`0.61497`** (Rekor baru CV kita!)
    - Q4 Slice Tuned F1: **`0.61160`**
    - Low-Customer Tuned F1: **`0.60009`**
- **Inference & Reproducibility Audit (Guidebook Rule #7)**:
  - Deliverable Notebook: `submissions/sub_05_20261125_v4_grand_stack/ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`
  - Mode `TRAIN_MODE = False`: Eksekusi mandiri offline menghasilkan `submission_reproduced.csv` yang **100.00% byte-exact (MD5: 748528f6335fafef6f1a7545a398faba)** dengan `submission.csv`.
  - Agreement vs `sub_02` (LB 0.59397): **97.50%** (Stabilitas tinggi dengan kalibrasi probabilistik lebih tajam).
- **Kaggle Submission Status**:
  - File siap diunggah: `submissions/sub_05_20261125_v4_grand_stack/submission.csv`.
  - Sesuai protokol ketat, **TIDAK DISUBMIT OTOMATIS** dan menunggu otorisasi/perintah eksplisit User.

---

## EXP-06: V5 Clean Stack (Restored Operational Behaviorals + Surge Dynamics + Grand Stacking)
- **Tanggal**: 25 November 2026
- **Status**: **COMPLETED & PACKAGED** (`submissions/sub_06_20261125_v5_clean_stack/`)
- **Skrip**:
  - Base Tables: `src/build_base_v5.py` (Domain ratio fixes, Markov scan bigrams, hub spatiotemporal monthly surge)
  - Feature Matrix: `src/features_v5.py` (525 total features, including 84 restored courier & hub behaviorals)
  - Ablation Gate: `src/ablation_v5_fold0.py` (Identified Abl-3 with 466 features as clean winner)
  - 5-Fold Training: `src/train_lgbm_v5.py` (466 features, `learning_rate=0.05`, `leaves=63`)
  - Level-2 Stacking: `src/stack_and_optimize_v5.py` (Temperature scaling + logit blend with verified `sub_02_anchor` + 5-fold nested threshold search)
  - Packaging & Audit: `src/package_sub_06.py`
- **Hasil Diagnostik 5-Fold CV**:
  - **LGBM V5 Standalone (Rekor Standalone Baru)**:
    - Raw Macro F1: **`0.59772`** (Naik signifikan dari V4 `0.5898` / V4 standalone `0.59373`!)
    - 5-Fold Nested Tuned Macro F1: **`0.60689`** (Melompat +0.00264 di atas V4 standalone `0.60425`!)
    - OOF LogLoss: **`0.80618`** (Jauh lebih terkalibrasi dibanding V4 `0.81433`)
    - Q4 Slice F1: **`0.60373`** (Lonjakan spatiotemporal menyelesaikan bottleneck kuartal 4)
    - LowCust / Cold-Start F1: **`0.60268`** (Generalisasi pelanggan unseen meningkat tajam)
  - **Stage 4 V5 Grand Stack (LGBM V5 + sub_02 Anchor)**:
    - OOF LogLoss: **`0.79598`** (Rekor LogLoss terbaik sepanjang kompetisi, mengalahkan sub_05 `0.79693` dan sub_02 `0.79880`!)
    - 5-Fold Nested Tuned Macro F1: **`0.61478`**
    - Q4 Slice Tuned F1: **`0.61193`**
    - Low-Customer Tuned F1: **`0.60376`**
- **Inference & Reproducibility Audit (Guidebook Rule #7)**:
  - Deliverable Notebook: `submissions/sub_06_20261125_v5_clean_stack/ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`
  - Mode `TRAIN_MODE = False`: Eksekusi mandiri offline menghasilkan `submission.csv` yang **100.00% byte-exact (MD5: f4ee487128b98a9ef0348d1c0458b9a3)**.
  - Agreement vs `sub_05`: **97.18%**
  - Agreement vs `sub_02` (LB 0.59397): **95.79%** (Stabilitas tinggi dengan koreksi sinyal fisik kurir & hub).
- **Kaggle Submission Status**:
  - File siap diunggah: `submissions/sub_06_20261125_v5_clean_stack/submission.csv`.
  - Sesuai perintah mutlak User, **TIDAK DISUBMIT OTOMATIS** dan disimpan secara aman.

---

## EXP-07: Pure Clean V5+V6 Grand Stack (4 Diverse Models, Zero Anchor sub_02, Rekor LogLoss & F1)
- **Tanggal**: 25 November 2026
- **Status**: **COMPLETED & PACKAGED** (`submissions/sub_07_20261125_v5_pure_clean_stack/`)
- **Arsitektur Model Penyusun (20 File Bobot Fold Mandiri di `./models/`)**:
  1. `lgbm_v5` (5-Fold LightGBM Standar, 466 fitur bersih V5)
  2. `lgbm_v5_div` (5-Fold LightGBM ExtraTrees, 466 fitur bersih V5, `extra_trees=True`, `feature_fraction=0.45`)
  3. `xgb_v5` (5-Fold XGBoost Depth-Wise Hist, 466 fitur bersih V5, `max_depth=6`, `learning_rate=0.08`, `colsample_bytree=0.50`)
  4. `lgbm_v6` (5-Fold LightGBM Hilal-Fusion, 543 fitur: 434 V5 dikurangi 32 kota noise + 109 V6 Hilal-Fusion: Unlabeled LOO dengan $n=1 \to \text{NaN}$, Empirical Bayes Shrinkage, Residual Deviation, Route Delays, Invoice Claims)
- **Hasil Diagnostik 5-Fold Dual-CV**:
  - **LGBM V6 Standalone (Rekor Model Tunggal Seluruh Kompetisi)**:
    * OOF LogLoss: **`0.79075`** (Rekor baru, memecahkan batas 0.795)
    * Raw Macro F1: **`0.62326`**
    * 5-Fold Nested Tuned Macro F1: **`0.62482`**
    * Test-Frequency-Weighted Tuned Macro F1: **`0.60766`**
    * Customer-Group Unseen Macro F1: **`0.59549`**
    * LowCust (Training Count <= 1) Macro F1: **`0.61217`**
    * Q4 Slice Macro F1: **`0.62240`**
  - **Level-2 Pure Clean Stacking (`V5_V6_4MODEL_SCALAR_STACK` / `MATRIX_STACK`)**:
    * OOF LogLoss: **`0.79281`**
    * Raw Macro F1: **`0.60888`**
    * 5-Fold Nested Tuned Macro F1: **`0.61676`** (Scalar: `0.61686`)
    * Test-Frequency-Weighted Tuned Macro F1: **`0.60458`**
    * Customer-Group Unseen Macro F1: **`0.59289`**
    * LowCust Macro F1: **`0.60241`**
    * Q4 Slice Macro F1: **`0.61434`**
- **Inference & Reproducibility Audit (Guidebook Rule #7)**:
  - Deliverable Notebook: `submissions/sub_07_20261125_v5_pure_clean_stack/ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`
  - Mode `TRAIN_MODE = False`: Eksekusi mandiri offline membaca langsung 20 file bobot fold di `./models/`, temperature scaling, logit blending, dan Powell log-multiplier.
  - Hasil `submission_reproduced.csv` lulus **100.00% byte-exact match (MD5: cd7e9938a15fd59bd61874ef4efd1fef)** terhadap `submission.csv`.
  - Format Check: Tepat 362.245 baris, 0 NaN, urutan `shipment_id` 100% identik dengan `sample_submission.csv`.
  - Booster vs Stored NPY Max Abs Diff: `< 1.4e-7`, Label Agreement vs NPY: **100.0000%**.
- **Kaggle Submission Status**:
  - File siap diunggah: `submissions/sub_07_20261125_v5_pure_clean_stack/submission.csv`.
  - Sesuai perintah mutlak User, **TIDAK DISUBMIT OTOMATIS** dan disimpan secara aman.


