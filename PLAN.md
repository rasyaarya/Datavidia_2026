# GRAND MASTER PLAN (V4 GRAND STACK): DATAVIDIA 11.0 (TASK 1) — WINNING ARCHITECTURE

> **Tim**: `ETS rata kiri, lomba rata kanan`  
> **Arsitek & Eksekutor Tunggal**: **Antigravity** (Direct Execution via bash & `/home/rasyaarya/.venvs/ml/bin/python`, tanpa delegasi OpenCode)  
> **File Notebook Deliverable**: `ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`  
> **Tenggat Waktu**: 25 November 2026, 23:59 WIB  
> **Reset Kuota Harian Kaggle**: Setiap pukul `07:00:00 WIB` (`00:00:00 UTC`, max 3 submission/hari)  
> **Metrik Evaluasi**: Unweighted Macro F1-Score ($\frac{1}{7}\sum_{k=1}^7 F1_k$, 7 kelas `status_penanganan`)  
> **Benchmark Rekor Terverifikasi Kita Saat Ini**: `sub_02` (40% LGBM + 60% XGB, 282 fitur) — CV `0.61473` | Public LB **`0.59397`**  
> **Target Leaderboard**: Rank 1 (`0.62045`) $\to$ **Target Public & Private LB `> 0.62500`**

---

## 0. HARD GUARDRAILS & INVARIANTS (ZERO TOLERANCE)

1. **NO AUTO-SUBMIT TO KAGGLE**:
   - DILARANG KERAS menjalankan `kaggle competitions submit` secara otomatis.
   - Selesaikan pipeline hingga Stage 5 (pembuatan paket `submissions/sub_05_20261125_v4_grand_stack/` + laporan audit verifikasi lengkap), lalu **BERHENTI dan TUNGGU PERINTAH EKSPLISIT DARI USER**.
2. **DISK & ENVIRONMENT DISCIPLINE**:
   - Partisi root (`/`) tersisa kritis (~1.7–2.2 GB). **DILARANG `pip install torch`** atau menulis file dataset/bobot ke `/`.
   - Gunakan selalu virtual environment Python yang sudah ada: `/home/rasyaarya/.venvs/ml/bin/python` (16 CPU threads, 19 GB RAM, paket: `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `polars 2.1.0`, `duckdb 2.0.1`, `scipy 1.18.1`, `sklearn 1.9.1`).
   - Seluruh file `.parquet`, `.npy`, dan checkpoint bobot wajib disimpan di `data/processed/` (`/mnt/windows/datavidia_data/processed`, 87 GB free).
3. **ZERO TARGET LEAKAGE & TRANSFER INTEGRITY**:
   - DILARANG mengagregasi kolom blacklist (`inv_has_klaim`, `sc_avg_qual`, `sc_rate_manual`, `declared_value`, `distance_km`, `weight_kg`, dll.) berdasarkan `customer_id`.
   - Hanya 5 kolom transfer-verified yang diizinkan untuk agregasi customer: `is_cod`, `inv_base_days`, `jumlah_catatan`, `sc_cnt_upaya`, `flag_alamat_baru`.
   - Seluruh Target Encoding wajib Out-of-Fold (OOF) pada 5-Fold Stratified CV (`SEED = 42`).
4. **ROW ALIGNMENT DETERMINISM (BUG-FREE GUARANTEE)**:
   - Setiap query SQL Train dan Test wajib diakhiri dengan `ORDER BY s_base.shipment_id`.
   - Matriks probabilitas dan file submission wajib direkonsiliasi via `shipment_id` merge (jangan pernah berasumsi positional index sama dengan `sample_submission.csv`).
5. **DETERMINISTIC REPRODUCIBILITY (ATURAN GUIDEBOOK #7)**:
   - Notebook deliverable pada mode offline (`TRAIN_MODE = False`) harus memuat bobot dari `./models/` dan menghasilkan prediksi yang **100.00% byte-exact (MD5 match)** dengan `submission.csv`.

---

## 1. STRUKTUR ORKESTRASI & EKSEKUTOR (MODE LANGSUNG ANTIGRAVITY)

Mulai fase ini, sistem beralih sepenuhnya ke **Single Direct Executor (Antigravity Only)**:
* **Antigravity**:
  * Bertindak ganda sebagai **Arsitek Riset** sekaligus **Eksekutor Teknis Langsung**.
  * Menulis kode modular di `src/`, mengeksekusi skrip komputasi menggunakan terminal commands langsung (`run_command`), mengaudit log proses, mengevaluasi Go/No-Go gate, dan memaketkan artefak submission.
  * Menghilangkan latensi komunikasi delegasi OpenCode CLI untuk efisiensi eksekusi penuh menjelang deadline.
* **Human Operator (User)**:
  * Pemegang keputusan tertinggi: memberikan otorisasi final sebelum submission diunggah ke Kaggle.

---

## 2. ROADMAP PHASE 4 (V4 GRAND STACK: STAGE 0 $\to$ STAGE 5)

```text
Stage 0: Clean-Room Baseline & Adversarial Audit [SELESAI]
   │
   ▼
Stage 1: Base Table V4 & Advanced Target Encoding (Residual CG + Hierarchical CBM) [SELESAI]
   │
   ▼
Stage 2: Features V4 & Fold-0 Ablation Gate [SEDANG BERJALAN]
   │
   ▼
Stage 3: 5-Fold Diverse Model Zoo Training (LGBM, LGBM-ET, XGBoost, CatBoost) [BERIKUTNYA]
   │
   ▼
Stage 4: Temperature Calibration -> Level-2 Stacking -> Exact Macro F1 Multipliers
   │
   ▼
Stage 5: Packaging sub_05, Notebook Offline Inference 100% MD5 Match & Stop for User
```

---

### STAGE 0: Clean-Room Baseline & Adversarial Shift Audit — [STATUS: SELESAI]
- **Artefak**: `data/processed/adv_weights_train.npy` (1.243.617 float32 weights, density ratio [0.38, 2.99]).
- **Global Adversarial ROC-AUC**: `0.54033` (covariate shift Train vs Test sangat aman).
- **Yardstick Bersih Baku (`CLEAN_BASE_F0`)**:
  - Run 0A (Original V2 dengan 12 poison customer aggs): Tuned F1 `0.61189` (mirage).
  - Run 0B (Clean V2 tanpa poison aggs, 270 fitur): Tuned F1 **`0.60108`** (Yardstick Bersih).

---

### STAGE 1: Complete Base Table & Advanced Target Encoding — [STATUS: SELESAI]
- **Artefak**:
  - `data/processed/base_train_v4.parquet` (1.243.617 baris, 215 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/base_test_v4.parquet` (362.245 baris, 215 kolom, strictly `ORDER BY shipment_id`)
  - `data/processed/te_train_v4.parquet` & `te_test_v4.parquet` (100 kolom TE)
  - `data/processed/oof_stage1_noid.npy` & `test_stage1_noid.npy` (shape 1.243.617 $\times$ 7 & 362.245 $\times$ 7)
- **Go/No-Go Gate Stage 1**:
  - Baseline Stage-1 No-ID Macro F1: `0.49008`
  - Residual TE (Joint Sparse Ridge CG solver) Macro F1: `0.52668`
  - **Delta Peningkatan**: **`+0.03660`** (Lulus gate $\ge +0.0300$, `gate_passed: true`).

---

### STAGE 2: Features V4 & Fold-0 Ablation Gate — [STATUS: SEDANG BERJALAN]
- **Pembuatan Fitur (`src/features_v4.py`)**:
  - Menghasilkan `train_features_v4.parquet` (1.243.617 baris, 416 fitur) dan `test_features_v4.parquet` (362.245 baris).
  - Menggabungkan 5 whitelisted customer aggs, courier/hub shift-robust aggs, entity pair interactions, Bipartite TruncatedSVD embeddings (customer-hub 16-d & courier-package 8-d + cosine affinities), serta 100 fitur Hierarchical/Residual TE.
  - Zero poison customer aggs (assertion pass).
- **Ablasi Fold 0 (`src/ablation_v4_fold0.py`)**:
  - Abl-1 (Base + Whitelisted Cust): Tuned F1 `0.59792` (LogLoss `0.82711`)
  - Abl-2 (Abl-1 + Hierarchical CBM TE): Tuned F1 `0.59785` (LogLoss `0.82659`)
  - Abl-3 (Abl-2 + Joint Sparse Ridge Residual TE): Tuned F1 `0.59867` (LogLoss `0.82364`)
  - Abl-4 (Abl-3 + Bipartite SVD & Pair Interactions, 416 fitur): Sedang berjalan.
  - Abl-5 (Adversarial sample weight): Antre.
  - Abl-6 (Logit-Adjusted CE): Antre.
  - Output: Mengunci `data/processed/v4_selected_features.json`.

---

### STAGE 3: 5-Fold Diverse Model Zoo Training — [BERIKUTNYA, LANGSUNG DIEKSEKUSI ANTIGRAVITY]
Antigravity akan mengeksekusi langsung 4 keluarga model secara 5-Fold Stratified CV (`SEED = 42`):
1. **LightGBM V4 Standard (`src/train_lgbm_v4.py`)**: `lr=0.04`, `leaves=63`, `colsample=0.65`, `subsample=0.8`.
   - Output: `oof_lgbm_v4.npy`, `test_lgbm_v4.npy`, `models/lgbm_v4/`.
2. **LightGBM V4 Deep-Diversity / ExtraTrees (`src/train_lgbm_v4_et.py`)**: `extra_trees=True`, `leaves=127`, `colsample=0.50`, `seed=142`.
   - Output: `oof_lgbm_v4_div.npy`, `test_lgbm_v4_div.npy`, `models/lgbm_v4_div/`.
3. **XGBoost V4 Depth-Wise (`src/train_xgboost_v4.py`)**: `max_depth=7`, `lr=0.04`, `tree_method='hist'`.
   - Output: `oof_xgb_v4.npy`, `test_xgb_v4.npy`, `models/xgb_v4/`.
4. **CatBoost V4 Plain Oblivious Trees (`src/train_catboost_v4.py`)**: `depth=7`, `lr=0.06`, `iterations=2200`.
   - Output: `oof_cat_v4.npy`, `test_cat_v4.npy`, `models/cat_v4/`.

---

### STAGE 4: Kalibrasi, Level-2 Stacking & Macro-F1 Multiplier Optimization
- **Skrip**: `src/stack_and_optimize_v4.py`
- **Urutan Matematis**: Temperature Scaling $\to$ Level-2 Meta-Learner (Dirichlet Simplex / Ridge / Logistic Regression) $\to$ Nested 5-Fold Macro-F1 Multiplier Optimization ($\theta_1..\theta_7$).
- **Output**: `oof_stack_v4.npy`, `test_stack_v4.npy`, dan konfigurasi ensemble `ensemble_config.json`.

---

### STAGE 5: Isolated Packaging, Notebook Offline Inference & Verification Audit
- **Target Folder**: `submissions/sub_05_20261125_v4_grand_stack/`
  - `ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb` (Dilengkapi saklar `TRAIN_MODE = False` yang dieksekusi end-to-end).
  - `submission.csv` (Direkonsiliasi persis urutan `sample_submission.csv`).
  - `models/` (Seluruh bobot model + `ensemble_config.json`).
  - `verification_report.json` (100% MD5 byte-exact match antara keluaran notebook dan `submission.csv`, distribusi kelas, dan agreement rate 84–93% vs `sub_02`).
- **Pemberhentian Wajib**: Antigravity berhenti dan melaporkan hasil lengkap kepada User. Tidak ada submit otomatis ke Kaggle.
