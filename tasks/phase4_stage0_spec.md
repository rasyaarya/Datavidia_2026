# SPESIFIKASI EKSEKUSI: STAGE 0 (CLEAN-ROOM BASELINE & ADVERSARIAL SHIFT AUDIT)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Tujuan Stage 0
1. Melakukan **Adversarial Validation** (Train=0 vs Test=1) untuk mendeteksi feature yang mengalami covariate shift ekstrem.
2. Menyimpan bobot adversarial density ratio `data/processed/adv_weights_train.npy`.
3. Mengukur **Clean Fold 0 Yardstick (`CLEAN_BASE_F0`)**:
   - **Run 0A**: Original V2 (`train_features.parquet` as-is)
   - **Run 0B**: Clean V2 (membuang seluruh poison aggregations `customer_id_mean_*` / `customer_id_diff_*` dari kolom blacklist: `inv_has_klaim`, `inv_klaim_amt`, `declared_value`, `distance_km`, `sc_avg_qual`, `weight_kg`). Hanya pertahankan 5 whitelisted customer aggs + `te_customer_id_*`.
4. Menghitung dan mencatat 5-number diagnostic block:
   - LogLoss
   - Raw_F1 (Argmax)
   - Tuned_F1 (Out-of-sample: Split Fold 0 validation set menjadi Half-1 untuk tune log-multipliers via Powell/Coordinate Ascent, Half-2 untuk evaluate F1)
   - Q4_Slice_F1 (Tuned F1 pada subset `ship_month >= 10` di Half-2)
   - LowCust_F1 (Tuned F1 pada subset baris di mana customer memiliki `<= 1` observasi di train fold)
5. Simpan hasil ringkasan ke `data/processed/stage0_results.json`.

---

## 2. Implementasi File: `Datavidia_2026/src/exp0_audit_and_baseline.py`

Buat skrip `src/exp0_audit_and_baseline.py` dengan logika lengkap dan terstruktur:

```python
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features.parquet")
OUT_WEIGHTS = os.path.join(PROCESSED_DIR, "adv_weights_train.npy")
OUT_JSON = os.path.join(PROCESSED_DIR, "stage0_results.json")

CLASSES = [
    'gagal_antar_awal',      # 0
    'klaim_hilang',          # 1
    'konfirmasi_alamat',     # 2
    'normal',                # 3
    'retur_pengirim',        # 4
    'rusak_perjalanan',      # 5
    'tertunda_operasional'   # 6
]
```

### A. Bagian 1: Adversarial Validation
1. Load `train_features.parquet` dan `test_features.parquet`.
2. Drop kolom non-fitur: `shipment_id`, `status_penanganan`, `target_idx`, `fold`, `customer_id`, `courier_id`, `hub_id`, `kota_asal`, `kota_tujuan`, serta semua `te_*`.
3. Buat label `adv_y`: Train = 0, Test = 1.
4. Lakukan 3-fold Stratified CV (atau 3-fold KFold) dengan LightGBM:
   - `n_estimators=200, learning_rate=0.1, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1`.
5. Hitung OOF probability $q_i = P(\text{Test} \mid x_i)$.
6. Hitung Global ROC-AUC.
7. Hitung feature importance (gain), cetak Top-20 features.
8. Untuk Top-20 features, hitung single-feature univariate ROC-AUC.
9. Hitung density ratio untuk data Train:
   $$w_i = \text{clip}\left(\frac{q_i}{1 - q_i} \cdot \frac{N_{\text{train}}}{N_{\text{test}}}, 0.3, 3.0\right)$$
   Normalisasi sehingga $\text{mean}(w) = 1.0$.
10. Simpan `w` (array float32, panjang = len(train)) ke `OUT_WEIGHTS`.

### B. Bagian 2: Evaluasi Fold 0 (Run 0A vs Run 0B)
1. Split data Train berdasarkan kolom `fold`:
   - Train fold: `fold != 0`
   - Val fold: `fold == 0`
2. **Definisi Fitur Run 0A (Original V2)**:
   - Semua kolom numerik dan kategorikal di `train_features.parquet` kecuali `drop_cols` standard (`shipment_id, status_penanganan, target_idx, fold, customer_id, courier_id, hub_id, kota_asal, kota_tujuan`).
3. **Definisi Fitur Run 0B (Clean V2)**:
   - Dari fitur Run 0A, hapus semua kolom poison aggregations:
     `customer_id_mean_inv_has_klaim`, `customer_id_diff_inv_has_klaim`,
     `customer_id_mean_inv_klaim_amt`, `customer_id_diff_inv_klaim_amt`,
     `customer_id_mean_declared_value`, `customer_id_diff_declared_value`,
     `customer_id_mean_distance_km`, `customer_id_diff_distance_km`,
     `customer_id_mean_sc_avg_qual`, `customer_id_diff_sc_avg_qual`,
     `customer_id_mean_weight_kg`, `customer_id_diff_weight_kg`.
   - Cek juga `customer_id_count`: jika univariate adversarial AUC > 0.65, drop juga `customer_id_count`.
4. Untuk masing-masing Run 0A dan Run 0B, latih LightGBM multiclass:
   - `objective='multiclass', num_class=7, learning_rate=0.06, num_leaves=63, min_child_samples=50, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, n_estimators=800, random_state=42, n_jobs=-1`.
   - `callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)]`.
5. Evaluasi 5-number diagnostic pada Fold 0:
   - Split Val Fold 0 (menggunakan index deterministik / `train_test_split(..., test_size=0.5, stratify=y_val, random_state=42)`):
     - `val_half1`: digunakan untuk tune 6 log-multipliers $\theta \in [-0.8, 0.8]^7$ ($\theta_3 = 0.0$ anchored) memaksimalkan Macro F1 via Powell/Coordinate Ascent.
     - `val_half2`: digunakan untuk evaluasi honest out-of-sample:
       - `LogLoss`: `log_loss(y_half2, p_half2)`
       - `Raw_F1`: `f1_score(y_half2, np.argmax(p_half2, axis=1), average='macro')`
       - `Tuned_F1`: `f1_score(y_half2, np.argmax(np.log(p_half2 + 1e-7) + theta, axis=1), average='macro')`
       - `Q4_Slice_F1`: Tuned F1 pada mask `ship_month >= 10` di `val_half2`.
       - `LowCust_F1`: Hitung frekuensi `customer_id` di `train_fold` (`fold != 0`). Cari mask baris di `val_half2` di mana `customer_id` memiliki `<= 1` pengiriman di `train_fold`. Hitung Tuned F1 pada mask ini.
   - Cetak per-class F1 pada `val_half2`.
6. Simpan seluruh ringkasan metrik Run 0A dan Run 0B ke `OUT_JSON`.

---

## 3. Instruksi Eksekusi
Jalankan skrip menggunakan:
```bash
/home/rasyaarya/.venvs/ml/bin/python Datavidia_2026/src/exp0_audit_and_baseline.py
```
Pastikan seluruh output diagnostic tercetak jelas di terminal dan file `data/processed/adv_weights_train.npy` serta `data/processed/stage0_results.json` terbuat secara valid.

