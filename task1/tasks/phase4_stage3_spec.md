# SPESIFIKASI EKSEKUSI: STAGE 3 (5-FOLD DIVERSE MODEL ZOO TRAINING)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Tujuan Stage 3
Melatih 4 model beragam (diverse model families) secara 5-Fold Stratified CV (`SEED = 42`, `folds_5stratified_seed42.parquet`) menggunakan fitur terpilih dari Stage 2 (`data/processed/v4_selected_features.json`).
Setiap model wajib menyimpan:
- OOF probabilitas: `data/processed/oof_<model>.npy` (1,243,617 x 7, float32)
- Test probabilitas: `data/processed/test_<model>.npy` (362,245 x 7, float32)
- Direktori bobot: `Datavidia_2026/models/<model>/` berisi 5 file model + `config.json` dengan laporan diagnostik 5-number:
  `LogLoss`, `Raw_F1`, `Nested_Tuned_F1`, `Q4_Slice_F1`, `LowCust_F1`.

---

## 2. Empat Model Zoo Mandatori

### 1. Model 1: LightGBM V4 Standard (`src/train_lgbm_v4.py`)
- **Tujuan**: Model baseline GBDT leaf-wise berperforma tinggi.
- **Hyperparameter**:
  - `objective='multiclass'`, `num_class=7`
  - `learning_rate=0.04`, `num_leaves=63`, `min_child_samples=60`
  - `colsample_bytree=0.65`, `subsample=0.8`, `subsample_freq=1`
  - `reg_alpha=1.0`, `reg_lambda=5.0`
  - `n_estimators=2500`, `early_stopping=60`, `random_state=42`, `n_jobs=-1`
- **Artefak**:
  - `data/processed/oof_lgbm_v4.npy`
  - `data/processed/test_lgbm_v4.npy`
  - `models/lgbm_v4/lgbm_fold_{0..4}.txt`
  - `models/lgbm_v4/config.json`

### 2. Model 2: LightGBM V4 Deep-Diversity / ExtraTrees (`src/train_lgbm_v4_et.py`)
- **Tujuan**: Model pohon yang terdekorrelasi secara struktural dari Model 1.
- **Konfigurasi**:
  - Baca `v4_selected_features.json`. Jika `use_logit_adj == True`: gunakan custom loss Logit-Adjusted CE dengan `tau = logit_adj_tau`.
  - Jika `False`: gunakan `extra_trees=True`, `num_leaves=127`, `min_child_samples=100`, `colsample_bytree=0.50`, `learning_rate=0.04`, `reg_alpha=2.0`, `reg_lambda=10.0`, `n_estimators=2500`, `early_stopping=60`, `random_state=142`.
- **Artefak**:
  - `data/processed/oof_lgbm_v4_div.npy`
  - `data/processed/test_lgbm_v4_div.npy`
  - `models/lgbm_v4_div/lgbm_div_fold_{0..4}.txt`
  - `models/lgbm_v4_div/config.json`

### 3. Model 3: XGBoost V4 Depth-Wise (`src/train_xgboost_v4.py`)
- **Tujuan**: Model depth-wise histogram GBDT untuk diversitas split tree.
- **Hyperparameter**:
  - `objective='multi:softprob'`, `num_class=7`, `eval_metric='mlogloss'`
  - `tree_method='hist'`, `max_depth=7`, `learning_rate=0.04`
  - `colsample_bytree=0.65`, `subsample=0.8`, `min_child_weight=50`
  - `reg_alpha=1.0`, `reg_lambda=5.0`
  - `n_estimators=2000`, `early_stopping_rounds=50`, `enable_categorical=True`
  - `random_state=42`, `n_jobs=-1`
- **Artefak**:
  - `data/processed/oof_xgb_v4.npy`
  - `data/processed/test_xgb_v4.npy`
  - `models/xgb_v4/xgb_fold_{0..4}.json`
  - `models/xgb_v4/config.json`

### 4. Model 4: CatBoost V4 Plain Oblivious Trees (`src/train_catboost_v4.py`)
- **Tujuan**: Oblivious symmetric decision trees yang sangat tahan terhadap overfitting dan memiliki induksi bias ortogonal dari LightGBM/XGBoost.
- **Hyperparameter & Aturan RAM/CPU**:
  - `loss_function='MultiClass'`, `boosting_type='Plain'`, `depth=7`
  - `learning_rate=0.06`, `iterations=2200`, `l2_leaf_reg=5.0`, `one_hot_max_size=10`
  - `early_stopping_rounds=60`, `random_seed=42`, `thread_count=16`, `verbose=200`
  - **ATURAN WAJIB CPU**: Kategori kardinalitas rendah/sedang (`hub_type`, `goods_category`, `promo_id`, `kota_asal`, `kota_tujuan`, `package_id`) boleh dimasukkan ke `cat_features`. **JANGAN** masukkan string `customer_id` (508k) atau `courier_id` (23.8k) ke `cat_features` CatBoost CPU karena akan memicu out-of-memory. Keduanya sudah terwakili sempurna oleh Hierarchical CBM & Sparse Ridge Residual TE!
  - Ganti nilai NaN kategorikal dengan string `"__MISSING__"`.
- **Artefak**:
  - `data/processed/oof_cat_v4.npy`
  - `data/processed/test_cat_v4.npy`
  - `models/cat_v4/cat_fold_{0..4}.cbm`
  - `models/cat_v4/config.json`

---

## 3. Evaluasi & Nested Multiplier Tuning
Untuk setiap model, hitung 5-fold Nested OOF:
1. Split 5-fold: untuk setiap fold $f$, gunakan 4 fold lainnya (`fold != f`) untuk optimasi log-multipliers $\theta \in [-0.8, 0.8]^7$ ($\theta_3 = 0.0$ anchored), lalu terapkan ke fold $f$.
2. Laporkan metrik OOF gabungan 5-fold:
   - `LogLoss`
   - `Raw_F1`
   - `Nested_Tuned_F1`
   - `Q4_Slice_F1` (pada subset `ship_month >= 10`)
   - `LowCust_F1` (pada customer dengan `count <= 1`)
3. Simpan ringkasan ke `models/<model>/config.json`.
