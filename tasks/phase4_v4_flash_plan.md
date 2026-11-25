# EXECUTION BLUEPRINT — PHASE 4 (V4 GRAND STACK): DATAVIDIA 11.0 TASK 1

> **Target Executor**: Gemini 3.8 Flash (Effort Medium)  
> **Architect / Planner**: Antigravity  
> **Team Name**: `ETS rata kiri, lomba rata kanan`  
> **Metric**: Unweighted Macro F1 (7 classes, `status_penanganan`)  
> **Current Best Verified Baseline**: `sub_02` (40% LGBM + 60% XGB, 282 features) — CV `0.61473` | Public LB **`0.59397`**  
> **Leaderboard Target**: Rank 1 (`0.62045`) $\to$ **Target Public/Private LB `> 0.625`**  
> **Deadline**: 25 Nov 2026, 23:59 WIB | **Next Kaggle Token Reset**: 25 Nov 2026, `07:00:00 WIB` (`00:00:00 UTC`)

---

## 0. HARD GUARDRAILS & INVARIANTS (ZERO TOLERANCE — READ BEFORE EXECUTING ANYTHING)

1. **NO AUTO-SUBMIT TO KAGGLE**:
   - **NEVER** run `kaggle competitions submit` automatically.
   - Complete up to Stage 5 (packaging `submissions/sub_05_20261125_v4_grand_stack/` + full audit report) and **STOP**. Wait for explicit user authorization after `07:00 WIB` (max 1 submission tomorrow unless user asks for more).
2. **DISK & PACKAGE CONSTRAINTS (`/` ONLY HAS 2.2 GB FREE!)**:
   - **NEVER** run `pip install torch` or install heavy packages on `/`. Skip PyTorch TabM/RealMLP completely.
   - Use ONLY the already-installed venv `/home/rasyaarya/.venvs/ml/bin/python`:
     `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `sklearn 1.9.1`, `scipy 1.18.1`, `polars 2.1.0`, `duckdb 2.0.1`, `optuna 5.1.0`, `pyarrow 26.0.1`.
   - Write ALL `.parquet` and `.npy` files ONLY to `/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed` (which symlinks to `/mnt/windows/datavidia_data/processed`, 88 GB free).
   - **DO NOT DELETE** existing `train_features.parquet`, `test_features.parquet`, `oof_lgbm.npy`, `test_lgbm.npy`, `oof_xgb.npy`, `test_xgb.npy` (they are our verified `sub_02` anchor).
3. **COMPETITION COMPLIANCE**:
   - NO AutoML (AutoGluon/FLAML/H2O/TPOT), NO external data, NO test pseudo-labeling.
   - `SEED = 42` everywhere. Reuse exact fold file: `data/processed/folds_5stratified_seed42.parquet`.
4. **ROW ALIGNMENT INVARIANT (CRITICAL BUG FIX FROM V2/V3)**:
   - DuckDB parallel joins have non-deterministic row ordering.
   - **ALWAYS** end every Train/Test SQL query with `ORDER BY s_base.shipment_id`!
   - **ALWAYS** align OOF/Test probability matrices across models via `shipment_id` merge, and align `submission.csv` to `sample_submission.csv` via `sample_sub[["shipment_id"]].merge(..., how="left")`.
5. **MEMORY DISCIPLINE (19 GB RAM, 16 CPU THREADS)**:
   - Cast all continuous features to `np.float32`, binary/small int flags to `np.int8`/`np.int16`.
   - Call `del ...; gc.collect()` between heavy steps and between folds.

---

## 1. EMPIRICAL ROOT-CAUSE SYNTHESIS (WHY `sub_02` HAD `-0.021` GAP & WHY `sub_03` FAILED)

Forensic audits (`forensic_audit_v20.py`, `v21.py`, and cross-row transferability test) proved 4 exact facts that govern every decision in this plan:

1. **The Poison Customer-Aggregation Trap (Cause of the `-0.02076` CV–LB Gap & `exp_trainfitted_f0` Mirage)**:
   - When correlating customer mean $X$ (from Train 80%) with row $X$ in Val (Fold 0) vs Test:
     - **5 TRANSFER-VERIFIED customer columns (`r_Test / r_Val = 0.94–1.01`) — WHITELIST**:
       `is_cod` (`+0.493 / +0.498`), `inv_base_days` (`+0.263 / +0.259`), `jumlah_catatan` (`+0.202 / +0.203`), `sc_cnt_upaya` (`+0.101 / +0.095`), `flag_alamat_baru` (`+0.052 / +0.050`).
     - **BLACKLISTED customer aggregations (`r_Val ≈ 0.000, r_Test ≈ 0.000`, yet `corr(X_partner, Y_self)` is `+0.105/+0.110` inside Train and `0.000` in Test!)**:
       `inv_has_klaim`, `inv_klaim_amt`, `sc_avg_qual`, `sc_min_qual`, `sc_rate_manual`, `sc_sum_manual`, `sc_cnt_low_qual`, `sc_avg_gap`, `sc_sum_gap`, `rt_avg_speed`, `rt_sum_durasi`, `declared_value`, `distance_km`, `weight_kg`, `inv_base_amt`, `order_to_ship_hours`.
   - **Rule**: NEVER aggregate any blacklisted column by `customer_id` (neither transductive nor train-fitted nor within-split!). They create a fake `+0.02–0.04` CV mirage on `rusak`/`retur` that transfers as `0.000` (pure noise) to Test.
   - **Exception**: `courier_id` (100% overlap) and `hub_id` (100% overlap) transfer at `95–99%` fidelity for ALL operational columns (`sc_avg_qual`, `sc_avg_gap`, `sc_rate_manual`, `rt_avg_speed`, etc.) — keep and enrich `courier_id` and `hub_id` aggregations!
2. **`te_customer_id` IS MANDATORY (`+0.1066` LB) — BUT NEEDS HIERARCHICAL + RESIDUAL DECONVOLUTION**:
   - Dropping `te_customer_id` crashed LB from `0.59397` to `0.48731`.
   - Replacing flat scalar EB (`m=1.5` to global prior) with **(a) 2-Level Hierarchical Dirichlet-Multinomial (CBM) TE (Mean + Variance)** and **(b) Joint Sparse Ridge Residual TE** (`customer + courier + hub + package` deconvolved from Stage-1 residuals) directly fixes unseen customers (`11.42%` of Test) and low-count (`n=1–2`) overfitting.
3. **Systematic Operational Covariate Shift (Train $\to$ Test)**:
   - Test has: `sc_avg_qual` `-0.051` ($d=-0.091$), `sc_min_qual` `-0.061` ($d=-0.071$), `sc_rate_manual` `+0.009` ($d=+0.050$), `sc_avg_gap` `+0.232` ($d=+0.057$), `rt_avg_speed` `-0.725` ($d=-0.048$), `ship_month` `+0.148` ($d=+0.042$, Q4 heavier).
   - **Do NOT** quantile-normalize GBDT features (anti-pattern #3). Instead, validate adversarial weighting + shift-relative features (`x / hub_mean`, z-scores) on BOTH overall OOF and **Q4 slice (`ship_month >= 10`)**.
4. **Omitted Raw Columns Found in Schema Audit**:
   - `customers.csv`: `metode_notifikasi`, `tagihan_langganan` were NEVER joined in `features.py` or `features_v3.py`!
   - `promotions.csv`: `bulan_mulai`, `bulan_akhir` were NEVER joined!
   - `scan_events.csv`: `device_type` (`scanner`, `pda`, `gerbang_otomatis`, `manual`) counts/rates AND ordered scan boundary states (`first`/`last` event, gap, quality, manual, device) were NEVER extracted!

---

## 2. STANDARD EVALUATION HARNESS (USE IN EVERY ABLATION & MODEL)

Every experiment script MUST report this exact 5-number diagnostic block on Fold 0 (for fast ablation) or Full 5-Fold OOF:
1. `LogLoss` (Multi-class log-loss — most sensitive early indicator of probability quality)
2. `Raw_F1` (Argmax Macro F1)
3. `Tuned_F1` (Out-of-sample tuned Macro F1: Half-1 tune / Half-2 eval on Fold 0; 5-Fold Nested on Full CV)
4. `Q4_Slice_F1` (Tuned Macro F1 on `ship_month >= 10` rows — covariate shift diagnostic)
5. `LowCust_F1` (Tuned Macro F1 on rows where customer has `<= 1` observation in train fold — Test cold-start diagnostic)

Class index ordering (IMMUTABLE across all scripts):
```python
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

---

## 3. PHASED EXECUTION PLAN (STAGES 0 → 5)

Execute stages strictly in order. **Do NOT skip any Go/No-Go gate.**

---

### STAGE 0: Clean-Room Baseline & Adversarial Shift Audit
- **Script**: `Datavidia_2026/src/exp0_audit_and_baseline.py`
- **Estimated Time**: ~8–10 minutes
- **Objective**: Establish the honest, poison-free Fold 0 yardstick and quantify exact Adversarial Validation AUC per feature.
- **Exact Steps**:
  1. Load `train_features.parquet` and `test_features.parquet`.
  2. **Adversarial Validation (Train=0 vs Test=1)**:
     - Fit a fast 3-fold LightGBM (`n_estimators=200, lr=0.1, num_leaves=31, random_state=42`) on all numeric+cat features (excluding IDs, `fold`, `target_idx`, `status_penanganan`, and `te_*`).
     - Print Global ROC-AUC and Top-20 features by gain (plus single-feature AUC for top 20).
     - Save `adv_weights_train.npy` = clipped density ratio $w_i = \text{clip}\!\left(\frac{q_i}{1 - q_i} \cdot \frac{N_{\text{train}}}{N_{\text{test}}}, 0.3, 3.0\right)$, normalized to `mean(w) = 1.0`, into `data/processed/adv_weights_train.npy`.
  3. **Clean Fold 0 Yardstick**:
     - Define `POISON_CUST_PREFIXES` = `customer_id_mean_` / `customer_id_diff_` for all blacklisted columns (`inv_has_klaim`, `inv_klaim_amt`, `declared_value`, `distance_km`, `sc_avg_qual`, `weight_kg`). Also drop `customer_id_count` if its adversarial AUC > 0.65 (check!).
     - Run LightGBM on Fold 0 (`n_estimators=800, lr=0.06, num_leaves=63, min_child_samples=50, colsample_bytree=0.75, subsample=0.8, random_state=42, early_stopping=40`) on:
       - **Run 0A**: Original V2 (`train_features.parquet` as-is)
       - **Run 0B**: Clean V2 (poison `customer_id_mean_*` / `customer_id_diff_*` REMOVED; only 5 whitelisted customer aggs + `te_customer_id` kept)
     - Print the full 5-number diagnostic block for both 0A and 0B, plus per-class F1.
- **Expected Outcome & Gate**:
  - Expect 0B CV to be slightly lower than 0A on `rusak`/`retur` (~`-0.005` to `-0.015`) — **THIS IS EXPECTED AND HEALTHY** because the fake non-transferable mirage is removed! **0B becomes our true clean baseline (`CLEAN_BASE_F0`)** for all subsequent V4 ablations.
  - Print exact `CLEAN_BASE_F0` numbers and record them before proceeding to Stage 1.

---

### STAGE 1: Complete Base Table + Stage-1 No-ID Model + Hierarchical CBM & Sparse Ridge Residual TE
- **Scripts**:
  1. `Datavidia_2026/src/build_base_v4.py` (~3 min)
  2. `Datavidia_2026/src/build_te_v4.py` (~18–22 min)
- **Objective**: Build the deterministic, lossless base relational table (including all newly discovered omitted columns), then construct the two highest-leverage TE families from `research_report_2026-11-24.md`: **2-Level Hierarchical Dirichlet-Multinomial (CBM) TE** and **Joint Sparse Ridge Residual TE**.

#### Step 1.1: `src/build_base_v4.py` $\to$ `data/processed/base_train_v4.parquet` & `base_test_v4.parquet`
- **CRITICAL**: Both SQL queries MUST end with `ORDER BY s_base.shipment_id`!
- Include ALL V2 + V3 DuckDB SQL pivots **PLUS these newly discovered omitted columns**:
  1. From `customers.csv`: `c.metode_notifikasi as cust_notif`, `c.tagihan_langganan as cust_sub_bill`.
  2. From `promotions.csv`: `pr.bulan_mulai as prm_start_m`, `pr.bulan_akhir as prm_end_m`.
     - Derived: `prm_is_valid_month` (`1` if `is_promo==1` and `ship_month` is inside `[prm_start_m, prm_end_m]` handling wrap-around when `prm_start_m > prm_end_m`, else `0`).
  3. From `scan_events.csv` (use `row_number() OVER ()` before grouping to preserve exact CSV sequence order!):
     - Existing V3 aggs (`sc_n_scans`, `sc_sum_gap`, `sc_avg_gap`, `sc_max_gap`, `sc_min_gap`, `sc_std_gap`, `sc_avg_qual`, `sc_min_qual`, `sc_max_qual`, `sc_std_qual`, `sc_sum_manual`, `sc_rate_manual`, all 6 `sc_cnt_*`, `sc_cnt_low_qual`, `sc_has_selesai`, `sc_has_upaya`).
     - **NEW Device features**: `sc_n_device_types = count(DISTINCT device_type)`, `sc_cnt_dev_scanner`, `sc_cnt_dev_pda`, `sc_cnt_dev_gate` (`gerbang_otomatis`), `sc_cnt_dev_manual` (`manual`), plus rates (`cnt / sc_n_scans`).
     - **NEW Ordered Boundary features** (via DuckDB `arg_min(col, seq_id)` and `arg_max(col, seq_id)`):
       - `sc_first_event`, `sc_last_event`, `sc_first_gap`, `sc_last_gap`, `sc_first_qual`, `sc_last_qual`, `sc_last_manual`, `sc_last_device`.
       - `sc_qual_trend = sc_last_qual - sc_first_qual`, `sc_gap_trend = sc_last_gap - sc_first_gap`.
       - `sc_last_is_selesai = (sc_last_event == 'selesai')`, `sc_last_is_upaya = (sc_last_event == 'upaya_antar')`.
  4. From `route_segments.csv`:
     - All V3 pivots + per-segment physics: `rt_s1_speed`, `rt_s2_speed`, `rt_s3_speed` (`jarak / (durasi + 0.01)`), `rt_s1_cost_per_km`, `rt_s2_cost_per_km`, `rt_s3_cost_per_km`, `rt_last_seg_durasi` (durasi of highest `urutan`), `rt_last_seg_speed`.
  5. From `invoices.csv`:
     - All V3 pivots (`inv_base_*`, `inv_klaim_*`, `inv_has_klaim`, `inv_disc_is_null`, `inv_net_amt`, `inv_disc_ratio`, `inv_base_to_decl`, `inv_klaim_to_decl`, `inv_klaim_to_base`, `inv_days_diff`, `inv_base_to_pkg_cost`).
  6. Exclude the 6 confirmed Gaussian noise columns (`skor_prioritas_kirim`, `indeks_rute_sekunder`, `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`).
  7. Keep ALL V2/V3 domain interaction ratios (`damage_vs_fail_index`, `lost_vs_return_when_claim`, `courier_vs_customer_fault_ratio`, `cust_address_risk`, `courier_risk_index`, `hub_congestion_index`, `hub_load_per_auto`, contextual `rel_*_by_*` ratios).
  8. Save `base_train_v4.parquet` and `base_test_v4.parquet` (verify `len(train)==1243617`, `len(test)==362245`, strictly sorted by `shipment_id`).

#### Step 1.2: `src/build_te_v4.py` $\to$ `data/processed/te_train_v4.parquet` & `te_test_v4.parquet`
Compute **THREE** orthogonal OOF Target Encoding blocks (strictly using `folds_5stratified_seed42.parquet`; Train = 5-fold OOF; Test = 100% Train):

1. **Block TE-A: 5-Fold Stage-1 "No-Entity-ID" LightGBM (`oof_stage1_noid.npy`, `test_stage1_noid.npy`)**:
   - Features: ALL columns in `base_train_v4.parquet` EXCEPT `shipment_id, status_penanganan, target_idx, fold, customer_id, courier_id, hub_id, kota_asal, kota_tujuan`.
   - Hyperparams: `objective='multiclass', num_class=7, learning_rate=0.06, num_leaves=63, min_child_samples=60, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, n_estimators=900, early_stopping=35, random_state=42, n_jobs=-1`.
   - Save `oof_stage1_noid.npy` (1243617 × 7) and `test_stage1_noid.npy` (362245 × 7).
   - Compute residual matrix on Train: `R = Y_onehot - oof_stage1_noid` (shape `1243617 × 7`, float32).

2. **Block TE-B: Joint Sparse Ridge Residual Target Encoding (Deconvolved Random Effects)**:
   - Build vocabulary maps across Train+Test for 4 entity columns: `customer_id`, `courier_id`, `hub_id`, `package_id` (plus interaction key `cust_hub_key`? NO — keep 4 clean additive entities first to avoid overfitting!).
   - Let $P = N_{\text{cust}} + N_{\text{cour}} + N_{\text{hub}} + N_{\text{pkg}} \approx 600,000$.
   - Build CSR indicator matrix $\mathbf{Z}$ (4 ones per row) for Train and Test.
   - Diagonal ridge penalty vector $\boldsymbol{\lambda}$:
     - `customer_id`: $\lambda = 3.0$
     - `courier_id`: $\lambda = 10.0$
     - `hub_id`: $\lambda = 20.0$
     - `package_id`: $\lambda = 30.0$
   - For each fold $f \in \{0..4\}$ (fitting on `fold != f`, predicting on `fold == f`) AND once on 100% Train (predicting on Test):
     - Form $A = Z_{\text{tr}}^\top Z_{\text{tr}} + \text{diag}(\boldsymbol{\lambda})$ (sparse symmetric positive definite, ~5M nnz).
     - For each class $k \in \{0..6\}$, solve $A \mathbf{u}_k = Z_{\text{tr}}^\top \mathbf{r}_{\text{tr}, k}$ via `scipy.sparse.linalg.cg(A, rhs, rtol=1e-5, maxiter=150)` (takes ~1–2s per class!).
     - Extract per-row entity effects on val/test:
       - `res_te_cust_0..6`, `res_te_cour_0..6`, `res_te_hub_0..6` (21 cols)
       - `res_te_sum_0..6 = res_te_cust_k + res_te_cour_k + res_te_hub_k + res_te_pkg_k` (7 cols)
       - `res_stage1_plus_te_0..6 = np.clip(p_stage1_k + res_te_sum_k, 1e-5, 1.0)` (renormalized to sum=1, 7 cols!)
       - `res_te_cust_l2 = sqrt(sum_k res_te_cust_k^2)` (1 col — magnitude of customer latent anomaly).
   - **Sanity check**: Verify `f1_score(y_train, res_stage1_plus_te.argmax(1), average='macro')` beats `f1_score(y_train, oof_stage1_noid.argmax(1), average='macro')` by at least `+0.03`!

3. **Block TE-C: 2-Level Hierarchical Dirichlet-Multinomial (CBM) TE (Mean + Variance)**:
   - Compute strictly OOF (5-fold for Train; 100% Train for Test):
     - **Level 1 priors**:
       - `seg_prior`: `(cust_segment, cust_addr_qual)` smoothed to global prior ($m=50$).
       - `hub_type_prior`: `hub_type` smoothed to global prior ($m=50$).
       - `hub_prior`: `hub_id` smoothed to `hub_type_prior` ($m=20$).
     - **Level 2 posteriors (Mean + CBM Uncertainty Variance)**:
       - `customer_id` shrunk to `seg_prior` at **2 smoothing scales**:
         - Sharp ($m = 2.0$): `hcbm_cust_m2_0..6` + `hcbm_cust_m2_entropy` + `hcbm_cust_m2_max` + `hcbm_cust_m2_var_sum` ($\sum_k \frac{\hat{p}_k(1-\hat{p}_k)}{N_c + m + 1}$)
         - Smooth ($m = 10.0$): `hcbm_cust_m10_0..6`
         - Also `hcbm_cust_has_hist = (N_c > 0).astype(np.int8)` (binary flag — safer than raw count under 80% vs 100% fold scaling!).
       - `courier_id` shrunk to **`hub_prior`** ($m = 10.0$): `hcbm_cour_0..6` + `hcbm_cour_entropy` + `hcbm_cour_var_sum`.
       - `hub_id` shrunk to `hub_type_prior` ($m = 20.0$): `hcbm_hub_0..6` + `hcbm_hub_entropy`.
       - `package_id` ($m=50$), `kota_asal` ($m=50$), `kota_tujuan` ($m=50$) shrunk to global prior.
     - **Composite Log-Odds Prior** (7 cols):
       - `comp_logodds_k = log(hcbm_cust_m2_k + 1e-6) + log(hcbm_cour_k + 1e-6) + log(hcbm_hub_k + 1e-6) - 2 * log(global_prior_k + 1e-6)`
   - Save `te_train_v4.parquet` and `te_test_v4.parquet` (including `shipment_id` for alignment!).

---

### STAGE 2: Transfer-Safe Behavioral Aggregations, Bipartite SVD & Fold-0 Ablation Gate
- **Scripts**:
  1. `Datavidia_2026/src/features_v4.py` (~8–10 min) $\to$ builds `train_features_v4.parquet` & `test_features_v4.parquet`
  2. `Datavidia_2026/src/ablation_v4_fold0.py` (~15 min) $\to$ runs mandatory Fold-0 Go/No-Go ablation!

#### Step 2.1: `src/features_v4.py` Feature Blocks
Start from `base_train_v4.parquet` + `base_test_v4.parquet`, concatenate for **label-free** transductive feature blocks ONLY:
1. **Whitelisted Customer Behavioral Aggregations (ONLY 5 Transfer-Verified Columns!)**:
   - `CUST_WHITELIST = ['is_cod', 'inv_base_days', 'jumlah_catatan', 'sc_cnt_upaya', 'flag_alamat_baru']`
   - For each col `c`: compute transductive (`train+test`) `customer_id_mean_{c}`, `customer_id_std_{c}`, `customer_id_diff_{c} = x - mean`, `customer_id_z_{c} = (x - mean) / (std + 1e-3)`.
   - **STRICT CHECK**: Assert that ZERO blacklisted columns (`inv_has_klaim`, `sc_avg_qual`, `sc_rate_manual`, `declared_value`, `distance_km`, `weight_kg`, etc.) have `customer_id_` aggregations!
2. **Full Courier & Hub Behavioral Aggregations (Shift-Robust Mean, Std, Diff, Z-Score, Ratio)**:
   - `courier_id`: `['sc_avg_qual', 'sc_min_qual', 'sc_rate_manual', 'sc_cnt_upaya', 'sc_sum_gap', 'sc_avg_gap', 'rt_sum_durasi', 'rt_avg_speed', 'rt_n_seg', 'distance_km', 'declared_value', 'inv_has_klaim', 'inv_base_days', 'jumlah_catatan']` $\to$ mean, diff, z-score + `courier_id_count`.
   - `hub_id`: `['sc_avg_gap', 'sc_sum_gap', 'sc_avg_qual', 'sc_rate_manual', 'rt_sum_durasi', 'rt_overall_speed', 'rt_avg_speed', 'inv_base_days', 'inv_has_klaim', 'declared_value', 'order_to_ship_hours']` $\to$ mean, diff, z-score, ratio (`x / (mean + 1e-3)`) + `hub_id_count`.
3. **Entity Pair Interactions (Transductive, Shift-Safe)**:
   - `(customer_id, hub_id)`: `cust_hub_pair_cnt`, `cust_hub_share = cust_hub_pair_cnt / (cust_total_cnt + 1e-5)` (measures whether customer usually ships through this hub or an unusual hub!).
   - `(hub_id, package_id)`: count + mean `rt_sum_durasi`, `sc_sum_gap`, `inv_base_days` + diff from pair mean.
   - `(hub_id, goods_category)`: count + mean `sc_avg_qual`, `inv_has_klaim` + diff from pair mean.
   - `(courier_id, goods_category)`: count + mean `sc_avg_qual`, `sc_cnt_upaya`.
4. **Bipartite Graph `TruncatedSVD` Embeddings (Transductive `train+test`, `SEED=42`)**:
   - Matrix 1: `customer_id × hub_id` (573k × 654, entries = `log1p(count)`), apply `TruncatedSVD(n_components=16, random_state=42)`.
     - Attach 16 customer embedding cols (`svd_ch_0..15`, float32) AND row-wise dot product / cosine similarity between customer's 16-d vector and the shipment's hub 16-d right-singular vector (`svd_ch_affinity`)!
   - Matrix 2: `courier_id × package_id` (23.8k × 62, entries = `log1p(count)`), `TruncatedSVD(n_components=8, random_state=42)` $\to$ `svd_cp_0..7` + `svd_cp_affinity`.
5. **Merge `te_train_v4.parquet` / `te_test_v4.parquet` strictly on `shipment_id`**.
6. Cast object/string columns (except `shipment_id`, `status_penanganan`) to `category`, float64 $\to$ float32, verify zero `inf`, verify `ORDER BY shipment_id`, save to `data/processed/train_features_v4.parquet` and `test_features_v4.parquet`.

#### Step 2.2: Mandatory Fold-0 Ablation Gate (`src/ablation_v4_fold0.py`)
Run 6 fast Fold-0 LightGBM probes (`n_estimators=800, lr=0.06, num_leaves=63, early_stopping=40, random_state=42`) and print the 5-number diagnostic table:
- **Abl-1**: `base_v4` (with newly added scan boundary/device + omitted customer/promo cols) + clean whitelisted behavioral aggs + standard TE (compare directly vs `CLEAN_BASE_F0` from Stage 0!).
- **Abl-2**: `Abl-1` + **2-Level Hierarchical CBM TE** (replacing flat TE).
- **Abl-3**: `Abl-2` + **Joint Sparse Ridge Residual TE** (`res_te_*`).
- **Abl-4**: `Abl-3` + **Entity Pair Interactions + Bipartite TruncatedSVD**.
- **Abl-5**: Best of {Abl-1..4} + **Adversarial `sample_weight`** (from `adv_weights_train.npy`, clipped `[0.3, 3.0]`) — **ONLY KEEP if `Q4_Slice_F1` improves AND overall `Tuned_F1` does NOT drop by >0.001!**
- **Abl-6**: Best of {Abl-1..5} + **Logit-Adjusted Cross-Entropy Custom Objective** (Menon et al. 2021, $\tau \in \{0.3, 0.5\}$: add $\tau \log \pi_k$ to logits inside softmax gradient/hessian) — **ONLY KEEP if `Tuned_F1` beats standard multiclass by ≥ `+0.0010`!**

- **HARD GO/NO-GO GATE**:
  - Select the winning feature subset `FINAL_V4_FEATS` (dropping any block that hurt Fold 0 `Tuned_F1` or `LogLoss` or `Q4_Slice_F1`) and save it to `data/processed/v4_selected_features.json` along with `{use_adv_weights: bool, use_logit_adj: bool, logit_adj_tau: float}`!
  - Run a quick Adversarial Validation AUC check on `FINAL_V4_FEATS` to confirm no leaked split/count artifact crept in.

---

### STAGE 3: 5-Fold Diverse Model Zoo Training (4 Distinct Model Families)
Train ALL models on the exact `FINAL_V4_FEATS` and `folds_5stratified_seed42.parquet` (`SEED = 42`). Each script MUST save:
- `data/processed/oof_<model>.npy` (1243617 × 7, float32, aligned to `train_features_v4.parquet` order)
- `data/processed/test_<model>.npy` (362245 × 7, float32, aligned to `test_features_v4.parquet` order)
- `Datavidia_2026/models/<model>/` (all 5 fold model files + `config.json` with exact `feat_cols`, OOF LogLoss, Raw F1, Nested Tuned F1, Q4 F1, LowCust F1).

1. **Model 1 — LightGBM V4 Standard (`src/train_lgbm_v4.py`, ~22 min)**
   - Params: `objective='multiclass', num_class=7, learning_rate=0.04, num_leaves=63, min_child_samples=60, colsample_bytree=0.65, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=5.0, n_estimators=2500, early_stopping=60, random_state=42, n_jobs=-1`.
   - Outputs: `oof_lgbm_v4.npy`, `test_lgbm_v4.npy`, `models/lgbm_v4/lgbm_fold_{0..4}.txt`.

2. **Model 2 — LightGBM V4 ExtraTrees / Deep-Diversity (`src/train_lgbm_v4_et.py`, ~22 min)**
   - If Abl-6 (Logit-Adjusted CE) was **GO** in Stage 2: train this with Logit-Adjusted custom objective (`tau=best_tau`).
   - Otherwise: train with `extra_trees=True, num_leaves=127, min_child_samples=100, colsample_bytree=0.50, learning_rate=0.04, reg_alpha=2.0, reg_lambda=10.0, n_estimators=2500, early_stopping=60, random_state=142` (strong structural decorrelation from standard leaf-wise GBDT!).
   - Outputs: `oof_lgbm_v4_div.npy`, `test_lgbm_v4_div.npy`, `models/lgbm_v4_div/lgbm_div_fold_{0..4}.txt`.

3. **Model 3 — XGBoost V4 Depth-Wise (`src/train_xgboost_v4.py`, ~50–65 min)**
   - Params: `objective='multi:softprob', num_class=7, tree_method='hist', max_depth=7, learning_rate=0.04, colsample_bytree=0.65, subsample=0.8, min_child_weight=50, reg_alpha=1.0, reg_lambda=5.0, n_estimators=2000, early_stopping_rounds=50, enable_categorical=True, random_state=42, n_jobs=-1`.
   - Outputs: `oof_xgb_v4.npy`, `test_xgb_v4.npy`, `models/xgb_v4/xgb_fold_{0..4}.json`.

4. **Model 4 — CatBoost V4 Plain Oblivious Trees (`src/train_catboost_v4.py`, ~55–75 min)**
   - Params: `loss_function='MultiClass', boosting_type='Plain', depth=7, learning_rate=0.06, iterations=2200, l2_leaf_reg=5.0, one_hot_max_size=10, early_stopping_rounds=60, random_seed=42, thread_count=16, verbose=200`.
   - **CRITICAL RAM/SPEED RULE**: Pass low/medium-cardinality categoricals + `hub_id`, `package_id`, `promo_id`, `kota_asal`, `kota_tujuan` as `cat_features` (native CatBoost CTR!). **DO NOT** pass raw `customer_id` (508k) or `courier_id` (23.8k) strings to CatBoost CPU — keep them out of `cat_features` (they are already encoded via Hierarchical CBM + Sparse Ridge Residual TE!).
   - Fill categorical NaNs with `"__MISSING__"` cast to `str`.
   - Outputs: `oof_cat_v4.npy`, `test_cat_v4.npy`, `models/cat_v4/cat_fold_{0..4}.cbm`.

5. **Model 5 (Bonus Non-Tree Diversity — ~12 min): Standardized `MLPClassifier` (`src/train_mlp_v4.py`)**
   - Uses `sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu', alpha=1e-3, batch_size=2048, learning_rate_init=1e-3, max_iter=25, early_stopping=True, n_iter_no_change=5, random_state=42)` wrapped in `Pipeline([SimpleImputer('median'), StandardScaler(), MLPClassifier])` on numeric V4 features (no PyTorch needed, runs cleanly on 16 CPU threads!).
   - **Gate**: Only include Model 5 in Stage 4 ensemble if its 5-Fold OOF Raw Macro F1 ≥ `0.575` AND adding it reduces ensemble OOF LogLoss!
   - Outputs: `oof_mlp_v4.npy`, `test_mlp_v4.npy`, `models/mlp_v4/mlp_fold_{0..4}.pkl`.

---

### STAGE 4: Calibration $\to$ Level-2 Stacking $\to$ Exact Nested Macro-F1 Post-Processing
- **Script**: `Datavidia_2026/src/stack_and_optimize_v4.py` (~10–15 min)
- **Strict Mathematical Order (Anti-Pattern #10)**: **Calibration $\to$ Blending/Stacking $\to$ Threshold Optimization**

1. **Step 4.1 — Alignment Verification**:
   - Load `train_features_v4.parquet` (`shipment_id, target_idx, fold, ship_month, hcbm_cust_has_hist`) and `test_features_v4.parquet` (`shipment_id, hcbm_cust_has_hist`).
   - Also load `sub_02` verified anchor (`oof_lgbm.npy`, `oof_xgb.npy`, `test_lgbm.npy`, `test_xgb.npy`) — **ALIGNED BY `shipment_id`** via `train_features.parquet` / `test_features.parquet` (NEVER by positional index!).
   - Print pairwise prediction correlation matrix across all models (confirm diversity: CatBoost & MLP should have lower correlation with LGBM/XGB!).

2. **Step 4.2 — Per-Model Temperature Scaling (5-Fold Nested OOF)**:
   - For each model $m$: inside each fold, fit scalar $T_m^{(f)} \in [0.5, 2.0]$ via `scipy.optimize.minimize_scalar` minimizing `log_loss(y_tr, softmax(log(P_tr + 1e-7) / T))`.
   - Apply $T_m^{(f)}$ to val fold $f$, and mean $T_m^*$ to test. Record LogLoss before vs after.

3. **Step 4.3 — Level-2 Meta-Learner Comparison (5-Fold Nested OOF)**:
   Compare 4 candidates strictly out-of-fold on BOTH LogLoss and Macro F1:
   - **Cand A**: Simplex Probability Weighted Blend ($\sum_m w_m P_m$, Dirichlet/SLSQP minimizing OOF LogLoss).
   - **Cand B**: Global Log-Odds (Logit) Blend ($\text{softmax}(\sum_m w_m \log P_m)$).
   - **Cand C**: Regularized Multinomial `LogisticRegression(C=c, max_iter=500)` meta-learner on `[log(P_m) for all m] + [entropy(P_m), max(P_m), hcbm_cust_has_hist]` (tune $C \in \{0.005, 0.02, 0.1, 0.5\}$ strictly nested!).
   - **Cand D**: Best of {A, B, C} **plus** 10–25% stability blend with verified `sub_02` anchor (ONLY include if nested OOF LogLoss AND Q4_Slice_F1 both improve!).
   - Save winning `oof_stack_v4.npy`, `test_stack_v4.npy`, and meta-learner artifacts (`models/stack_v4/`).

4. **Step 4.4 — Exact Macro-F1 Log-Multiplier Optimization (5-Fold Nested CV)**:
   - Optimize 6 free log-multipliers $\theta \in [-0.8, 0.8]^7$ with $\theta_3 = 0.0$ (`normal` anchored):
     $$\hat{y}_i = \arg\max_k \left( \log(P_{\text{stack}}(i, k) + 10^{-7}) + \theta_k \right)$$
   - Inside each fold $f$ (fit on `fold != f`, evaluate on `fold == f`):
     1. Fast warm-start via 3 passes of Coordinate Ascent on $\theta_k$.
     2. Refine with `scipy.optimize.minimize(..., method='Powell')` AND cross-check with `scipy.optimize.differential_evolution(..., seed=42, maxiter=40, popsize=10, tol=1e-4)` (run on a deterministic 250k stratified subsample for speed if needed, then verify exact improvement on full 4-fold `tune_mask`, then run final Powell polish on full `tune_mask`!).
     3. Verify stability across all 5 folds (`std(theta_fold) < 0.05`) and across 2 seeds (`42` and `100`).
   - Final Test multipliers: $\theta^* = \frac{1}{5} \sum_{f=0}^4 \theta^{(f)}$ (equivalently $m^* = \exp(\theta^*)$).
   - Print full 5-number diagnostic report + per-class F1 comparison vs `sub_02`!

---

### STAGE 5: Isolated Submission Packaging, True Offline-Inference Notebook & Verification Audit
- **Script**: `Datavidia_2026/src/package_sub_05.py`
- **Target Isolated Folder**: `Datavidia_2026/submissions/sub_05_20261125_v4_grand_stack/`
- **Required Deliverables**:
  ```text
  Datavidia_2026/submissions/sub_05_20261125_v4_grand_stack/
  ├─ ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb
  ├─ submission.csv
  ├─ models/
  │  ├─ lgbm_v4_fold_{0..4}.txt
  │  ├─ lgbm_v4_div_fold_{0..4}.txt
  │  ├─ xgb_v4_fold_{0..4}.json
  │  ├─ cat_v4_fold_{0..4}.cbm
  │  ├─ (optional) mlp_v4_fold_{0..4}.pkl
  │  ├─ meta_stack_v4.pkl (if LogisticRegression meta-learner wins)
  │  └─ ensemble_config.json   # exact feat_cols, temperatures T_m, blend weights/meta, log-multipliers theta*
  └─ verification_report.json
  ```
- **CRITICAL UPGRADE TO NOTEBOOK REPRODUCIBILITY (Guidebook Rule #7)**:
  - When `TRAIN_MODE = False` (default), the notebook MUST **genuinely load the saved models from `./models/` and `test_features_v4.parquet`, recompute the ensemble probabilities + apply `ensemble_config.json` temperatures/weights/multipliers, write `submission_reproduced.csv`, and assert 100.00% MD5 byte-exact match with `submission.csv`**! (Do NOT just do `pd.read_csv("submission.csv")`!)
  - Execute the notebook end-to-end via `jupyter nbconvert --to notebook --execute --inplace ...` (or Python execution script) to PROVE `TRAIN_MODE = False` passes with 100% byte-exact MD5 match!
- **Mandatory Final Sanity Checks**:
  1. `len(sub) == 362,245`, columns exact `['shipment_id', 'status_penanganan']`, exact order vs `sample_submission.csv`, `0` NaNs, all values in valid 7 classes.
  2. Print class distribution comparison: `Train_GT%` vs `OOF_Tuned%` vs `Sub05_Test%` vs `Sub02_Test%`.
  3. Print exact label agreement rate between `sub_05/submission.csv` and `sub_02/submission.csv` (LB `0.59397`):
     - Healthy expected range: **84%–93%** agreement.
     - If agreement < 75%: **RED FLAG — STOP AND INVESTIGATE** (likely alignment or shift bug!).
  4. Update `Datavidia_2026/EXPERIMENTS.md` with all Stage 0–5 results.
  5. **STOP HERE. DO NOT SUBMIT TO KAGGLE.** Report the verification summary to the user and await explicit submission command after `07:00 WIB`.

---

## 4. RUNTIME & CHECKPOINT SCHEDULE (CPU 16 THREADS, 19 GB RAM)

| Stage | Scripts | Est. Wall Time | Hard Gate Before Proceeding |
|---|---|---:|---|
| **Stage 0** | `exp0_audit_and_baseline.py` | ~10 min | Record `CLEAN_BASE_F0` + Adversarial AUC table |
| **Stage 1** | `build_base_v4.py` + `build_te_v4.py` | ~22 min | Confirm `ORDER BY shipment_id` + Residual TE beats Stage-1 by ≥ `+0.03` |
| **Stage 2** | `features_v4.py` + `ablation_v4_fold0.py` | ~25 min | Lock `v4_selected_features.json`; assert ZERO blacklisted `customer_id` aggs |
| **Stage 3** | LGBM + LGBM-Div + XGB + CatBoost (+MLP) | ~2.5–3.0 hrs | Each 5-fold model beats `CLEAN_BASE_F0` & saves verified `.npy` |
| **Stage 4** | `stack_and_optimize_v4.py` | ~15 min | Stack beats best single model by ≥ `+0.002` nested OOF; `std(theta) < 0.05` |
| **Stage 5** | `package_sub_05.py` + Notebook Execute | ~10 min | 100% MD5 byte-exact offline inference + 84–93% agreement vs `sub_02` |
| **TOTAL** | End-to-End Overnight Pipeline | **~4 hours** | Ready well before `07:00 WIB` reset; **WAIT FOR USER TO SUBMIT** |
