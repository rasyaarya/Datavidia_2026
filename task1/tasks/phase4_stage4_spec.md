# SPESIFIKASI EKSEKUSI: STAGE 4 (CALIBRATION -> LEVEL-2 STACKING -> EXACT NESTED POST-PROCESSING)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Urutan Matematis Ketat (Anti-Pattern #10)
**Temperature Scaling Calibration** $\longrightarrow$ **Blending / Level-2 Meta-Learner** $\longrightarrow$ **Log-Multiplier Optimization**

---

## 2. Rincian Teknis Implementasi: `src/stack_and_optimize_v4.py`

### Step 4.1: Alignment & Diversity Verification
1. Load `train_features_v4.parquet` (`shipment_id, target_idx, fold, ship_month, hcbm_cust_has_hist`).
2. Load OOF dan Test probabilitas dari seluruh model yang dilatih di Stage 3:
   - `oof_lgbm_v4.npy`, `test_lgbm_v4.npy`
   - `oof_lgbm_v4_div.npy`, `test_lgbm_v4_div.npy`
   - `oof_xgb_v4.npy`, `test_xgb_v4.npy`
   - `oof_cat_v4.npy`, `test_cat_v4.npy`
   - (opsional) `oof_mlp_v4.npy`, `test_mlp_v4.npy` jika memenuhi syarat gate
3. Load anchor `sub_02` (`oof_lgbm.npy`, `oof_xgb.npy`, `test_lgbm.npy`, `test_xgb.npy`).
   - **CRITICAL**: Align anchor `sub_02` dengan `train_features_v4` menggunakan `shipment_id` mapping dari `train_features.parquet` (JANGAN pernah align dengan positional index!).
4. Cetak correlation matrix probabilitas antar model untuk membuktikan diversitas arsitektur.

### Step 4.2: Per-Model Temperature Scaling (5-Fold Nested OOF)
1. Untuk setiap model $m$:
   - Di dalam setiap fold $f$, cari skalar temperatur optimal $T_m^{(f)} \in [0.5, 2.0]$ yang meminimalkan cross-entropy log-loss pada training fold (`fold != f`):
     $$T^* = \arg\min_T \text{log\_loss}\left(y_{\text{train}}, \text{softmax}\left(\frac{\log(P_{\text{train}} + 10^{-7})}{T}\right)\right)$$
   - Terapkan $T_m^{(f)}$ pada validation fold $f$.
   - Hitung rata-rata temperatur test $T_m^* = \frac{1}{5} \sum_f T_m^{(f)}$ dan terapkan pada data Test.
2. Catat LogLoss sebelum vs sesudah temperatur scaling per model.

### Step 4.3: Level-2 Stacking & Meta-Learner Comparison (5-Fold Nested OOF)
Bandingkan 4 kandidat meta-learner secara strictly out-of-fold:
- **Kandidat A (Simplex Probability Blend)**:
  Dirichlet / SLSQP blend weights $\sum_m w_m P_m^{(T)}$ meminimalkan OOF LogLoss.
- **Kandidat B (Log-Odds Blend)**:
  $\text{softmax}(\sum_m w_m \log P_m^{(T)})$.
- **Kandidat C (Regularized Multinomial Logistic Regression)**:
  Latih `LogisticRegression(C=c, max_iter=500)` pada fitur meta:
  $\left[\log P_m^{(T)} \text{ untuk semua } m\right] + \left[\text{entropy}(P_m), \max(P_m), \text{hcbm\_cust\_has\_hist}\right]$.
  Tune $C \in \{0.005, 0.02, 0.1, 0.5\}$ secara strictly nested.
- **Kandidat D (V4 + Sub-02 Stability Blend)**:
  Pemenang {A, B, C} di-blend dengan 10%–25% probabilitas terkalibrasi `sub_02` (hanya jika OOF LogLoss dan Q4_Slice_F1 keduanya membaik).
- Simpan probabilitas ensemble pemenang:
  - `data/processed/oof_stack_v4.npy`
  - `data/processed/test_stack_v4.npy`
  - `models/stack_v4/stack_config.json`

### Step 4.4: Exact Macro-F1 Log-Multiplier Optimization (5-Fold Nested CV)
1. Optimasi 6 free parameters $\theta \in [-0.8, 0.8]^7$ dengan $\theta_3 = 0.0$ (`normal` di-anchor):
   $$\hat{y}_i = \arg\max_k \left( \log(P_{\text{stack}}(i, k) + 10^{-7}) + \theta_k \right)$$
2. Evaluasi 5-Fold Nested:
   - Di setiap fold $f$, gunakan 4 fold lainnya (`fold != f`) untuk optimasi $\theta^{(f)}$ via Coordinate Ascent + Powell polish.
   - Evaluasi out-of-fold pada fold $f$.
   - Verifikasi stabilitas $\theta^{(f)}$ di seluruh fold ($\text{std}(\theta_k) < 0.05$).
3. Parameter final untuk test: $\theta^* = \frac{1}{5} \sum_{f=0}^4 \theta^{(f)}$.
4. Laporkan 5-number diagnostic block lengkap + per-class F1 comparison vs `sub_02`.
5. Simpan `ensemble_config.json` ke `models/stack_v4/ensemble_config.json`.
