# SPESIFIKASI EKSEKUSI: STAGE 2 (TRANSFER-SAFE BEHAVIORAL AGGS, BIPARTITE SVD & FOLD-0 ABLATION GATE)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Tujuan Stage 2
1. Menghasilkan feature matrix akhir V4:
   - `src/features_v4.py` $\to$ `data/processed/train_features_v4.parquet` & `data/processed/test_features_v4.parquet`
   - Menggabungkan `base_*_v4.parquet` dengan:
     - 5 transfer-verified whitelisted customer aggs (MEAN, STD, DIFF, Z-SCORE)
     - Courier & Hub shift-robust behavioral aggregations (MEAN, STD, DIFF, Z-SCORE, RATIO)
     - Shift-safe Entity Pair Interactions
     - Bipartite Graph TruncatedSVD embeddings (`customer_id x hub_id` 16-d, `courier_id x package_id` 8-d) + cosine affinities
     - Gabungkan fitur target encoding dari `te_*_v4.parquet` strictly on `shipment_id`.
   - **STRICT INVARIANT**:
     - ASSERT ZERO kolom blacklist (`inv_has_klaim`, `sc_avg_qual`, `sc_rate_manual`, `declared_value`, `distance_km`, `weight_kg`, dll.) yang di-aggregate by `customer_id`!
     - Urutan baris WAJIB konsisten: `ORDER BY shipment_id`.
2. Menjalankan Mandatory Fold-0 Ablation Gate:
   - `src/ablation_v4_fold0.py` $\to$ menguji Abl-1 sampai Abl-6.
   - Menyimpan feature set pemenang ke `data/processed/v4_selected_features.json` beserta konfigurasi `{use_adv_weights: bool, use_logit_adj: bool, logit_adj_tau: float}`.

---

## 2. Rincian Teknis Implementasi

### A. Skrip 1: `Datavidia_2026/src/features_v4.py`
1. Load `base_train_v4.parquet` dan `base_test_v4.parquet`.
2. Gabungkan untuk transductive label-free feature engineering:
   - **Blok 1: Whitelisted Customer Aggregations (ONLY 5 Columns!)**:
     `CUST_WHITELIST = ['is_cod', 'inv_base_days', 'jumlah_catatan', 'sc_cnt_upaya', 'flag_alamat_baru']`
     Hitung `customer_id_mean_{c}`, `customer_id_std_{c}`, `customer_id_diff_{c} = x - mean`, `customer_id_z_{c} = (x - mean) / (std + 1e-3)`.
     Tambahkan assertion keras:
     ```python
     for c in df.columns:
         if c.startswith("customer_id_"):
             base = c.replace("customer_id_mean_", "").replace("customer_id_diff_", "").replace("customer_id_std_", "").replace("customer_id_z_", "")
             assert base in CUST_WHITELIST or base == "count", f"POISON LEAKAGE DETECTED on {c}!"
     ```
   - **Blok 2: Courier & Hub Behavioral Aggregations**:
     - `courier_id`: `['sc_avg_qual', 'sc_min_qual', 'sc_rate_manual', 'sc_cnt_upaya', 'sc_sum_gap', 'sc_avg_gap', 'rt_sum_durasi', 'rt_avg_speed', 'rt_n_seg', 'distance_km', 'declared_value', 'inv_has_klaim', 'inv_base_days', 'jumlah_catatan']` $\to$ mean, diff, z-score + `courier_id_count`.
     - `hub_id`: `['sc_avg_gap', 'sc_sum_gap', 'sc_avg_qual', 'sc_rate_manual', 'rt_sum_durasi', 'rt_avg_speed', 'inv_base_days', 'inv_has_klaim', 'declared_value', 'order_to_ship_hours']` $\to$ mean, diff, z-score, ratio (`x / (mean + 1e-3)`) + `hub_id_count`.
   - **Blok 3: Entity Pair Interactions**:
     - `(customer_id, hub_id)`: count + `cust_hub_share = pair_cnt / (cust_total_cnt + 1e-5)`.
     - `(hub_id, package_id)`: count + mean `rt_sum_durasi`, `sc_sum_gap`, `inv_base_days` + diff from pair mean.
     - `(hub_id, goods_category)`: count + mean `sc_avg_qual`, `inv_has_klaim` + diff from pair mean.
     - `(courier_id, goods_category)`: count + mean `sc_avg_qual`, `sc_cnt_upaya`.
   - **Blok 4: Bipartite Graph TruncatedSVD**:
     - Bentuk sparse matrix Train+Test:
       - Customer x Hub: `TruncatedSVD(n_components=16, random_state=42)` $\to$ `svd_ch_0..15` + row-wise dot product similarity `svd_ch_affinity`.
       - Courier x Package: `TruncatedSVD(n_components=8, random_state=42)` $\to$ `svd_cp_0..7` + `svd_cp_affinity`.
3. Merge `te_train_v4.parquet` dan `te_test_v4.parquet` on `shipment_id`.
4. Cast float64 $\to$ float32, object $\to$ category. Verifikasi ketiadaan inf/nan fatal.
5. Sort by `shipment_id` dan simpan ke `data/processed/train_features_v4.parquet` dan `data/processed/test_features_v4.parquet`.

---

### B. Skrip 2: `Datavidia_2026/src/ablation_v4_fold0.py`
Jalankan 6 ablasi Fold 0 dengan evaluator standar 5-number diagnostic block (Honest Half-1 tune / Half-2 eval):
- **Abl-1**: Fitur base V4 + whitelisted customer aggs + standard TE.
- **Abl-2**: Abl-1 + 2-Level Hierarchical CBM TE.
- **Abl-3**: Abl-2 + Joint Sparse Ridge Residual TE.
- **Abl-4**: Abl-3 + Entity Pair Interactions + Bipartite TruncatedSVD.
- **Abl-5**: Pemenang {1..4} + sample weights adversarial dari `adv_weights_train.npy`.
- **Abl-6**: Pemenang {1..5} + Logit-Adjusted CE custom loss ($\tau=0.3, 0.5$).

Cetak tabel perbandingan diagnostic block:
`LogLoss`, `Raw_F1`, `Tuned_F1`, `Q4_Slice_F1`, `LowCust_F1`.
Kunci feature set terbaik ke `data/processed/v4_selected_features.json`.
Pastikan `Tuned_F1` pemenang melampaui `CLEAN_BASE_F0 (0.60108)`!
