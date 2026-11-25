# SPESIFIKASI EKSEKUSI: STAGE 1 (BASE TABLE V4 & ADVANCED TARGET ENCODING)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Tujuan Stage 1
1. Membuat tabel relasional dasar yang lossless dan deterministic:
   - `src/build_base_v4.py` $\to$ `data/processed/base_train_v4.parquet` & `data/processed/base_test_v4.parquet`
   - Menyertakan seluruh kolom V2/V3 ditambah kolom yang baru ditemukan dari audit skema:
     - `customers.csv`: `metode_notifikasi`, `tagihan_langganan`
     - `promotions.csv`: `bulan_mulai`, `bulan_akhir`, plus derived `prm_is_valid_month`
     - `scan_events.csv`: Device type counts & rates, ordered boundary features (`arg_min`/`arg_max` dengan `row_number() OVER ()` sequence order)
     - `route_segments.csv`: Per-segment speeds, cost-per-km, last segment speed & duration
     - `invoices.csv`: Lossless pivots & ratios
     - Menghapus 6 kolom Gaussian noise (`skor_prioritas_kirim`, `indeks_rute_sekunder`, `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`)
   - **WAJIB**: Kedua query DuckDB diakhiri dengan `ORDER BY s_base.shipment_id`!
   - Verifikasi baris: Train = 1,243,617, Test = 362,245.

2. Membangun 3 blok Target Encoding ortogonal (OOF pada Train, 100% Train pada Test):
   - `src/build_te_v4.py` $\to$ `data/processed/te_train_v4.parquet` & `data/processed/te_test_v4.parquet`
   - **Blok TE-A**: 5-Fold Stage-1 "No-Entity-ID" LightGBM model (`oof_stage1_noid.npy`, `test_stage1_noid.npy`). Menghasilkan residual $R = Y_{\text{onehot}} - \hat{P}_{\text{stage1}}$.
   - **Blok TE-B**: Joint Sparse Ridge Residual Target Encoding via Conjugate Gradient Solver (`scipy.sparse.linalg.cg`) untuk dekonvolusi efek entitas `customer_id`, `courier_id`, `hub_id`, `package_id` dari residual Stage-1.
   - **Blok TE-C**: 2-Level Hierarchical Dirichlet-Multinomial (CBM) Target Encoding (Mean + Variance) untuk menangani unseen/low-count customer dan courier.
   - **Gate**: Verifikasi F1 score dari `res_stage1_plus_te.argmax(1)` mengungguli `oof_stage1_noid.argmax(1)` minimal $\ge +0.03$!

---

## 2. Rincian Teknis Implementasi

### A. Skrip 1: `Datavidia_2026/src/build_base_v4.py`
Struktur query DuckDB:
1. `s_base`:
   - Dari `{split_dir}/shipments.csv` (untuk train, join `data/processed/folds_5stratified_seed42.parquet` on `shipment_id`).
   - Extract tanggal/waktu: `ship_month = month(shipment_date)`, `ship_day = day(shipment_date)`, `ship_dow = dayofweek(shipment_date)`, `ship_hour = hour(shipment_date)`, `is_weekend = (ship_dow IN (0, 6))`.
   - Hitung `order_to_ship_hours = date_diff('hour', order_date, shipment_date)`.
2. `sc_raw` & `sc_agg`:
   ```sql
   WITH sc_raw AS (
       SELECT *, row_number() OVER () as seq_id
       FROM '{split_dir}/scan_events.csv'
   ),
   sc_agg AS (
       SELECT 
           shipment_id,
           count(*) as sc_n_scans,
           sum(gap_hours) as sc_sum_gap,
           avg(gap_hours) as sc_avg_gap,
           max(gap_hours) as sc_max_gap,
           min(gap_hours) as sc_min_gap,
           stddev_pop(gap_hours) as sc_std_gap,
           avg(scan_quality) as sc_avg_qual,
           min(scan_quality) as sc_min_qual,
           max(scan_quality) as sc_max_qual,
           stddev_pop(scan_quality) as sc_std_qual,
           sum(is_manual) as sc_sum_manual,
           avg(is_manual) as sc_rate_manual,
           sum(CASE WHEN event_type='pickup' THEN 1 ELSE 0 END) as sc_cnt_pickup,
           sum(CASE WHEN event_type='upaya_antar' THEN 1 ELSE 0 END) as sc_cnt_upaya,
           sum(CASE WHEN event_type='selesai' THEN 1 ELSE 0 END) as sc_cnt_selesai,
           sum(CASE WHEN event_type='keluar_hub' THEN 1 ELSE 0 END) as sc_cnt_keluar,
           sum(CASE WHEN event_type='sortasi' THEN 1 ELSE 0 END) as sc_cnt_sortasi,
           sum(CASE WHEN event_type='transit' THEN 1 ELSE 0 END) as sc_cnt_transit,
           sum(CASE WHEN scan_quality <= 2 THEN 1 ELSE 0 END) as sc_cnt_low_qual,
           max(CASE WHEN event_type='selesai' THEN 1 ELSE 0 END) as sc_has_selesai,
           max(CASE WHEN event_type='upaya_antar' THEN 1 ELSE 0 END) as sc_has_upaya,
           -- New Device features:
           count(DISTINCT device_type) as sc_n_device_types,
           sum(CASE WHEN device_type='scanner' THEN 1 ELSE 0 END) as sc_cnt_dev_scanner,
           sum(CASE WHEN device_type='pda' THEN 1 ELSE 0 END) as sc_cnt_dev_pda,
           sum(CASE WHEN device_type='gerbang_otomatis' THEN 1 ELSE 0 END) as sc_cnt_dev_gate,
           sum(CASE WHEN device_type='manual' THEN 1 ELSE 0 END) as sc_cnt_dev_manual,
           -- Rates:
           avg(CASE WHEN device_type='scanner' THEN 1.0 ELSE 0.0 END) as sc_rate_dev_scanner,
           avg(CASE WHEN device_type='pda' THEN 1.0 ELSE 0.0 END) as sc_rate_dev_pda,
           avg(CASE WHEN device_type='gerbang_otomatis' THEN 1.0 ELSE 0.0 END) as sc_rate_dev_gate,
           avg(CASE WHEN device_type='manual' THEN 1.0 ELSE 0.0 END) as sc_rate_dev_manual,
           -- Ordered Boundary features:
           arg_min(event_type, seq_id) as sc_first_event,
           arg_max(event_type, seq_id) as sc_last_event,
           arg_min(gap_hours, seq_id) as sc_first_gap,
           arg_max(gap_hours, seq_id) as sc_last_gap,
           arg_min(scan_quality, seq_id) as sc_first_qual,
           arg_max(scan_quality, seq_id) as sc_last_qual,
           arg_max(is_manual, seq_id) as sc_last_manual,
           arg_max(device_type, seq_id) as sc_last_device
       FROM sc_raw
       GROUP BY shipment_id
   )
   ```
   Dan derived trends:
   - `sc_qual_trend = sc_last_qual - sc_first_qual`
   - `sc_gap_trend = sc_last_gap - sc_first_gap`
   - `sc_last_is_selesai = (sc_last_event == 'selesai')::INT`
   - `sc_last_is_upaya = (sc_last_event == 'upaya_antar')::INT`
3. `rt_piv`:
   - All V3 pivots (`rt_n_seg`, `rt_n_uniq_moda`, `rt_sum_durasi`, `rt_avg_durasi`, `rt_max_durasi`, `rt_min_durasi`, `rt_std_durasi`, `rt_sum_biaya`, `rt_avg_biaya`, `rt_avg_speed`, `rt_min_speed`, `rt_max_speed`, `rt_cnt_darat`, `rt_cnt_udara`, `rt_cnt_laut`, `rt_cnt_kereta`, `rt_has_null_dur`, s1..s3 moda/jarak/durasi/biaya).
   - Per-segment speeds & costs:
     - `rt_s1_speed = rt_s1_jarak / (rt_s1_durasi + 0.01)`
     - `rt_s2_speed = rt_s2_jarak / (rt_s2_durasi + 0.01)`
     - `rt_s3_speed = rt_s3_jarak / (rt_s3_durasi + 0.01)`
     - `rt_s1_cost_per_km = rt_s1_biaya / (rt_s1_jarak + 0.01)`
     - `rt_s2_cost_per_km = rt_s2_biaya / (rt_s2_jarak + 0.01)`
     - `rt_s3_cost_per_km = rt_s3_biaya / (rt_s3_jarak + 0.01)`
   - Last segment features:
     - `arg_max(durasi_jam, urutan) as rt_last_seg_durasi`
     - `arg_max(jarak_segmen_km / (durasi_jam + 0.01), urutan) as rt_last_seg_speed`
4. `inv_piv`:
   - Semua kolom invoice pivot dari V3 (`inv_base_*`, `inv_klaim_*`, `inv_has_klaim`, `inv_disc_is_null`).
   - Rasio invoice:
     - `inv_net_amt = inv_base_amt - inv_base_disc + inv_base_tax`
     - `inv_disc_ratio = inv_base_disc / (inv_base_amt + 1.0)`
     - `inv_base_to_decl = inv_base_amt / (declared_value + 1.0)`
     - `inv_klaim_to_decl = inv_klaim_amt / (declared_value + 1.0)`
     - `inv_klaim_to_base = inv_klaim_amt / (inv_base_amt + 1.0)`
     - `inv_days_diff = inv_base_days - pkg_est_hari`
     - `inv_base_to_pkg_cost = inv_base_amt / (pkg_biaya_dasar + 1.0)`
5. Master table joins:
   - Join `customers.csv`: sertakan `c.metode_notifikasi as cust_notif`, `c.tagihan_langganan as cust_sub_bill`.
   - Join `promotions.csv`: sertakan `pr.bulan_mulai as prm_start_m`, `pr.bulan_akhir as prm_end_m`.
     Derived `prm_is_valid_month`:
     ```sql
     CASE 
       WHEN s_base.is_promo = 0 THEN 0
       WHEN pr.bulan_mulai <= pr.bulan_akhir THEN 
         CASE WHEN ship_month BETWEEN pr.bulan_mulai AND pr.bulan_akhir THEN 1 ELSE 0 END
       ELSE 
         CASE WHEN ship_month >= pr.bulan_mulai OR ship_month <= pr.bulan_akhir THEN 1 ELSE 0 END
     END as prm_is_valid_month
     ```
   - Domain interaction ratios:
     - `damage_vs_fail_index = (rt_avg_speed / (sc_avg_qual + 0.1)) * (1.0 + is_fragile)`
     - `lost_vs_return_when_claim = inv_klaim_amt / (declared_value + 1.0)`
     - `cust_address_risk = flag_alamat_baru * (10.0 - cust_addr_qual)`
     - `courier_risk_index = (100.0 - cour_score) * (1.0 + cour_hazard)`
     - `hub_congestion_index = hub_dens / (hub_cap + 0.1)`
     - `hub_load_per_auto = hub_cap / (hub_auto + 1.0)`
6. Query penutup:
   - Wajib: `ORDER BY s_base.shipment_id`!
7. Simpan `base_train_v4.parquet` dan `base_test_v4.parquet` ke `data/processed/`.

---

### B. Skrip 2: `Datavidia_2026/src/build_te_v4.py`
Membangun 3 blok Target Encoding ortogonal:

#### 1. Blok TE-A: 5-Fold Stage-1 No-Entity-ID LightGBM
- Fitur yang digunakan: seluruh fitur numerik & kategorikal di `base_train_v4.parquet` KECUALI ID entitas (`shipment_id, status_penanganan, target_idx, fold, customer_id, courier_id, hub_id, kota_asal, kota_tujuan`).
- Latih LightGBM multiclass 5-fold (menggunakan kolom `fold`):
  - `learning_rate=0.06, num_leaves=63, min_child_samples=60, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, n_estimators=900, random_state=42, n_jobs=-1`.
  - Simpan OOF probabilitas `oof_stage1_noid.npy` (1243617 x 7) dan rata-rata prediksi test `test_stage1_noid.npy` (362245 x 7).
- Hitung matriks residual pada data Train:
  $$R_{i, k} = Y_{i, k}^{\text{onehot}} - P_{i, k}^{\text{stage1}} \quad (\text{shape } 1243617 \times 7, \text{float32})$$

#### 2. Blok TE-B: Joint Sparse Ridge Residual TE (Deconvolved Entity Random Effects)
- Buat pemetaan index (vocabulary) untuk 4 entitas dari gabungan Train + Test:
  `customer_id` (~573k), `courier_id` (~24k), `hub_id` (~654), `package_id` (~62).
  Total parameter $P = N_{\text{cust}} + N_{\text{cour}} + N_{\text{hub}} + N_{\text{pkg}} \approx 600,000$.
- Bentuk matriks indikator CSR sparse $\mathbf{Z}$ (4 entri angka 1 per baris).
- Vektor penalti ridge diagonal $\boldsymbol{\lambda}$:
  - `customer_id`: $\lambda = 3.0$
  - `courier_id`: $\lambda = 10.0$
  - `hub_id`: $\lambda = 20.0$
  - `package_id`: $\lambda = 30.0$
- Untuk setiap fold $f \in \{0..4\}$ (fit pada `fold != f`, prediksi pada `fold == f`) dan satu kali pada 100% Train (prediksi pada Test):
  - Bentuk sistem linier: $\mathbf{A} = \mathbf{Z}_{\text{tr}}^\top \mathbf{Z}_{\text{tr}} + \text{diag}(\boldsymbol{\lambda})$.
  - Untuk setiap kelas $k \in \{0..6\}$:
    - Selesaikan $\mathbf{A} \mathbf{u}_k = \mathbf{Z}_{\text{tr}}^\top \mathbf{r}_{\text{tr}, k}$ dengan `scipy.sparse.linalg.cg(A, rhs, rtol=1e-5, maxiter=150)`.
    - Ekstrak efek per-row pada validation fold (atau test):
      - `res_te_cust_0..6` = efek dari `customer_id`
      - `res_te_cour_0..6` = efek dari `courier_id`
      - `res_te_hub_0..6` = efek dari `hub_id`
      - `res_te_sum_0..6` = penjumlahan 4 efek entitas
      - `res_stage1_plus_te_0..6` = $\text{clip}(P_{\text{stage1}} + \text{res\_te\_sum}, 10^{-5}, 1.0)$ dinormalisasi sum=1.
      - `res_te_cust_l2` = $\sqrt{\sum_k (\text{res\_te\_cust}_k)^2}$ (magnitude anomali laten customer).
- **Sanity Check**:
  Hitung `f1_score(y_train, res_stage1_plus_te.argmax(1), average='macro')` dan bandingkan dengan `f1_score(y_train, oof_stage1_noid.argmax(1), average='macro')`. Pastikan kenaikan $\ge +0.03$!

#### 3. Blok TE-C: 2-Level Hierarchical Dirichlet-Multinomial (CBM) TE
- Hitung strictly OOF (5-fold untuk Train; 100% Train untuk Test):
  - Level 1 Priors:
    - `seg_prior`: kelompok `(cust_segment, cust_addr_qual)` di-smooth ke global prior ($m=50$).
    - `hub_type_prior`: `hub_type` di-smooth ke global prior ($m=50$).
    - `hub_prior`: `hub_id` di-smooth ke `hub_type_prior` ($m=20$).
  - Level 2 Posteriors (Mean + Uncertainty Variance):
    - `customer_id` di-shrink ke `seg_prior` pada 2 skala:
      - Sharp ($m=2.0$): `hcbm_cust_m2_0..6`, `hcbm_cust_m2_entropy`, `hcbm_cust_m2_max`, `hcbm_cust_m2_var_sum` ($\sum_k \frac{\hat{p}_k (1 - \hat{p}_k)}{N_c + m + 1}$).
      - Smooth ($m=10.0$): `hcbm_cust_m10_0..6`.
      - Flag: `hcbm_cust_has_hist = (N_c > 0).astype(np.int8)`.
    - `courier_id` di-shrink ke `hub_prior` ($m=10.0$): `hcbm_cour_0..6`, `hcbm_cour_entropy`, `hcbm_cour_var_sum`.
    - `hub_id` di-shrink ke `hub_type_prior` ($m=20.0$): `hcbm_hub_0..6`, `hcbm_hub_entropy`.
    - `package_id`, `kota_asal`, `kota_tujuan` ($m=50$) di-shrink ke global prior.
    - Composite Log-Odds Prior (7 kolom):
      $$\text{comp\_logodds}_k = \log(\text{hcbm\_cust\_m2}_k + 10^{-6}) + \log(\text{hcbm\_cour}_k + 10^{-6}) + \log(\text{hcbm\_hub}_k + 10^{-6}) - 2 \log(\text{global\_prior}_k + 10^{-6})$$
- Gabungkan seluruh kolom TE (beserta `shipment_id`) ke `data/processed/te_train_v4.parquet` dan `data/processed/te_test_v4.parquet`.

