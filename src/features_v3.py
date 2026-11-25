"""
DGP-Exact Within-Split + Shift-Aware Feature Engineering Pipeline (V3)
Competition: Task 1 Datavidia 11.0 (Arkavidia 11.0)
Team: ETS rata kiri, lomba rata kanan

Key DGP Principles Incorporated:
1. customer_id aggregations are computed STRICTLY WITHIN-SPLIT (within train for train, within test for test)
   to reflect the exact customer Leave-One-Out (LOO) & Inclusive DGP.
2. ZERO te_customer_id (prevents train-to-test negative transfer / zero correlation poisoning).
3. Transductive multi-scale OOF Target Encoding for courier_id (m=10) and hub_id (m=20).
4. Additional high-signal features from raw tables:
   - sc_has_selesai, sc_has_upaya, inv_disc_is_null, inv_net_amt, inv_disc_ratio, rt_cost_per_km.
5. Strict deterministic seeding & type optimization.
"""

import os
import sys
import time
import duckdb
import polars as pl
import numpy as np
import pandas as pd

RAW_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/raw"
PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
FOLDS_PATH = os.path.join(PROCESSED_DIR, "folds_5stratified_seed42.parquet")
TRAIN_OUT = os.path.join(PROCESSED_DIR, "train_features_v3.parquet")
TEST_OUT = os.path.join(PROCESSED_DIR, "test_features_v3.parquet")

os.makedirs(PROCESSED_DIR, exist_ok=True)

def main():
    start_time = time.time()
    print("=== Starting DGP-Exact V3 Feature Engineering Pipeline ===")
    
    con = duckdb.connect()
    
    # 1. Base query for shipments + master joins + scan/route/invoice lossless pivots
    print("\n--- Step 1: SQL Relational Pivots and Master Joins (DuckDB) ---")
    
    sql_template = """
    WITH s_base AS (
        SELECT {select_clause}
        FROM '{split_dir}/shipments.csv' s
        {folds_join}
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
            max(CASE WHEN event_type='upaya_antar' THEN 1 ELSE 0 END) as sc_has_upaya
        FROM '{split_dir}/scan_events.csv'
        GROUP BY shipment_id
    ),
    rt_piv AS (
        SELECT
            shipment_id,
            count(*) as rt_n_seg,
            count(DISTINCT moda) as rt_n_uniq_moda,
            sum(durasi_jam) as rt_sum_durasi,
            avg(durasi_jam) as rt_avg_durasi,
            max(durasi_jam) as rt_max_durasi,
            min(durasi_jam) as rt_min_durasi,
            stddev_pop(durasi_jam) as rt_std_durasi,
            sum(biaya_segmen) as rt_sum_biaya,
            avg(biaya_segmen) as rt_avg_biaya,
            avg(jarak_segmen_km / NULLIF(durasi_jam, 0)) as rt_avg_speed,
            min(jarak_segmen_km / NULLIF(durasi_jam, 0)) as rt_min_speed,
            max(jarak_segmen_km / NULLIF(durasi_jam, 0)) as rt_max_speed,
            sum(CASE WHEN moda='darat' THEN 1 ELSE 0 END) as rt_cnt_darat,
            sum(CASE WHEN moda='udara' THEN 1 ELSE 0 END) as rt_cnt_udara,
            sum(CASE WHEN moda='laut' THEN 1 ELSE 0 END) as rt_cnt_laut,
            sum(CASE WHEN moda='kereta' THEN 1 ELSE 0 END) as rt_cnt_kereta,
            sum(CASE WHEN durasi_jam IS NULL THEN 1 ELSE 0 END) as rt_has_null_dur,
            max(CASE WHEN urutan=1 THEN moda END) as rt_s1_moda,
            max(CASE WHEN urutan=1 THEN jarak_segmen_km END) as rt_s1_jarak,
            max(CASE WHEN urutan=1 THEN durasi_jam END) as rt_s1_durasi,
            max(CASE WHEN urutan=1 THEN biaya_segmen END) as rt_s1_biaya,
            max(CASE WHEN urutan=2 THEN moda END) as rt_s2_moda,
            max(CASE WHEN urutan=2 THEN jarak_segmen_km END) as rt_s2_jarak,
            max(CASE WHEN urutan=2 THEN durasi_jam END) as rt_s2_durasi,
            max(CASE WHEN urutan=2 THEN biaya_segmen END) as rt_s2_biaya,
            max(CASE WHEN urutan=3 THEN moda END) as rt_s3_moda,
            max(CASE WHEN urutan=3 THEN jarak_segmen_km END) as rt_s3_jarak,
            max(CASE WHEN urutan=3 THEN durasi_jam END) as rt_s3_durasi,
            max(CASE WHEN urutan=3 THEN biaya_segmen END) as rt_s3_biaya
        FROM '{split_dir}/route_segments.csv'
        GROUP BY shipment_id
    ),
    inv_piv AS (
        SELECT
            shipment_id,
            max(CASE WHEN invoice_type != 'klaim' THEN invoice_type END) as inv_base_type,
            max(CASE WHEN invoice_type != 'klaim' THEN amount END) as inv_base_amt,
            max(CASE WHEN invoice_type != 'klaim' THEN discount END) as inv_base_disc,
            max(CASE WHEN invoice_type != 'klaim' THEN tax END) as inv_base_tax,
            max(CASE WHEN invoice_type != 'klaim' THEN payment_method END) as inv_base_pmeth,
            max(CASE WHEN invoice_type != 'klaim' THEN payment_status END) as inv_base_pstat,
            max(CASE WHEN invoice_type != 'klaim' THEN days_to_pay END) as inv_base_days,
            max(CASE WHEN invoice_type != 'klaim' THEN is_penalty END) as inv_base_pen,
            max(CASE WHEN invoice_type != 'klaim' AND discount IS NULL THEN 1 ELSE 0 END) as inv_disc_is_null,
            max(CASE WHEN invoice_type = 'klaim' THEN 1 ELSE 0 END) as inv_has_klaim,
            max(CASE WHEN invoice_type = 'klaim' THEN amount ELSE 0 END) as inv_klaim_amt,
            max(CASE WHEN invoice_type = 'klaim' THEN discount ELSE 0 END) as inv_klaim_disc,
            max(CASE WHEN invoice_type = 'klaim' THEN tax ELSE 0 END) as inv_klaim_tax,
            max(CASE WHEN invoice_type = 'klaim' THEN payment_method END) as inv_klaim_pmeth,
            max(CASE WHEN invoice_type = 'klaim' THEN payment_status END) as inv_klaim_pstat,
            max(CASE WHEN invoice_type = 'klaim' THEN days_to_pay ELSE -1 END) as inv_klaim_days,
            max(CASE WHEN invoice_type = 'klaim' THEN is_penalty ELSE 0 END) as inv_klaim_pen
        FROM '{split_dir}/invoices.csv'
        GROUP BY shipment_id
    )
    SELECT 
        s_base.*,
        c.credit_score as cust_credit, c.preferred_payment as cust_pref_pay,
        c.address_quality as cust_addr_qual, c.complaint_index as cust_complaint,
        c.tenure_months as cust_tenure, c.is_business as cust_is_biz, c.is_verified as cust_verified,
        c.region as cust_region, c.segment as cust_segment, c.loyalty_tier as cust_loyalty,
        c.kota_tipe as cust_kota_tipe,
        cr.vehicle_type as cour_vehicle, cr.experience_years as cour_exp,
        cr.courier_score as cour_score, cr.shift_code as cour_shift,
        cr.contract_type as cour_contract, cr.training_level as cour_train_lvl,
        cr.jarak_domisili_hub_km as cour_jarak_dom, cr.kapasitas_muatan_kg as cour_kapasitas,
        cr.sertifikasi_hazardous as cour_hazard,
        h.region as hub_region, h.hub_type as hub_type, h.automation_level as hub_auto,
        h.capacity_index as hub_cap, h.density_index as hub_dens, h.luas_gudang_m2 as hub_luas,
        h.jam_buka as hub_buka, h.jam_tutup as hub_tutup,
        p.speed_class as pkg_speed, p.handling_class as pkg_handling,
        p.insurance_default as pkg_ins_def, p.cod_allowed as pkg_cod_allow,
        p.cost_multiplier as pkg_cost_mult, p.max_weight_kg as pkg_max_wt,
        p.fragile_score as pkg_fragile, p.estimasi_hari as pkg_est_hari, p.biaya_dasar as pkg_biaya_dasar,
        pr.nama_promo as prm_nama, pr.tipe_promo as prm_tipe, pr.diskon_persen as prm_diskon,
        sc_agg.* EXCLUDE (shipment_id),
        rt_piv.* EXCLUDE (shipment_id),
        inv_piv.* EXCLUDE (shipment_id)
    FROM s_base
    LEFT JOIN '{split_dir}/customers.csv' c ON s_base.customer_id = c.customer_id
    LEFT JOIN '{split_dir}/couriers.csv' cr ON s_base.courier_id = cr.courier_id
    LEFT JOIN '{split_dir}/hubs.csv' h ON s_base.hub_id = h.hub_id
    LEFT JOIN '{split_dir}/service_packages.csv' p ON s_base.package_id = p.package_id
    LEFT JOIN '{split_dir}/promotions.csv' pr ON s_base.promo_id = pr.promo_id
    LEFT JOIN sc_agg ON s_base.shipment_id = sc_agg.shipment_id
    LEFT JOIN rt_piv ON s_base.shipment_id = rt_piv.shipment_id
    LEFT JOIN inv_piv ON s_base.shipment_id = inv_piv.shipment_id
    """

    noise_cols = [
        'skor_prioritas_kirim', 'indeks_rute_sekunder', 'faktor_muatan_internal', 
        'varian_cuaca_rute', 'indeks_waktu_proses', 'skor_kualitas_cek'
    ]
    noise_exclude = f"EXCLUDE ({', '.join(noise_cols)})"
    
    train_sql = sql_template.format(
        select_clause=f"s.* {noise_exclude}, f.fold",
        split_dir=os.path.join(RAW_DIR, "train"),
        folds_join=f"JOIN '{FOLDS_PATH}' f ON s.shipment_id = f.shipment_id"
    )
    
    test_sql = sql_template.format(
        select_clause=f"s.* {noise_exclude}, -1 as fold, 'test' as status_penanganan",
        split_dir=os.path.join(RAW_DIR, "test"),
        folds_join=""
    )

    print("Executing Train SQL Query...")
    t0 = time.time()
    df_train = con.execute(train_sql).df()
    print(f"Loaded Train DataFrame in {time.time()-t0:.2f}s: shape {df_train.shape}")

    print("Executing Test SQL Query...")
    t0 = time.time()
    df_test = con.execute(test_sql).df()
    print(f"Loaded Test DataFrame in {time.time()-t0:.2f}s: shape {df_test.shape}")

    # Combine temporarily for domain ratios and courier/hub aggregations
    print("\n--- Step 2: Domain Engineering & Shared Entity Aggregations (Courier, Hub) ---")
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    del df_train, df_test

    # 1. Feature Engineering: Domain Ratios & Interactions
    df_all["is_vol_null"] = df_all["volume_l"].isna().astype(np.int8)
    df_all["log_declared_value"] = np.log1p(df_all["declared_value"]).astype(np.float32)
    df_all["log_distance_km"] = np.log1p(df_all["distance_km"]).astype(np.float32)
    df_all["weight_to_pkg_max"] = (df_all["weight_kg"] / (df_all["pkg_max_wt"] + 0.01)).astype(np.float32)
    df_all["vol_to_weight"] = (df_all["volume_l"] / (df_all["weight_kg"] + 0.01)).astype(np.float32)
    df_all["volumetric_diff"] = (df_all["berat_volumetrik"] - df_all["weight_kg"]).astype(np.float32)
    df_all["hub_congestion_index"] = (df_all["hub_cap"] * df_all["hub_dens"]).astype(np.float32)
    df_all["hub_load_per_auto"] = ((df_all["hub_cap"] * df_all["hub_dens"]) / (df_all["hub_auto"] + 0.5)).astype(np.float32)
    df_all["cust_address_risk"] = ((6.0 - df_all["cust_addr_qual"]) * (1.0 + df_all["cust_complaint"]) * (1.0 + df_all["jumlah_catatan"] + df_all["flag_alamat_baru"])).astype(np.float32)
    df_all["courier_risk_index"] = ((6.0 - df_all["cour_score"]) / (df_all["cour_exp"] + 1.0)).astype(np.float32)
    df_all["is_outside_hub_hours"] = ((df_all["ship_hour"] < df_all["hub_buka"]) | (df_all["ship_hour"] > df_all["hub_tutup"])).astype(np.int8)
    df_all["is_same_region_cust_dest"] = (df_all["cust_region"] == df_all["dest_region"]).astype(np.int8)
    df_all["is_same_region_hub_dest"] = (df_all["hub_region"] == df_all["dest_region"]).astype(np.int8)
    
    # Scan Ratios
    df_all["sc_upaya_ratio"] = (df_all["sc_cnt_upaya"] / (df_all["sc_n_scans"] + 0.01)).astype(np.float32)
    df_all["sc_gap_ratio"] = (df_all["sc_max_gap"] / (df_all["sc_sum_gap"] + 0.01)).astype(np.float32)
    df_all["sc_gap_per_km"] = (df_all["sc_sum_gap"] / (df_all["distance_km"] + 1.0)).astype(np.float32)
    
    # Route Physics
    df_all["rt_overall_speed"] = (df_all["distance_km"] / (df_all["rt_sum_durasi"] + 0.01)).astype(np.float32)
    df_all["rt_speed_ratio"] = (df_all["rt_min_speed"] / (df_all["rt_max_speed"] + 0.01)).astype(np.float32)
    df_all["rt_durasi_vs_pkg_est"] = (df_all["rt_sum_durasi"] / (df_all["pkg_est_hari"] * 24.0 + 0.01)).astype(np.float32)
    df_all["rt_cost_per_km"] = (df_all["rt_sum_biaya"] / (df_all["distance_km"] + 1.0)).astype(np.float32)
    
    # Financial Ratios & New V3 signals
    df_all["inv_net_amt"] = (df_all["inv_base_amt"] - df_all["inv_base_disc"].fillna(0) + df_all["inv_base_tax"].fillna(0)).astype(np.float32)
    df_all["inv_disc_ratio"] = (df_all["inv_base_disc"].fillna(0) / (df_all["inv_base_amt"] + 1.0)).astype(np.float32)
    df_all["inv_base_to_decl"] = (df_all["inv_base_amt"] / (df_all["declared_value"] + 1.0)).astype(np.float32)
    df_all["inv_klaim_to_decl"] = (df_all["inv_klaim_amt"] / (df_all["declared_value"] + 1.0)).astype(np.float32)
    df_all["inv_klaim_to_base"] = (df_all["inv_klaim_amt"] / (df_all["inv_base_amt"] + 1.0)).astype(np.float32)
    df_all["inv_days_diff"] = (df_all["inv_klaim_days"] - df_all["inv_base_days"]).astype(np.float32)

    # Pairwise Discriminators
    df_all["damage_vs_fail_index"] = (
        (df_all["distance_km"] * df_all["rt_n_seg"] * (1.0 + df_all["pkg_fragile"])) /
        ((df_all["sc_cnt_upaya"] + 1.0) * (7.0 - df_all["cust_addr_qual"]))
    ).astype(np.float32)

    df_all["lost_vs_return_when_claim"] = (
        (df_all["inv_has_klaim"] * np.log1p(df_all["declared_value"] * (df_all["inv_klaim_amt"] + 1.0))) /
        ((df_all["hub_auto"] + 0.5) * (1.0 + 3.0 * df_all["is_cod"]) * (1.0 + df_all["cust_complaint"]))
    ).astype(np.float32)

    df_all["courier_vs_customer_fault_ratio"] = (
        ((6.0 - df_all["cour_score"]) * (5.0 - df_all["sc_avg_qual"])) /
        ((6.0 - df_all["cust_addr_qual"]) * (1.0 + df_all["jumlah_catatan"] + df_all["flag_alamat_baru"]))
    ).astype(np.float32)

    # Contextual Relative Ratios
    for grp_col, val_cols in [
        ("goods_category", ["declared_value", "weight_kg", "inv_base_amt"]),
        ("package_id", ["rt_sum_durasi", "sc_sum_gap", "inv_base_amt", "distance_km"]),
        ("hub_type", ["sc_sum_gap", "inv_base_days"])
    ]:
        g_mean = df_all.groupby(grp_col)[val_cols].transform("mean")
        for vc in val_cols:
            df_all[f"rel_{vc}_by_{grp_col}"] = (df_all[vc] / (g_mean[vc] + 1e-3)).astype(np.float32)

    # 2. Transductive Shared Entity Aggregations (COURIER & HUB ONLY!)
    # We DO NOT compute customer_id here because customer_id has 0 cross-split correlation.
    shared_entity_configs = [
        ('courier_id', ['sc_avg_qual', 'sc_min_qual', 'sc_rate_manual', 'sc_cnt_upaya', 'sc_sum_gap', 'rt_sum_durasi', 'rt_n_seg', 'distance_km', 'declared_value', 'inv_has_klaim', 'jumlah_catatan']),
        ('hub_id', ['sc_avg_gap', 'sc_sum_gap', 'sc_avg_qual', 'rt_sum_durasi', 'rt_overall_speed', 'inv_base_days', 'inv_has_klaim', 'declared_value', 'order_to_ship_hours'])
    ]

    for ent, cols in shared_entity_configs:
        t_ent = time.time()
        df_all[f"{ent}_count"] = df_all.groupby(ent)["shipment_id"].transform("count").astype(np.int32)
        means = df_all.groupby(ent)[cols].transform("mean")
        for c in cols:
            df_all[f"{ent}_mean_{c}"] = means[c].astype(np.float32)
            df_all[f"{ent}_diff_{c}"] = (df_all[c] - means[c]).astype(np.float32)
        print(f"  * {ent} behavioral aggs computed in {time.time()-t_ent:.2f}s")

    # Split train and test back
    print("\n--- Step 3: Out-of-Fold 7-Class Empirical Bayes Target Encoding (Courier & Hub) ---")
    classes = [
        'gagal_antar_awal', 'klaim_hilang', 'konfirmasi_alamat', 'normal',
        'retur_pengirim', 'rusak_perjalanan', 'tertunda_operasional'
    ]
    cls2idx = {c: i for i, c in enumerate(classes)}
    
    is_train = (df_all["fold"] >= 0).values
    df_train = df_all[is_train].copy().reset_index(drop=True)
    df_test = df_all[~is_train].copy().reset_index(drop=True)
    del df_all

    df_train["target_idx"] = df_train["status_penanganan"].map(cls2idx).astype(np.int8)
    y_train = df_train["target_idx"].values
    priors = np.bincount(y_train) / len(y_train)
    print(f"Prior class probabilities: {np.round(priors, 4)}")

    # TE Configs: Courier, Hub, Package, Kota
    # NOTICE: ZERO te_customer_id!
    te_configs = [
        ('courier_id', 10.0),
        ('hub_id', 20.0),
        ('package_id', 50.0),
        ('kota_asal', 50.0),
        ('kota_tujuan', 50.0)
    ]

    for col, smooth in te_configs:
        t_te = time.time()
        for k in range(7):
            df_train[f"te_{col}_{k}"] = np.float32(priors[k])
            df_test[f"te_{col}_{k}"] = np.float32(priors[k])
            
        stats_full = df_train.groupby(col)["target_idx"].value_counts().unstack(fill_value=0)
        cnt_full = stats_full.sum(axis=1)
        for k in range(7):
            c_k = stats_full[k] if k in stats_full.columns else 0
            te_map = ((c_k + smooth * priors[k]) / (cnt_full + smooth)).astype(np.float32)
            df_test[f"te_{col}_{k}"] = df_test[col].map(te_map).fillna(priors[k]).astype(np.float32)

        for f in range(5):
            in_fold_train = df_train[df_train["fold"] != f]
            stats_f = in_fold_train.groupby(col)["target_idx"].value_counts().unstack(fill_value=0)
            cnt_f = stats_f.sum(axis=1)
            
            mask_val = (df_train["fold"] == f)
            for k in range(7):
                c_k = stats_f[k] if k in stats_f.columns else 0
                te_map_f = ((c_k + smooth * priors[k]) / (cnt_f + smooth)).astype(np.float32)
                df_train.loc[mask_val, f"te_{col}_{k}"] = df_train.loc[mask_val, col].map(te_map_f).fillna(priors[k]).astype(np.float32)

        eps = 1e-7
        te_train_mat = df_train[[f"te_{col}_{k}" for k in range(7)]].values
        te_test_mat = df_test[[f"te_{col}_{k}" for k in range(7)]].values
        
        df_train[f"te_{col}_entropy"] = -np.sum(te_train_mat * np.log(te_train_mat + eps), axis=1).astype(np.float32)
        df_test[f"te_{col}_entropy"] = -np.sum(te_test_mat * np.log(te_test_mat + eps), axis=1).astype(np.float32)
        
        df_train[f"te_{col}_max_prob"] = np.max(te_train_mat, axis=1).astype(np.float32)
        df_test[f"te_{col}_max_prob"] = np.max(te_test_mat, axis=1).astype(np.float32)

        print(f"  * OOF 7-Class TE for {col} (m={smooth}) computed in {time.time()-t_te:.2f}s")

    # 4. STRICTLY WITHIN-SPLIT CUSTOMER_ID AGGREGATIONS (DGP-EXACT!)
    print("\n--- Step 4: Strictly Within-Split Customer Aggregations (DGP-Exact LOO & Means) ---")
    cust_agg_cols = [
        "inv_has_klaim", "inv_klaim_amt", "inv_base_days", "inv_base_pen", "inv_base_amt", "inv_net_amt",
        "sc_rate_manual", "sc_sum_manual", "sc_avg_qual", "sc_min_qual", "sc_cnt_low_qual",
        "sc_cnt_upaya", "sc_n_scans", "sc_cnt_selesai", "sc_cnt_pickup", "sc_has_selesai", "sc_has_upaya",
        "sc_avg_gap", "sc_sum_gap", "sc_upaya_ratio",
        "rt_sum_durasi", "rt_avg_speed", "rt_n_seg", "rt_cost_per_km",
        "distance_km", "declared_value", "cour_score", "jumlah_catatan", "flag_alamat_baru", "is_cod"
    ]

    def compute_within_split_customer_features(df, split_name):
        t_ws = time.time()
        cust_str = df["customer_id"].astype(str)
        n_split = cust_str.groupby(cust_str).transform("count").values.astype(np.float32)
        loo_denom = np.where(n_split > 1.0, n_split - 1.0, np.nan)
        
        ws_feats = {
            "cust_split_cnt": n_split,
            "cust_split_is_single": (n_split == 1.0).astype(np.int8)
        }
        
        sums_df = df.groupby(cust_str)[cust_agg_cols].transform("sum")
        maxs_df = df.groupby(cust_str)[cust_agg_cols].transform("max")
        mins_df = df.groupby(cust_str)[cust_agg_cols].transform("min")
        
        for c in cust_agg_cols:
            vals = df[c].values.astype(np.float32)
            s = sums_df[c].values.astype(np.float32)
            inc_mean = s / n_split
            loo_mean = (s - vals) / loo_denom
            ws_feats[f"ws_cust_mean_{c}"] = inc_mean.astype(np.float32)
            ws_feats[f"ws_cust_loo_{c}"] = loo_mean.astype(np.float32)
            ws_feats[f"ws_cust_sum_{c}"] = s.astype(np.float32)
            ws_feats[f"ws_cust_max_{c}"] = maxs_df[c].values.astype(np.float32)
            ws_feats[f"ws_cust_min_{c}"] = mins_df[c].values.astype(np.float32)
            ws_feats[f"ws_cust_loo_diff_{c}"] = (vals - loo_mean).astype(np.float32)
            
        print(f"  * Computed {len(ws_feats)} within-split features for {split_name} ({len(df):,d} rows) in {time.time()-t_ws:.2f}s")
        return pd.DataFrame(ws_feats, index=df.index)

    ws_train_df = compute_within_split_customer_features(df_train, "TRAIN")
    ws_test_df = compute_within_split_customer_features(df_test, "TEST")

    df_train = pd.concat([df_train, ws_train_df], axis=1)
    df_test = pd.concat([df_test, ws_test_df], axis=1)
    del ws_train_df, ws_test_df

    # 5. Type Optimization & Parquet Serialization
    print("\n--- Step 5: Type Optimization & Parquet Serialization ---")
    cat_cols = df_train.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ["shipment_id", "status_penanganan"]]
    
    for c in cat_cols:
        df_train[c] = df_train[c].astype("category")
        df_test[c] = df_test[c].astype("category")

    print(f"Saving Train Features to Parquet ({TRAIN_OUT})...")
    df_train.to_parquet(TRAIN_OUT, index=False, compression="snappy")
    print(f"Train Parquet shape: {df_train.shape} | Size: {os.path.getsize(TRAIN_OUT)/(1024*1024):.1f} MB")

    print(f"Saving Test Features to Parquet ({TEST_OUT})...")
    df_test.to_parquet(TEST_OUT, index=False, compression="snappy")
    print(f"Test Parquet shape: {df_test.shape} | Size: {os.path.getsize(TEST_OUT)/(1024*1024):.1f} MB")

    elapsed = time.time() - start_time
    print(f"\n=== DGP-Exact V3 Feature Pipeline Complete in {elapsed:.2f}s ({elapsed/60:.2f} mins) ===")

if __name__ == "__main__":
    main()
