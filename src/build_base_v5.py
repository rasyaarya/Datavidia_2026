"""Build deterministic relational base tables for Datavidia V5 Stage 1 with domain fixes and surge features."""

from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FOLDS_PATH = PROCESSED_DIR / "folds_5stratified_seed42.parquet"
TRAIN_OUT = PROCESSED_DIR / "base_train_v5.parquet"
TEST_OUT = PROCESSED_DIR / "base_test_v5.parquet"

EXPECTED_TRAIN_ROWS = 1_243_617
EXPECTED_TEST_ROWS = 362_245

NOISE_COLUMNS = [
    "skor_prioritas_kirim",
    "indeks_rute_sekunder",
    "faktor_muatan_internal",
    "varian_cuaca_rute",
    "indeks_waktu_proses",
    "skor_kualitas_cek",
]

CONTEXT_CONFIG = {
    "goods_category": ["declared_value", "weight_kg", "inv_base_amt"],
    "package_id": ["rt_sum_durasi", "sc_sum_gap", "inv_base_amt", "distance_km"],
    "hub_type": ["sc_sum_gap", "inv_base_days"],
}

REQUIRED_NEW_COLUMNS = [
    "cust_notif",
    "cust_sub_bill",
    "prm_start_m",
    "prm_end_m",
    "prm_is_valid_month",
    "is_weekend",
    "sc_n_device_types",
    "sc_cnt_dev_scanner",
    "sc_cnt_dev_pda",
    "sc_cnt_dev_gate",
    "sc_cnt_dev_manual",
    "sc_rate_dev_scanner",
    "sc_rate_dev_pda",
    "sc_rate_dev_gate",
    "sc_rate_dev_manual",
    "sc_first_event",
    "sc_last_event",
    "sc_first_gap",
    "sc_last_gap",
    "sc_first_qual",
    "sc_last_qual",
    "sc_last_manual",
    "sc_last_device",
    "sc_qual_trend",
    "sc_gap_trend",
    "sc_last_is_selesai",
    "sc_last_is_upaya",
    "sc_cnt_upaya_upaya",
    "sc_cnt_keluar_upaya",
    "rt_s1_speed",
    "rt_s2_speed",
    "rt_s3_speed",
    "rt_s1_cost_per_km",
    "rt_s2_cost_per_km",
    "rt_s3_cost_per_km",
    "rt_last_seg_durasi",
    "rt_last_seg_speed",
    "inv_base_to_pkg_cost",
    "damage_vs_fail_index",
    "lost_vs_return_when_claim",
    "cust_address_risk",
    "courier_risk_index",
    "hub_congestion_index",
    "hub_pressure_ratio",
    "hub_load_per_auto",
    "hub_month_avg_gap",
    "hub_month_avg_qual",
    "hub_month_gap_surge_ratio",
    "hub_month_gap_surge_diff",
    "hub_month_qual_surge_diff",
    "sc_gap_diff_hub_month",
]

SQL_TEMPLATE = r"""
WITH s_base AS (
    SELECT
        s.* EXCLUDE (__NOISE_COLUMNS__),
        s.fragility_flag AS is_fragile,
        CAST(CASE WHEN s.ship_dow IN (0, 6) THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
        __BASE_EXTRA__
    FROM read_csv_auto('__SPLIT_DIR__/shipments.csv') s
    __FOLDS_JOIN__
),
sc_raw AS (
    SELECT *, row_number() OVER () AS seq_id
    FROM read_csv_auto('__SPLIT_DIR__/scan_events.csv')
),
sc_lag AS (
    SELECT 
        shipment_id,
        seq_id,
        event_type,
        gap_hours,
        scan_quality,
        device_type,
        is_manual,
        lag(event_type) OVER (PARTITION BY shipment_id ORDER BY seq_id) as prev_event
    FROM sc_raw
),
sc_agg AS (
    SELECT
        shipment_id,
        count(*) AS sc_n_scans,
        sum(gap_hours) AS sc_sum_gap,
        avg(gap_hours) AS sc_avg_gap,
        max(gap_hours) AS sc_max_gap,
        min(gap_hours) AS sc_min_gap,
        stddev_pop(gap_hours) AS sc_std_gap,
        avg(scan_quality) AS sc_avg_qual,
        min(scan_quality) AS sc_min_qual,
        max(scan_quality) AS sc_max_qual,
        stddev_pop(scan_quality) AS sc_std_qual,
        sum(is_manual) AS sc_sum_manual,
        avg(is_manual) AS sc_rate_manual,
        sum(CASE WHEN event_type = 'pickup' THEN 1 ELSE 0 END) AS sc_cnt_pickup,
        sum(CASE WHEN event_type = 'upaya_antar' THEN 1 ELSE 0 END) AS sc_cnt_upaya,
        sum(CASE WHEN event_type = 'selesai' THEN 1 ELSE 0 END) AS sc_cnt_selesai,
        sum(CASE WHEN event_type = 'keluar_hub' THEN 1 ELSE 0 END) AS sc_cnt_keluar,
        sum(CASE WHEN event_type = 'sortasi' THEN 1 ELSE 0 END) AS sc_cnt_sortasi,
        sum(CASE WHEN event_type = 'transit' THEN 1 ELSE 0 END) AS sc_cnt_transit,
        sum(CASE WHEN scan_quality <= 2 THEN 1 ELSE 0 END) AS sc_cnt_low_qual,
        max(CASE WHEN event_type = 'selesai' THEN 1 ELSE 0 END) AS sc_has_selesai,
        max(CASE WHEN event_type = 'upaya_antar' THEN 1 ELSE 0 END) AS sc_has_upaya,
        count(DISTINCT device_type) AS sc_n_device_types,
        sum(CASE WHEN device_type = 'scanner' THEN 1 ELSE 0 END) AS sc_cnt_dev_scanner,
        sum(CASE WHEN device_type = 'pda' THEN 1 ELSE 0 END) AS sc_cnt_dev_pda,
        sum(CASE WHEN device_type = 'gerbang_otomatis' THEN 1 ELSE 0 END) AS sc_cnt_dev_gate,
        sum(CASE WHEN device_type = 'manual' THEN 1 ELSE 0 END) AS sc_cnt_dev_manual,
        avg(CASE WHEN device_type = 'scanner' THEN 1.0 ELSE 0.0 END) AS sc_rate_dev_scanner,
        avg(CASE WHEN device_type = 'pda' THEN 1.0 ELSE 0.0 END) AS sc_rate_dev_pda,
        avg(CASE WHEN device_type = 'gerbang_otomatis' THEN 1.0 ELSE 0.0 END) AS sc_rate_dev_gate,
        avg(CASE WHEN device_type = 'manual' THEN 1.0 ELSE 0.0 END) AS sc_rate_dev_manual,
        arg_min(event_type, seq_id) AS sc_first_event,
        arg_max(event_type, seq_id) AS sc_last_event,
        arg_min(gap_hours, seq_id) AS sc_first_gap,
        arg_max(gap_hours, seq_id) AS sc_last_gap,
        arg_min(scan_quality, seq_id) AS sc_first_qual,
        arg_max(scan_quality, seq_id) AS sc_last_qual,
        arg_max(is_manual, seq_id) AS sc_last_manual,
        arg_max(device_type, seq_id) AS sc_last_device,
        sum(CASE WHEN prev_event = 'upaya_antar' AND event_type = 'upaya_antar' THEN 1 ELSE 0 END) AS sc_cnt_upaya_upaya,
        sum(CASE WHEN prev_event = 'keluar_hub' AND event_type = 'upaya_antar' THEN 1 ELSE 0 END) AS sc_cnt_keluar_upaya
    FROM sc_lag
    GROUP BY shipment_id
),
hub_m AS (
    SELECT s.hub_id, s.ship_month, avg(sc.gap_hours) as hub_m_gap, avg(sc.scan_quality) as hub_m_qual
    FROM read_csv_auto('__SPLIT_DIR__/shipments.csv') s
    JOIN read_csv_auto('__SPLIT_DIR__/scan_events.csv') sc ON s.shipment_id = sc.shipment_id
    GROUP BY s.hub_id, s.ship_month
),
hub_a AS (
    SELECT hub_id, avg(hub_m_gap) as hub_a_gap, avg(hub_m_qual) as hub_a_qual
    FROM hub_m
    GROUP BY hub_id
),
rt_piv AS (
    SELECT
        shipment_id,
        count(*) AS rt_n_seg,
        count(DISTINCT moda) AS rt_n_uniq_moda,
        sum(durasi_jam) AS rt_sum_durasi,
        avg(durasi_jam) AS rt_avg_durasi,
        max(durasi_jam) AS rt_max_durasi,
        min(durasi_jam) AS rt_min_durasi,
        stddev_pop(durasi_jam) AS rt_std_durasi,
        sum(biaya_segmen) AS rt_sum_biaya,
        avg(biaya_segmen) AS rt_avg_biaya,
        avg(jarak_segmen_km / NULLIF(durasi_jam, 0)) AS rt_avg_speed,
        min(jarak_segmen_km / NULLIF(durasi_jam, 0)) AS rt_min_speed,
        max(jarak_segmen_km / NULLIF(durasi_jam, 0)) AS rt_max_speed,
        sum(CASE WHEN moda = 'darat' THEN 1 ELSE 0 END) AS rt_cnt_darat,
        sum(CASE WHEN moda = 'udara' THEN 1 ELSE 0 END) AS rt_cnt_udara,
        sum(CASE WHEN moda = 'laut' THEN 1 ELSE 0 END) AS rt_cnt_laut,
        sum(CASE WHEN moda = 'kereta' THEN 1 ELSE 0 END) AS rt_cnt_kereta,
        sum(CASE WHEN durasi_jam IS NULL THEN 1 ELSE 0 END) AS rt_has_null_dur,
        max(CASE WHEN urutan = 1 THEN moda END) AS rt_s1_moda,
        max(CASE WHEN urutan = 1 THEN jarak_segmen_km END) AS rt_s1_jarak,
        max(CASE WHEN urutan = 1 THEN durasi_jam END) AS rt_s1_durasi,
        max(CASE WHEN urutan = 1 THEN biaya_segmen END) AS rt_s1_biaya,
        max(CASE WHEN urutan = 2 THEN moda END) AS rt_s2_moda,
        max(CASE WHEN urutan = 2 THEN jarak_segmen_km END) AS rt_s2_jarak,
        max(CASE WHEN urutan = 2 THEN durasi_jam END) AS rt_s2_durasi,
        max(CASE WHEN urutan = 2 THEN biaya_segmen END) AS rt_s2_biaya,
        max(CASE WHEN urutan = 3 THEN moda END) AS rt_s3_moda,
        max(CASE WHEN urutan = 3 THEN jarak_segmen_km END) AS rt_s3_jarak,
        max(CASE WHEN urutan = 3 THEN durasi_jam END) AS rt_s3_durasi,
        max(CASE WHEN urutan = 3 THEN biaya_segmen END) AS rt_s3_biaya,
        arg_max(durasi_jam, urutan) AS rt_last_seg_durasi,
        arg_max(jarak_segmen_km / (durasi_jam + 0.01), urutan) AS rt_last_seg_speed
    FROM read_csv_auto('__SPLIT_DIR__/route_segments.csv')
    GROUP BY shipment_id
),
inv_piv AS (
    SELECT
        shipment_id,
        max(CASE WHEN invoice_type <> 'klaim' THEN invoice_type END) AS inv_base_type,
        max(CASE WHEN invoice_type <> 'klaim' THEN amount END) AS inv_base_amt,
        max(CASE WHEN invoice_type <> 'klaim' THEN discount END) AS inv_base_disc,
        max(CASE WHEN invoice_type <> 'klaim' THEN tax END) AS inv_base_tax,
        max(CASE WHEN invoice_type <> 'klaim' THEN payment_method END) AS inv_base_pmeth,
        max(CASE WHEN invoice_type <> 'klaim' THEN payment_status END) AS inv_base_pstat,
        max(CASE WHEN invoice_type <> 'klaim' THEN days_to_pay END) AS inv_base_days,
        max(CASE WHEN invoice_type <> 'klaim' THEN is_penalty END) AS inv_base_pen,
        max(CASE WHEN invoice_type <> 'klaim' AND discount IS NULL THEN 1 ELSE 0 END) AS inv_disc_is_null,
        max(CASE WHEN invoice_type = 'klaim' THEN 1 ELSE 0 END) AS inv_has_klaim,
        max(CASE WHEN invoice_type = 'klaim' THEN amount ELSE 0 END) AS inv_klaim_amt,
        max(CASE WHEN invoice_type = 'klaim' THEN discount ELSE 0 END) AS inv_klaim_disc,
        max(CASE WHEN invoice_type = 'klaim' THEN tax ELSE 0 END) AS inv_klaim_tax,
        max(CASE WHEN invoice_type = 'klaim' THEN payment_method END) AS inv_klaim_pmeth,
        max(CASE WHEN invoice_type = 'klaim' THEN payment_status END) AS inv_klaim_pstat,
        max(CASE WHEN invoice_type = 'klaim' THEN days_to_pay ELSE -1 END) AS inv_klaim_days,
        max(CASE WHEN invoice_type = 'klaim' THEN is_penalty ELSE 0 END) AS inv_klaim_pen
    FROM read_csv_auto('__SPLIT_DIR__/invoices.csv')
    GROUP BY shipment_id
)
SELECT
    s_base.*,
    c.metode_notifikasi AS cust_notif,
    c.tagihan_langganan AS cust_sub_bill,
    c.credit_score AS cust_credit,
    c.preferred_payment AS cust_pref_pay,
    c.address_quality AS cust_addr_qual,
    c.complaint_index AS cust_complaint,
    c.tenure_months AS cust_tenure,
    c.is_business AS cust_is_biz,
    c.is_verified AS cust_verified,
    c.region AS cust_region,
    c.segment AS cust_segment,
    c.loyalty_tier AS cust_loyalty,
    c.kota_tipe AS cust_kota_tipe,
    cr.vehicle_type AS cour_vehicle,
    cr.experience_years AS cour_exp,
    cr.courier_score AS cour_score,
    cr.shift_code AS cour_shift,
    cr.contract_type AS cour_contract,
    cr.training_level AS cour_train_lvl,
    cr.jarak_domisili_hub_km AS cour_jarak_dom,
    cr.kapasitas_muatan_kg AS cour_kapasitas,
    cr.sertifikasi_hazardous AS cour_hazard,
    h.region AS hub_region,
    h.hub_type AS hub_type,
    h.automation_level AS hub_auto,
    h.capacity_index AS hub_cap,
    h.density_index AS hub_dens,
    h.luas_gudang_m2 AS hub_luas,
    h.jam_buka AS hub_buka,
    h.jam_tutup AS hub_tutup,
    p.speed_class AS pkg_speed,
    p.handling_class AS pkg_handling,
    p.insurance_default AS pkg_ins_def,
    p.cod_allowed AS pkg_cod_allow,
    p.cost_multiplier AS pkg_cost_mult,
    p.max_weight_kg AS pkg_max_wt,
    p.fragile_score AS pkg_fragile,
    p.estimasi_hari AS pkg_est_hari,
    p.biaya_dasar AS pkg_biaya_dasar,
    pr.nama_promo AS prm_nama,
    pr.tipe_promo AS prm_tipe,
    pr.diskon_persen AS prm_diskon,
    pr.bulan_mulai AS prm_start_m,
    pr.bulan_akhir AS prm_end_m,
    CASE
        WHEN s_base.is_promo = 0 THEN 0
        WHEN pr.bulan_mulai <= pr.bulan_akhir THEN
            CASE WHEN s_base.ship_month BETWEEN pr.bulan_mulai AND pr.bulan_akhir THEN 1 ELSE 0 END
        ELSE
            CASE WHEN s_base.ship_month >= pr.bulan_mulai OR s_base.ship_month <= pr.bulan_akhir THEN 1 ELSE 0 END
    END AS prm_is_valid_month,
    sc_agg.* EXCLUDE (shipment_id),
    (sc_agg.sc_last_qual - sc_agg.sc_first_qual)::FLOAT AS sc_qual_trend,
    (sc_agg.sc_last_gap - sc_agg.sc_first_gap)::FLOAT AS sc_gap_trend,
    CAST(sc_agg.sc_last_event = 'selesai' AS TINYINT) AS sc_last_is_selesai,
    CAST(sc_agg.sc_last_event = 'upaya_antar' AS TINYINT) AS sc_last_is_upaya,
    rt_piv.* EXCLUDE (shipment_id),
    (rt_piv.rt_s1_jarak / (rt_piv.rt_s1_durasi + 0.01))::FLOAT AS rt_s1_speed,
    (rt_piv.rt_s2_jarak / (rt_piv.rt_s2_durasi + 0.01))::FLOAT AS rt_s2_speed,
    (rt_piv.rt_s3_jarak / (rt_piv.rt_s3_durasi + 0.01))::FLOAT AS rt_s3_speed,
    (rt_piv.rt_s1_biaya / (rt_piv.rt_s1_jarak + 0.01))::FLOAT AS rt_s1_cost_per_km,
    (rt_piv.rt_s2_biaya / (rt_piv.rt_s2_jarak + 0.01))::FLOAT AS rt_s2_cost_per_km,
    (rt_piv.rt_s3_biaya / (rt_piv.rt_s3_jarak + 0.01))::FLOAT AS rt_s3_cost_per_km,
    inv_piv.* EXCLUDE (shipment_id),
    (inv_piv.inv_base_amt - inv_piv.inv_base_disc + inv_piv.inv_base_tax)::FLOAT AS inv_net_amt,
    (inv_piv.inv_base_disc / (inv_piv.inv_base_amt + 1.0))::FLOAT AS inv_disc_ratio,
    (inv_piv.inv_base_amt / (s_base.declared_value + 1.0))::FLOAT AS inv_base_to_decl,
    (inv_piv.inv_klaim_amt / (s_base.declared_value + 1.0))::FLOAT AS inv_klaim_to_decl,
    (inv_piv.inv_klaim_amt / (inv_piv.inv_base_amt + 1.0))::FLOAT AS inv_klaim_to_base,
    (inv_piv.inv_base_days - p.estimasi_hari)::FLOAT AS inv_days_diff,
    (inv_piv.inv_base_amt / (p.biaya_dasar + 1.0))::FLOAT AS inv_base_to_pkg_cost,
    CAST(s_base.volume_l IS NULL AS TINYINT) AS is_vol_null,
    ln(1.0 + s_base.declared_value)::FLOAT AS log_declared_value,
    ln(1.0 + s_base.distance_km)::FLOAT AS log_distance_km,
    (s_base.weight_kg / (p.max_weight_kg + 0.01))::FLOAT AS weight_to_pkg_max,
    (s_base.volume_l / (s_base.weight_kg + 0.01))::FLOAT AS vol_to_weight,
    (s_base.berat_volumetrik - s_base.weight_kg)::FLOAT AS volumetric_diff,
    CAST((s_base.ship_hour < h.jam_buka) OR (s_base.ship_hour > h.jam_tutup) AS TINYINT) AS is_outside_hub_hours,
    CAST(c.region = s_base.dest_region AS TINYINT) AS is_same_region_cust_dest,
    CAST(h.region = s_base.dest_region AS TINYINT) AS is_same_region_hub_dest,
    (sc_agg.sc_cnt_upaya / (sc_agg.sc_n_scans + 0.01))::FLOAT AS sc_upaya_ratio,
    (sc_agg.sc_max_gap / (sc_agg.sc_sum_gap + 0.01))::FLOAT AS sc_gap_ratio,
    (sc_agg.sc_sum_gap / (s_base.distance_km + 1.0))::FLOAT AS sc_gap_per_km,
    (s_base.distance_km / (rt_piv.rt_sum_durasi + 0.01))::FLOAT AS rt_overall_speed,
    (rt_piv.rt_min_speed / (rt_piv.rt_max_speed + 0.01))::FLOAT AS rt_speed_ratio,
    (rt_piv.rt_sum_durasi / (p.estimasi_hari * 24.0 + 0.01))::FLOAT AS rt_durasi_vs_pkg_est,
    (rt_piv.rt_sum_biaya / (s_base.distance_km + 1.0))::FLOAT AS rt_cost_per_km,
    -- FIXED V5 DOMAIN FORMULAS --
    ((rt_piv.rt_avg_speed / (sc_agg.sc_avg_qual + 0.1)) * (1.0 + s_base.is_fragile * 2.0))::FLOAT AS damage_vs_fail_index,
    (inv_piv.inv_klaim_amt / (inv_piv.inv_base_amt + 1.0))::FLOAT AS lost_vs_return_when_claim,
    ((6.0 - cr.courier_score) * (5.0 - sc_agg.sc_avg_qual)
        / ((6.0 - c.address_quality) * (1.0 + s_base.jumlah_catatan + s_base.flag_alamat_baru)))::FLOAT
        AS courier_vs_customer_fault_ratio,
    ((10.0 - c.address_quality) * (1.0 + s_base.flag_alamat_baru * 2.0))::FLOAT AS cust_address_risk,
    ((5.0 - cr.courier_score) * (1.0 + cr.sertifikasi_hazardous * 0.5))::FLOAT AS courier_risk_index,
    (h.density_index * h.capacity_index)::FLOAT AS hub_congestion_index,
    (h.density_index / (h.capacity_index + 0.1))::FLOAT AS hub_pressure_ratio,
    (h.capacity_index / (h.automation_level + 1.0))::FLOAT AS hub_load_per_auto,
    -- V5 SPATIOTEMPORAL SURGE FEATURES --
    hm.hub_m_gap::FLOAT AS hub_month_avg_gap,
    hm.hub_m_qual::FLOAT AS hub_month_avg_qual,
    (hm.hub_m_gap / (ha.hub_a_gap + 0.01))::FLOAT AS hub_month_gap_surge_ratio,
    (hm.hub_m_gap - ha.hub_a_gap)::FLOAT AS hub_month_gap_surge_diff,
    (hm.hub_m_qual - ha.hub_a_qual)::FLOAT AS hub_month_qual_surge_diff,
    (sc_agg.sc_avg_gap - hm.hub_m_gap)::FLOAT AS sc_gap_diff_hub_month
FROM s_base
LEFT JOIN read_csv_auto('__SPLIT_DIR__/customers.csv') c ON s_base.customer_id = c.customer_id
LEFT JOIN read_csv_auto('__SPLIT_DIR__/couriers.csv') cr ON s_base.courier_id = cr.courier_id
LEFT JOIN read_csv_auto('__SPLIT_DIR__/hubs.csv') h ON s_base.hub_id = h.hub_id
LEFT JOIN read_csv_auto('__SPLIT_DIR__/service_packages.csv') p ON s_base.package_id = p.package_id
LEFT JOIN read_csv_auto('__SPLIT_DIR__/promotions.csv') pr ON s_base.promo_id = pr.promo_id
LEFT JOIN sc_agg ON s_base.shipment_id = sc_agg.shipment_id
LEFT JOIN hub_m hm ON s_base.hub_id = hm.hub_id AND s_base.ship_month = hm.ship_month
LEFT JOIN hub_a ha ON s_base.hub_id = ha.hub_id
LEFT JOIN rt_piv ON s_base.shipment_id = rt_piv.shipment_id
LEFT JOIN inv_piv ON s_base.shipment_id = inv_piv.shipment_id
ORDER BY s_base.shipment_id
"""


def build_sql(split: str) -> str:
    split_dir = (RAW_DIR / split).as_posix()
    if split == "train":
        base_extra = "f.fold"
        folds_join = f"JOIN read_parquet('{FOLDS_PATH.as_posix()}') f ON s.shipment_id = f.shipment_id"
    elif split == "test":
        base_extra = "-1::INTEGER AS fold, 'test'::VARCHAR AS status_penanganan"
        folds_join = ""
    else:
        raise ValueError(f"Unknown split: {split}")

    return (
        SQL_TEMPLATE.replace("__SPLIT_DIR__", split_dir)
        .replace("__NOISE_COLUMNS__", ", ".join(NOISE_COLUMNS))
        .replace("__BASE_EXTRA__", base_extra)
        .replace("__FOLDS_JOIN__", folds_join)
    )


def optimize_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        dtype = df[col].dtype
        if col in {"shipment_id", "status_penanganan"}:
            continue
        if isinstance(dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_float_dtype(dtype):
            values = df[col].to_numpy(dtype=np.float32, copy=False)
            if np.isinf(values).any():
                raise ValueError(f"Infinite values found in {col}")
            df[col] = values
        elif pd.api.types.is_bool_dtype(dtype):
            df[col] = df[col].astype(np.int8)
        elif pd.api.types.is_integer_dtype(dtype):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            df[col] = df[col].astype("category")
    return df


def unify_categories(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    for col in train.columns:
        train_dtype = train[col].dtype
        if isinstance(train_dtype, pd.CategoricalDtype):
            categories = train_dtype.categories.union(test[col].dtype.categories, sort=False)
            dtype = pd.CategoricalDtype(categories=categories)
            train[col] = train[col].astype(dtype)
            test[col] = test[col].astype(dtype)
    return train, test


def add_contextual_ratios(df_all: pd.DataFrame) -> pd.DataFrame:
    for group_col, value_cols in CONTEXT_CONFIG.items():
        means = df_all.groupby(group_col, observed=True)[value_cols].transform("mean")
        for value_col in value_cols:
            df_all[f"rel_{value_col}_by_{group_col}"] = (
                df_all[value_col] / (means[value_col] + 1e-3)
            ).astype(np.float32)
    return df_all


def verify_outputs() -> None:
    for split, path, expected_rows in [
        ("train", TRAIN_OUT, EXPECTED_TRAIN_ROWS),
        ("test", TEST_OUT, EXPECTED_TEST_ROWS),
    ]:
        ids = pd.read_parquet(path, columns=["shipment_id"])["shipment_id"]
        if len(ids) != expected_rows:
            raise AssertionError(f"{split}: expected {expected_rows} rows, got {len(ids)}")
        if not ids.is_monotonic_increasing or ids.duplicated().any():
            raise AssertionError(f"{split}: shipment_id must be unique and strictly sorted")

        columns = pq.ParquetFile(path).schema_arrow.names
        missing = sorted(set(REQUIRED_NEW_COLUMNS) - set(columns))
        if missing:
            raise AssertionError(f"{split}: missing required columns: {missing}")
        leaked_noise = sorted(set(NOISE_COLUMNS) & set(columns))
        if leaked_noise:
            raise AssertionError(f"{split}: noise columns present: {leaked_noise}")
        forbidden = [
            col
            for col in columns
            if col.startswith(("te_", "ws_cust_", "customer_id_mean_", "customer_id_diff_",
                               "courier_id_mean_", "courier_id_diff_", "hub_id_mean_", "hub_id_diff_"))
        ]
        if forbidden:
            raise AssertionError(f"{split}: target/entity-derived columns leaked into base: {forbidden}")
        print(f"Verified {split}: {len(ids):,} rows, {len(columns)} columns, sorted unique IDs")


def main() -> None:
    start_time = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Building Base Tables V5 (with Domain Ratio Fixes & Spatiotemporal Surge) ===")

    con = duckdb.connect()
    con.execute("SET threads = 8")
    con.execute("SET preserve_insertion_order = true")

    frames: dict[str, pd.DataFrame] = {}
    for split in ("train", "test"):
        query_start = time.time()
        sql = build_sql(split)
        if not sql.rstrip().endswith("ORDER BY s_base.shipment_id"):
            raise AssertionError("SQL query must end with ORDER BY s_base.shipment_id")
        print(f"Executing {split} relational query...")
        frames[split] = con.execute(sql).df()
        print(f"  {split}: {frames[split].shape} in {time.time() - query_start:.2f}s")
    con.close()

    df_all = pd.concat([frames["train"], frames["test"]], ignore_index=True)
    del frames
    df_all = add_contextual_ratios(df_all)

    train_mask = df_all["fold"].to_numpy() >= 0
    df_train = df_all.loc[train_mask].copy()
    df_test = df_all.loc[~train_mask].copy()
    del df_all

    df_train = optimize_types(df_train)
    df_test = optimize_types(df_test)
    df_train, df_test = unify_categories(df_train, df_test)

    for split, frame, path in [("train", df_train, TRAIN_OUT), ("test", df_test, TEST_OUT)]:
        print(f"Saving {path.name}: {frame.shape}...")
        frame.to_parquet(path, index=False, compression="snappy")
        print(f"  Size: {os.path.getsize(path) / (1024 ** 2):.1f} MiB")

    del df_train, df_test
    verify_outputs()
    print(f"=== Base Tables V5 complete in {time.time() - start_time:.2f}s ===")


if __name__ == "__main__":
    main()

