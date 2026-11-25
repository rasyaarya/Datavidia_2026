"""Stage V6 Hilal-Fusion Feature Builder (Upgraded with Bug Fixes & Matrix Dev)
Authors: Team 'ETS rata kiri, lomba rata kanan'

Features:
1. Robust Scan Latent (scan2):
   - sc_gap_med, sc_gap_q25, sc_gap_q75, sc_gap_trim
   - sc_q_med, sc_q_low_share, sc_q1_n
   - Conditional on upaya_antar: sc_gap_upaya, sc_q_upaya, sc_manual_upaya
   - Post-last-pickup counters: sc_n_after_last_pick, sc_upaya_after_last_pick
   - Latent interactions: sc_upaya_x_selesai, sc_upaya_x_noselesai
2. Route Physical Latent (route2):
   - rt_speed, rt_slowest, rt_fastest, rt_dur_vs_est, rt_dur_minus_est, rt_cost_per_km, rt_first_hub_eq
3. Invoice & Claim Financial Latent (inv2):
   - iv_ada_klaim, iv_klaim_unpaid, iv_n_penalty, iv_disc_ratio, iv_klaim_vs_value, iv_kirim_vs_value
4. Transductive Unlabeled LOO with Zero-Collision Bug Fix + Empirical Bayes Shrunk LOO + Within-Entity Deviations:
   - For n_ent == 1: raw LOO is set to null (NaN) to prevent false-zero collision.
   - Empirical Bayes Shrunk LOO: ((sum - v) + m0 * mu) / (n - 1 + m0)
   - Within-entity deviation: Delta_v = v - LOO_EB (deviation of this shipment from its own entity baseline)
   - cu_n_month: customer temporal span across months.

Outputs strictly aligned by shipment_id (monotonic increasing):
- data/processed/v6_hilal_extra_train.parquet (1,243,617 rows)
- data/processed/v6_hilal_extra_test.parquet  (362,245 rows)
"""

import os
import time
import polars as pl

ROOT = "/home/rasyaarya/lomba/datavidia/Datavidia_2026"
RAW_DIR = f"{ROOT}/data/raw"
PROC_DIR = f"{ROOT}/data/processed"


def main():
    t0 = time.time()
    print("=== Building Upgraded V6 Hilal-Fusion Features (Polars Streaming) ===", flush=True)

    # 1. Robust Scan Latent (scan2) from raw scan_events.csv preserving file row order
    t_scan = time.time()
    se = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/{s}/scan_events.csv").with_row_index("r")
        for s in ["train", "test"]
    ])
    e = pl.col("event_type")
    g = pl.col("gap_hours").cast(pl.Float64)
    q = pl.col("scan_quality").cast(pl.Float64)
    m = pl.col("is_manual").cast(pl.Float64)

    se = se.with_columns(
        ((e == "pickup").cast(pl.Int32).cum_sum().over("shipment_id", order_by="r")).alias("pick_no")
    )

    scan2_cols = [
        "sc_gap_med", "sc_gap_q25", "sc_gap_q75", "sc_gap_trim",
        "sc_q_med", "sc_q_low_share", "sc_q1_n",
        "sc_gap_upaya", "sc_q_upaya", "sc_manual_upaya",
        "sc_n_after_last_pick", "sc_upaya_after_last_pick",
        "sc_upaya_x_selesai", "sc_upaya_x_noselesai",
    ]

    scan2 = (
        se.group_by("shipment_id")
        .agg(
            (e == "upaya_antar").sum().alias("_sc_n_upaya"),
            (e == "selesai").sum().alias("_sc_n_selesai"),
            g.median().alias("sc_gap_med"),
            g.quantile(0.25).alias("sc_gap_q25"),
            g.quantile(0.75).alias("sc_gap_q75"),
            ((g.sum() - g.max() - g.min()) / (pl.len().cast(pl.Int64) - 2).clip(1)).alias("sc_gap_trim"),
            q.median().alias("sc_q_med"),
            (q <= 2).mean().alias("sc_q_low_share"),
            (q == 1).sum().alias("sc_q1_n"),
            g.filter(e == "upaya_antar").mean().alias("sc_gap_upaya"),
            q.filter(e == "upaya_antar").mean().alias("sc_q_upaya"),
            m.filter(e == "upaya_antar").mean().alias("sc_manual_upaya"),
            (pl.col("pick_no") == pl.col("pick_no").max()).sum().alias("sc_n_after_last_pick"),
            ((pl.col("pick_no") == pl.col("pick_no").max()) & (e == "upaya_antar")).sum().alias("sc_upaya_after_last_pick"),
        )
        .with_columns(
            (pl.col("_sc_n_upaya") * (pl.col("_sc_n_selesai") > 0).cast(pl.Int32)).cast(pl.Float32).alias("sc_upaya_x_selesai"),
            (pl.col("_sc_n_upaya") * (pl.col("_sc_n_selesai") == 0).cast(pl.Int32)).cast(pl.Float32).alias("sc_upaya_x_noselesai"),
        )
        .select(["shipment_id"] + [pl.col(c).cast(pl.Float32) for c in scan2_cols])
        .collect(engine="streaming")
    )
    print(f"Built scan2 table: {scan2.shape} in {time.time() - t_scan:.2f}s", flush=True)

    # 2. Route Latent Features (route2)
    t_rt = time.time()
    pk = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/train/service_packages.csv").select("package_id", "estimasi_hari"),
        pl.scan_csv(f"{RAW_DIR}/test/service_packages.csv").select("package_id", "estimasi_hari"),
    ]).unique(subset=["package_id"])

    sh_rt = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/train/shipments.csv").select("shipment_id", "package_id", "hub_id", "distance_km", "declared_value"),
        pl.scan_csv(f"{RAW_DIR}/test/shipments.csv").select("shipment_id", "package_id", "hub_id", "distance_km", "declared_value"),
    ]).join(pk, on="package_id", how="left")

    rs = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/train/route_segments.csv"),
        pl.scan_csv(f"{RAW_DIR}/test/route_segments.csv"),
    ])

    rs_ag = rs.group_by("shipment_id").agg(
        pl.col("jarak_segmen_km").sum().alias("rt_dist"),
        pl.col("durasi_jam").sum().alias("rt_dur"),
        pl.col("biaya_segmen").sum().alias("rt_cost"),
        (pl.col("durasi_jam") / pl.col("jarak_segmen_km").clip(0.1)).max().alias("rt_slowest"),
        (pl.col("durasi_jam") / pl.col("jarak_segmen_km").clip(0.1)).min().alias("rt_fastest"),
        pl.col("segmen_hub_id").first().alias("_first_seg_hub"),
    )

    route2 = (
        sh_rt.join(rs_ag, on="shipment_id", how="left")
        .with_columns(
            (pl.col("rt_dist") / pl.col("rt_dur").clip(0.01)).cast(pl.Float32).alias("rt_speed"),
            (pl.col("rt_dur") / (pl.col("estimasi_hari").cast(pl.Float64) * 24.0).clip(0.1)).cast(pl.Float32).alias("rt_dur_vs_est"),
            (pl.col("rt_dur") - (pl.col("estimasi_hari").cast(pl.Float64) * 24.0)).cast(pl.Float32).alias("rt_dur_minus_est"),
            (pl.col("rt_dist") / pl.col("distance_km").clip(0.1)).cast(pl.Float32).alias("rt_dist_ratio"),
            (pl.col("rt_cost") / pl.col("rt_dist").clip(0.1)).cast(pl.Float32).alias("rt_cost_per_km"),
            (pl.col("_first_seg_hub") == pl.col("hub_id")).cast(pl.Float32).alias("rt_first_hub_eq"),
            pl.col("rt_slowest").cast(pl.Float32),
            pl.col("rt_fastest").cast(pl.Float32),
        )
        .select([
            "shipment_id", "rt_speed", "rt_slowest", "rt_fastest",
            "rt_dur_vs_est", "rt_dur_minus_est", "rt_dist_ratio", "rt_cost_per_km", "rt_first_hub_eq"
        ])
        .collect(engine="streaming")
    )
    print(f"Built route2 table: {route2.shape} in {time.time() - t_rt:.2f}s", flush=True)

    # 3. Invoice Latent Features (inv2)
    t_iv = time.time()
    iv = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/train/invoices.csv"),
        pl.scan_csv(f"{RAW_DIR}/test/invoices.csv"),
    ])
    sh_dv = pl.concat([
        pl.scan_csv(f"{RAW_DIR}/train/shipments.csv").select("shipment_id", "declared_value"),
        pl.scan_csv(f"{RAW_DIR}/test/shipments.csv").select("shipment_id", "declared_value"),
    ])

    it = pl.col("invoice_type")
    ps = pl.col("payment_status")
    iv_ag = iv.group_by("shipment_id").agg(
        (it == "klaim").sum().alias("_iv_n_klaim"),
        pl.col("is_penalty").sum().alias("iv_n_penalty"),
        pl.col("amount").filter(it == "klaim").sum().alias("_iv_klaim_amt"),
        pl.col("amount").filter(it == "pengiriman").sum().alias("_iv_kirim_amt"),
        (ps.filter(it == "klaim") != "lunas").sum().alias("iv_klaim_unpaid"),
        (pl.col("discount").fill_null(0.0) / pl.col("amount").clip(1.0)).mean().alias("iv_disc_ratio"),
    )

    inv2 = (
        sh_dv.join(iv_ag, on="shipment_id", how="left")
        .with_columns(
            (pl.col("_iv_n_klaim") > 0).cast(pl.Float32).alias("iv_ada_klaim"),
            pl.col("iv_klaim_unpaid").cast(pl.Float32),
            pl.col("iv_n_penalty").cast(pl.Float32),
            pl.col("iv_disc_ratio").cast(pl.Float32),
            (pl.col("_iv_klaim_amt").fill_null(0.0) / pl.col("declared_value").clip(1.0)).cast(pl.Float32).alias("iv_klaim_vs_value"),
            (pl.col("_iv_kirim_amt").fill_null(0.0) / pl.col("declared_value").clip(1.0)).cast(pl.Float32).alias("iv_kirim_vs_value"),
        )
        .select([
            "shipment_id", "iv_ada_klaim", "iv_klaim_unpaid", "iv_n_penalty",
            "iv_disc_ratio", "iv_klaim_vs_value", "iv_kirim_vs_value"
        ])
        .collect(engine="streaming")
    )
    print(f"Built inv2 table: {inv2.shape} in {time.time() - t_iv:.2f}s", flush=True)

    # 4. Transductive Unlabeled LOO with Bug Fixes + Empirical Bayes + Within-Entity Deviations
    t_ent = time.time()
    base_needed = [
        "shipment_id", "customer_id", "courier_id", "hub_id", "ship_month",
        "jumlah_catatan", "flag_alamat_baru", "sc_cnt_upaya",
        "sc_rate_manual", "sc_has_selesai", "sc_cnt_pickup", "inv_has_klaim"
    ]
    tr_base = pl.read_parquet(f"{PROC_DIR}/train_features_v5.parquet", columns=base_needed).with_columns(
        pl.lit(1, dtype=pl.Int8).alias("_is_train")
    )
    te_base = pl.read_parquet(f"{PROC_DIR}/test_features_v5.parquet", columns=base_needed).with_columns(
        pl.lit(0, dtype=pl.Int8).alias("_is_train")
    )

    all_df = (
        pl.concat([tr_base, te_base], how="vertical")
        .join(scan2, on="shipment_id", how="left")
        .join(route2, on="shipment_id", how="left")
        .join(inv2, on="shipment_id", how="left")
    )

    loo_vals = [
        "jumlah_catatan", "flag_alamat_baru", "sc_cnt_upaya",
        "sc_gap_med", "sc_q_med", "sc_rate_manual",
        "sc_has_selesai", "sc_cnt_pickup", "inv_has_klaim"
    ]

    # Precalculate global means for Empirical Bayes shrinkage
    global_means = {}
    for v in loo_vals:
        global_means[v] = float(all_df[v].mean() or 0.0)

    # Prior shrinkage strengths
    M0 = {"customer_id": 10.0, "courier_id": 25.0, "hub_id": 50.0}

    loo_exprs = []
    new_cols = []
    for ent, pre in [("customer_id", "cu"), ("courier_id", "co"), ("hub_id", "hb")]:
        n_ent = pl.len().over(ent).cast(pl.Float64)
        m0 = M0[ent]
        for v in loo_vals:
            mu = global_means[v]
            v_clean = pl.col(v).cast(pl.Float64).fill_null(mu)

            # 1. Raw LOO with bug fix: if n_ent == 1, set to null (NaN) so no collision with true 0.0
            raw_col = f"{pre}_loo_{v}"
            new_cols.append(raw_col)
            loo_exprs.append(
                pl.when(n_ent > 1.0)
                .then((v_clean.sum().over(ent) - v_clean) / (n_ent - 1.0))
                .otherwise(None)
                .cast(pl.Float32)
                .alias(raw_col)
            )

            # 2. Empirical Bayes Shrunk LOO: always smooth towards global mean
            eb_col = f"{pre}_eb_loo_{v}"
            new_cols.append(eb_col)
            loo_exprs.append(
                (((v_clean.sum().over(ent) - v_clean) + m0 * mu) / (n_ent - 1.0 + m0))
                .cast(pl.Float32)
                .alias(eb_col)
            )

            # 3. Within-Entity Residual Deviation: Delta = v - LOO_EB
            dev_col = f"{pre}_dev_{v}"
            new_cols.append(dev_col)
            loo_exprs.append(
                (v_clean - (((v_clean.sum().over(ent) - v_clean) + m0 * mu) / (n_ent - 1.0 + m0)))
                .cast(pl.Float32)
                .alias(dev_col)
            )

        if ent == "customer_id":
            new_cols.append("cu_n_month")
            loo_exprs.append(
                pl.col("ship_month").n_unique().over(ent).cast(pl.Float32).alias("cu_n_month")
            )

    all_df = all_df.with_columns(loo_exprs)

    extra_feature_cols = (
        scan2_cols +
        ["rt_speed", "rt_slowest", "rt_fastest", "rt_dur_vs_est", "rt_dur_minus_est", "rt_dist_ratio", "rt_cost_per_km", "rt_first_hub_eq"] +
        ["iv_ada_klaim", "iv_klaim_unpaid", "iv_n_penalty", "iv_disc_ratio", "iv_klaim_vs_value", "iv_kirim_vs_value"] +
        new_cols
    )
    print(f"Total V6 Hilal-Fusion extra features: {len(extra_feature_cols)} in {time.time() - t_ent:.2f}s", flush=True)

    tr_out = (
        all_df.filter(pl.col("_is_train") == 1)
        .select(["shipment_id"] + extra_feature_cols)
        .sort("shipment_id")
    )
    te_out = (
        all_df.filter(pl.col("_is_train") == 0)
        .select(["shipment_id"] + extra_feature_cols)
        .sort("shipment_id")
    )

    assert len(tr_out) == len(tr_base) == 1243617
    assert len(te_out) == len(te_base) == 362245
    assert (tr_out["shipment_id"] == tr_base["shipment_id"]).all()
    assert (te_out["shipment_id"] == te_base["shipment_id"]).all()

    tr_path = f"{PROC_DIR}/v6_hilal_extra_train.parquet"
    te_path = f"{PROC_DIR}/v6_hilal_extra_test.parquet"
    tr_out.write_parquet(tr_path)
    te_out.write_parquet(te_path)
    print(f"Saved {tr_path} {tr_out.shape} and {te_path} {te_out.shape} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
