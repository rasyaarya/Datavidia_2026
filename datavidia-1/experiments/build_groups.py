"""Bangun kelompok fitur baru (train+test) -> cache/groups/<nama>.parquet. Kunci: shipment_id."""
import os, sys, time
import polars as pl
from common import D, GROUP_DIR
os.makedirs(GROUP_DIR, exist_ok=True)
S = ["train", "test"]
def scan(t): return pl.concat([pl.scan_csv(f"{D}/{s}/{t}.csv", infer_schema_length=100000) for s in S], how="diagonal_relaxed")
def save(df, name):
    df.write_parquet(f"{GROUP_DIR}/{name}.parquet"); print(name, df.shape, flush=True)
want = sys.argv[1:] or ["scan2", "route2", "inv2", "entity"]
t0 = time.time()

if "scan2" in want:   # E3.3: estimasi laten scan yang robust + urutan file
    se = pl.concat([pl.scan_csv(f"{D}/{s}/scan_events.csv").with_row_index("r") for s in S])
    e = pl.col("event_type"); g = pl.col("gap_hours"); q = pl.col("scan_quality").cast(pl.Float64); m = pl.col("is_manual").cast(pl.Float64)
    se = se.with_columns(pl.col("r").rank("ordinal").over("shipment_id").alias("pos"),
                         ((e == "pickup").cast(pl.Int32).cum_sum().over("shipment_id", order_by="r")).alias("pick_no"))
    ag = se.group_by("shipment_id").agg(
        pl.len().alias("sc_n"), (e == "pickup").sum().alias("sc_n_pickup"), (e == "upaya_antar").sum().alias("sc_n_upaya"),
        (e == "selesai").sum().alias("sc_n_selesai"), e.is_in(["sortasi", "transit", "keluar_hub"]).sum().alias("sc_n_mid"),
        g.median().alias("sc_gap_med"), g.quantile(0.75).alias("sc_gap_q75"), g.quantile(0.25).alias("sc_gap_q25"),
        ((g.sum() - g.max() - g.min()) / (pl.len() - 2).clip(1)).alias("sc_gap_trim"),
        q.median().alias("sc_q_med"), q.min().alias("sc_q_min"), (q <= 2).mean().alias("sc_q_low_share"), (q == 1).sum().alias("sc_q1_n"),
        m.mean().alias("sc_manual_share"), m.sum().alias("sc_manual_n"),
        *[(pl.col("device_type") == d).mean().alias(f"sc_dev_{d}") for d in ["manual", "pda", "scanner", "gerbang_otomatis"]],
        g.filter(e == "upaya_antar").mean().alias("sc_gap_upaya"), g.filter(e == "pickup").mean().alias("sc_gap_pickup"),
        q.filter(e == "upaya_antar").mean().alias("sc_q_upaya"), m.filter(e == "upaya_antar").mean().alias("sc_manual_upaya"),
        e.sort_by("r").last().alias("sc_last_ev"), e.sort_by("r").first().alias("sc_first_ev"),
        (pl.col("pick_no") == pl.col("pick_no").max()).sum().alias("sc_n_after_last_pick"),
        ((pl.col("pick_no") == pl.col("pick_no").max()) & (e == "upaya_antar")).sum().alias("sc_upaya_after_last_pick"),
        g.sort_by("r").last().alias("sc_gap_last"), q.sort_by("r").last().alias("sc_q_last"),
        g.max().alias("sc_gap_max2"), g.std().alias("sc_gap_std2"),
    ).with_columns(
        (pl.col("sc_n_selesai") > 0).cast(pl.Int8).alias("sc_ada_selesai"),
        (pl.col("sc_n_upaya") / pl.col("sc_n")).alias("sc_upaya_ratio"),
        (pl.col("sc_n_upaya") * (pl.col("sc_n_selesai") > 0)).alias("sc_upaya_x_selesai"),
        (pl.col("sc_n_upaya") * (pl.col("sc_n_selesai") == 0)).alias("sc_upaya_x_noselesai"),
        pl.col("sc_last_ev").replace_strict({"pickup": 0, "sortasi": 1, "transit": 2, "keluar_hub": 3, "upaya_antar": 4, "selesai": 5}, default=-1).alias("sc_last_ev"),
        pl.col("sc_first_ev").replace_strict({"pickup": 0, "sortasi": 1, "transit": 2, "keluar_hub": 3, "upaya_antar": 4, "selesai": 5}, default=-1).alias("sc_first_ev"),
    ).collect(engine="streaming")
    save(ag.drop(["sc_gap_max2", "sc_gap_std2"]), "scan2"); del ag

if "route2" in want:  # E3.4
    pk = pl.read_csv(f"{D}/train/service_packages.csv").select("package_id", "estimasi_hari")
    sh = scan("shipments").select("shipment_id", "package_id", "hub_id", "distance_km").join(pk.lazy(), on="package_id", how="left")
    rs = scan("route_segments"); md = pl.col("moda")
    ag = rs.group_by("shipment_id").agg(
        pl.len().alias("rt_n"), pl.col("jarak_segmen_km").sum().alias("rt_dist"), pl.col("durasi_jam").sum().alias("rt_dur"),
        pl.col("biaya_segmen").sum().alias("rt_cost"), md.n_unique().alias("rt_n_moda"),
        *[(md == x).sum().alias(f"rt_n_{x}") for x in ["udara", "laut", "kereta", "darat"]],
        pl.col("segmen_hub_id").n_unique().alias("rt_n_hub"),
        (pl.col("durasi_jam") / pl.col("jarak_segmen_km").clip(0.1)).max().alias("rt_slowest"),
        (pl.col("durasi_jam") / pl.col("jarak_segmen_km").clip(0.1)).min().alias("rt_fastest"),
        pl.col("segmen_hub_id").first().alias("_h1"),
    )
    out = sh.join(ag, on="shipment_id", how="left").with_columns(
        (pl.col("rt_dist") / pl.col("rt_dur").clip(0.01)).alias("rt_speed"),
        (pl.col("rt_dur") / (pl.col("estimasi_hari") * 24)).alias("rt_dur_vs_est"),
        (pl.col("rt_dur") - pl.col("estimasi_hari") * 24).alias("rt_dur_minus_est"),
        (pl.col("rt_dist") / pl.col("distance_km").clip(0.1)).alias("rt_dist_ratio"),
        (pl.col("rt_cost") / pl.col("rt_dist").clip(0.1)).alias("rt_cost_per_km"),
        (pl.col("_h1") == pl.col("hub_id")).cast(pl.Int8).alias("rt_first_hub_eq"),
    ).select("shipment_id", pl.selectors.starts_with("rt_")).collect(engine="streaming")
    save(out, "route2"); del out

if "inv2" in want:   # E3.5
    dv = scan("shipments").select("shipment_id", "declared_value")
    iv = scan("invoices"); it = pl.col("invoice_type"); ps = pl.col("payment_status")
    ag = iv.group_by("shipment_id").agg(
        pl.len().alias("iv_n"), (it == "klaim").sum().alias("iv_n_klaim"), (it == "langganan").sum().alias("iv_n_langganan"),
        pl.col("is_penalty").sum().alias("iv_n_penalty"), (ps == "gagal").sum().alias("iv_n_gagal"), (ps == "tertunda").sum().alias("iv_n_tertunda"),
        pl.col("amount").filter(it == "klaim").sum().alias("iv_klaim_amt"), pl.col("amount").filter(it == "pengiriman").sum().alias("iv_kirim_amt"),
        pl.col("days_to_pay").filter(it == "klaim").max().alias("iv_klaim_days"),
        (ps.filter(it == "klaim") != "lunas").sum().alias("iv_klaim_unpaid"),
        (pl.col("discount").fill_null(0) / pl.col("amount").clip(1)).mean().alias("iv_disc_ratio"),
        pl.col("issued_month").filter(it == "klaim").first().alias("iv_klaim_month"),
    )
    out = dv.join(ag, on="shipment_id", how="left").with_columns(
        (pl.col("iv_n_klaim") > 0).cast(pl.Int8).alias("iv_ada_klaim"),
        (pl.col("iv_klaim_amt") / pl.col("declared_value").clip(1)).alias("iv_klaim_vs_value"),
        (pl.col("iv_kirim_amt") / pl.col("declared_value").clip(1)).alias("iv_kirim_vs_value"),
    ).drop("declared_value").collect(engine="streaming")
    save(out, "inv2"); del out

if "entity" in want:  # agregat tanpa label per customer / kurir / hub (train+test bersama, tanpa target -> aman)
    sh = scan("shipments").select("shipment_id", "customer_id", "courier_id", "hub_id", "jumlah_catatan", "flag_alamat_baru", "declared_value", "ship_month")
    sc = pl.read_parquet(f"{GROUP_DIR}/scan2.parquet", columns=["shipment_id", "sc_n_upaya", "sc_gap_med", "sc_q_med", "sc_manual_share", "sc_ada_selesai", "sc_n_pickup"]).lazy()
    iv = pl.read_parquet(f"{GROUP_DIR}/inv2.parquet", columns=["shipment_id", "iv_ada_klaim", "iv_n_penalty"]).lazy()
    x = sh.join(sc, on="shipment_id", how="left").join(iv, on="shipment_id", how="left")
    vals = ["jumlah_catatan", "flag_alamat_baru", "sc_n_upaya", "sc_gap_med", "sc_q_med", "sc_manual_share", "sc_ada_selesai", "sc_n_pickup", "iv_ada_klaim"]
    ex = []
    for ent, pre in [("customer_id", "cu"), ("courier_id", "co"), ("hub_id", "hb")]:
        n = pl.len().over(ent)
        for v in vals:   # rata-rata pengiriman LAIN milik entitas yang sama (leave-one-out, tanpa label)
            ex.append(((pl.col(v).sum().over(ent) - pl.col(v)) / (n - 1).clip(1)).cast(pl.Float32).alias(f"{pre}_loo_{v}"))
        if ent == "customer_id":
            ex.append(pl.col("ship_month").n_unique().over(ent).cast(pl.Float32).alias("cu_n_month"))
    out = x.with_columns(ex).select("shipment_id", pl.selectors.matches("^(cu|co|hb)_")).collect(engine="streaming")
    save(out, "entity"); del out
print(f"selesai {time.time()-t0:.0f}s")
