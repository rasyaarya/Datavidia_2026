import polars as pl, numpy as np
from scipy.stats import chi2_contingency
D = "/home/hilal/.cache/kagglehub/competitions/task-1-datavidia-11-0/Task-1-Datavidia-11.0"
T = "status_penanganan"
tr = pl.read_csv(f"{D}/train/shipments.csv", infer_schema_length=None)
te = pl.read_csv(f"{D}/test/shipments.csv", infer_schema_length=None)
hubs = pl.read_csv(f"{D}/train/hubs.csv"); cust = pl.read_csv(f"{D}/train/customers.csv", columns=["customer_id", "region"])
def cv(a, b):
    ct = pl.DataFrame({"a": a, "b": b}).group_by(["a", "b"]).len().pivot(on="b", index="a", values="len").fill_null(0).drop("a").to_numpy()
    chi2 = chi2_contingency(ct, correction=False)[0]; n = ct.sum(); r, k = ct.shape
    return np.sqrt(max(0, chi2 / n - (k-1)*(r-1)/(n-1)) / (min(r, k) - 1))
print("Cramer's V with target (train):")
for c in ["kota_asal", "kota_tujuan", "dest_region", "channel", "pickup_type", "goods_category"]:
    print(f"  {c:15s} {cv(tr[c], tr[T]):.4f}")
for c in ["prioritas_pengiriman", "jumlah_catatan", "flag_alamat_baru", "ship_month", "insurance_opt", "is_cod", "fragility_flag"]:
    print(f"  {c:15s} {cv(tr[c].cast(pl.String), tr[T]):.4f}")
# binned numeric
for c in ["skor_prioritas_kirim", "indeks_rute_sekunder", "faktor_muatan_internal", "varian_cuaca_rute", "indeks_waktu_proses", "skor_kualitas_cek", "berat_volumetrik", "order_to_ship_hours", "distance_km", "declared_value", "weight_kg"]:
    b = tr[c].qcut(20, allow_duplicates=True).cast(pl.String)
    print(f"  {c:22s} (20 bins) {cv(b, tr[T]):.4f}")

# association of kota with region-like columns, train vs test
tr2 = tr.join(hubs.select(["hub_id", pl.col("region").alias("hub_region")]), on="hub_id", how="left").join(cust.rename({"region": "cust_region"}), on="customer_id", how="left")
te2 = te.join(hubs.select(["hub_id", pl.col("region").alias("hub_region")]), on="hub_id", how="left").join(cust.rename({"region": "cust_region"}), on="customer_id", how="left")
print("\nCramer's V  kota vs region columns   train | test")
for a in ["kota_asal", "kota_tujuan"]:
    for b in ["dest_region", "hub_region", "cust_region", "kota_asal" if a == "kota_tujuan" else "kota_tujuan"]:
        print(f"  {a:12s} x {b:12s} {cv(tr2[a], tr2[b]):.4f} | {cv(te2[a], te2[b]):.4f}")
print("  kota_asal==kota_tujuan share: train %.4f test %.4f" % ((tr["kota_asal"] == tr["kota_tujuan"]).mean(), (te["kota_asal"] == te["kota_tujuan"]).mean()))

# per-city frequency train vs test, plus per-city label skew in train
fa = tr["kota_asal"].value_counts(normalize=True).join(te["kota_asal"].value_counts(normalize=True), on="kota_asal", suffix="_te").with_columns(((pl.col("proportion_te") / pl.col("proportion"))).alias("ratio")).sort("ratio")
with pl.Config(tbl_rows=50): print(fa)
classes = ["normal","konfirmasi_alamat","tertunda_operasional","gagal_antar_awal","retur_pengirim","rusak_perjalanan","klaim_hilang"]
city = tr.group_by("kota_asal").agg([pl.len().alias("n")] + [(pl.col(T) == k).mean().round(3).alias(k[:8]) for k in classes]).sort("normal")
with pl.Config(tbl_rows=50, tbl_cols=12): print(city)
