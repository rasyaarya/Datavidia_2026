"""E1.1: fold tetap. fold_random = StratifiedKFold(5); fold_group = 5 kelompok customer (hash) — tiap customer di satu fold."""
import numpy as np, polars as pl
from sklearn.model_selection import StratifiedKFold
from common import D, encode_y
sh = pl.read_csv(f"{D}/train/shipments.csv", columns=["shipment_id", "customer_id", "status_penanganan"])
y = encode_y(sh["status_penanganan"])
fr = np.zeros(len(y), np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)): fr[va] = k
out = sh.select("shipment_id", "customer_id").with_columns(
    pl.Series("fold_random", fr), (pl.col("customer_id").hash(2026) % 5).cast(pl.Int8).alias("fold_group"),
    ((pl.col("customer_id").hash(11) % 100) < 35).alias("in_sample"))
out.write_parquet("folds.parquet")
print(out.group_by("fold_group").agg(pl.len()).sort("fold_group"))
print("sample rows", out["in_sample"].sum())
