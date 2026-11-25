import polars as pl, numpy as np, sys
D = "/home/hilal/.cache/kagglehub/competitions/task-1-datavidia-11-0/Task-1-Datavidia-11.0"
tr = pl.read_csv(f"{D}/train/shipments.csv", infer_schema_length=None)
te = pl.read_csv(f"{D}/test/shipments.csv", infer_schema_length=None)
ss = pl.read_csv(f"{D}/sample_submission.csv")
sub = pl.read_csv("submission.csv")
print("train", tr.shape, "test", te.shape, "sample_sub", ss.shape, "submission", sub.shape)
print("sample_sub IDs == test IDs (set):", set(ss["shipment_id"]) == set(te["shipment_id"]), "| same order:", (ss["shipment_id"] == te["shipment_id"]).all())
print("submission IDs == sample_sub IDs in order:", (sub["shipment_id"] == ss["shipment_id"]).all(), "| unique:", sub["shipment_id"].n_unique())
print("submission label set:", sorted(sub["status_penanganan"].unique().to_list()))
print("shipment_id overlap train/test:", len(set(tr["shipment_id"]) & set(te["shipment_id"])))
print("dup shipment_id in train:", tr.height - tr["shipment_id"].n_unique())

# ---- ID overlap
for c in ["customer_id", "courier_id", "hub_id", "package_id", "promo_id"]:
    s_tr = set(tr[c].drop_nulls().to_list())
    in_tr = te[c].is_in(list(s_tr)).mean()
    print(f"{c:12s} n_unique tr={tr[c].n_unique():>7} te={te[c].n_unique():>7} | % test rows whose id seen in train = {100*in_tr:.1f}%")

# ---- per-month distribution
def dist(col):
    a = tr[col].value_counts(normalize=True).rename({"proportion": "train"})
    b = te[col].value_counts(normalize=True).rename({"proportion": "test"})
    return a.join(b, on=col, how="full", coalesce=True).sort(col)
with pl.Config(tbl_rows=40):
    print(dist("ship_month"))

# ---- label share per month in train
print(tr.group_by("ship_month").agg([(pl.col("status_penanganan") == k).mean().round(3).alias(k[:10]) for k in
      ["normal","konfirmasi_alamat","tertunda_operasional","gagal_antar_awal","retur_pengirim","rusak_perjalanan","klaim_hilang"]]).sort("ship_month"))

# ---- numeric drift: KS-like via quantiles and standardized mean diff
num = [c for c, t in te.schema.items() if t.is_numeric()]
rows = []
for c in num:
    a = tr[c].drop_nulls().to_numpy().astype(float); b = te[c].drop_nulls().to_numpy().astype(float)
    smd = (b.mean() - a.mean()) / (a.std() + 1e-9)
    # KS statistic on sample
    rng = np.random.default_rng(0)
    aa = np.sort(rng.choice(a, min(200000, len(a)), replace=False)); bb = np.sort(rng.choice(b, min(200000, len(b)), replace=False))
    grid = np.unique(np.concatenate([aa[::50], bb[::50]]))
    ks = np.max(np.abs(np.searchsorted(aa, grid, side="right")/len(aa) - np.searchsorted(bb, grid, side="right")/len(bb)))
    rows.append((c, round(smd, 4), round(ks, 4), tr[c].null_count()/tr.height, te[c].null_count()/te.height))
rows.sort(key=lambda r: -r[2])
print(f"{'col':28s} {'SMD':>8s} {'KS':>7s} {'null_tr':>8s} {'null_te':>8s}")
for r in rows: print(f"{r[0]:28s} {r[1]:8.4f} {r[2]:7.4f} {r[3]:8.4f} {r[4]:8.4f}")

# ---- categorical drift
cats = [c for c, t in te.schema.items() if t == pl.String and not c.endswith("_id")]
for c in cats:
    a = tr[c].value_counts(normalize=True); b = te[c].value_counts(normalize=True)
    j = a.join(b, on=c, how="full", coalesce=True, suffix="_te").fill_null(0)
    tvd = 0.5 * (j["proportion"] - j["proportion_te"]).abs().sum()
    print(f"cat {c:16s} n_tr={tr[c].n_unique():4d} n_te={te[c].n_unique():4d} TVD={tvd:.4f} unseen_in_train={(~te[c].is_in(tr[c].unique().to_list())).mean():.4f}")
