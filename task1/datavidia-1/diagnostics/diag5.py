import numpy as np, polars as pl, lightgbm as lgb, json, time
from sklearn.metrics import f1_score
D = "/home/hilal/.cache/kagglehub/competitions/task-1-datavidia-11-0/Task-1-Datavidia-11.0"
meta = json.load(open("models/meta.json")); FEATS = meta["features"]; CATS = set(meta["categorical"]); C = meta["classes"]; K = len(C)
cus = pl.read_csv(f"{D}/train/shipments.csv", columns=["shipment_id", "customer_id"])
cus = cus.filter((pl.col("customer_id").hash(11) % 100) < 35)          # sample by CUSTOMER (keeps repeat structure)
df = (pl.scan_parquet("cache/features.parquet").filter(pl.col("_split") == "train")
        .select(["shipment_id", "status_penanganan"] + FEATS).collect().join(cus, on="shipment_id", how="inner"))
print("sample rows", df.height, "customers", df["customer_id"].n_unique())
y = df["status_penanganan"].replace_strict({c: i for i, c in enumerate(C)}).to_numpy()
cols = []
for c in FEATS:
    s = df[c]
    if c in CATS: s = s.cast(pl.String).cast(pl.Categorical).to_physical()
    cols.append(s.cast(pl.Float32).to_numpy())
X = np.column_stack(cols); del cols
g = (df["customer_id"].hash(5) % 3).to_numpy()            # group split: 1/3 of customers held out
rng = np.random.default_rng(0); r = rng.random(len(y))     # random split: 1/3 of rows held out
cw = (np.bincount(y).max() / np.bincount(y)) ** 0.5
P = dict(objective="multiclass", num_class=K, learning_rate=0.1, num_leaves=63, min_child_samples=40, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, n_jobs=8, seed=42)
NOISE = ["kota_asal", "kota_tujuan", "skor_prioritas_kirim", "indeks_rute_sekunder", "faktor_muatan_internal",
         "varian_cuaca_rute", "indeks_waktu_proses", "skor_kualitas_cek"]
def run(name, va_mask, feats):
    t0 = time.time(); fi = [FEATS.index(f) for f in feats]; cat = [i for i, f in enumerate(feats) if f in CATS]
    tr = ~va_mask
    dtr = lgb.Dataset(X[tr][:, fi], y[tr], weight=cw[y[tr]], feature_name=feats, categorical_feature=cat, free_raw_data=True)
    dva = lgb.Dataset(X[va_mask][:, fi], y[va_mask], weight=cw[y[va_mask]], reference=dtr)
    m = lgb.train(P, dtr, 1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    p = m.predict(X[va_mask][:, fi], num_iteration=m.best_iteration)
    f = f1_score(y[va_mask], p.argmax(1), average="macro")
    imp = m.feature_importance("gain"); top = [feats[i] for i in np.argsort(-imp)[:6]]
    print(f"{name:42s} macroF1={f:.4f}  iters={m.best_iteration:4d}  ({time.time()-t0:.0f}s)  top={top}", flush=True)
    return f
run("A. random holdout, all features", r < 1/3, FEATS)
run("B. GROUP(customer) holdout, all features", g == 0, FEATS)
run("C. random holdout, minus 8 noise cols", r < 1/3, [f for f in FEATS if f not in NOISE])
run("D. GROUP(customer) holdout, minus noise", g == 0, [f for f in FEATS if f not in NOISE])
