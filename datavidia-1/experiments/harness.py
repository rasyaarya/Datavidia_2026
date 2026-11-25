"""Harness cepat: sampel 35% customer, holdout fold 0 (random & group), LightGBM lr=0.1.
Pakai: python experiments/harness.py E2.1 E3.3 ...   (definisi di EXPS)"""
import sys, time, gc
import numpy as np, polars as pl, lightgbm as lgb
from common import *

ID_COLS = {"hub_id": "hub_id", "courier_id": "courier_id", "customer_id": "customer_id"}
PEAK = [3, 10, 11, 12]

def interactions(df):
    c = pl.col
    return df.with_columns(
        c("ship_month").is_in(PEAK).cast(pl.Float32).alias("ix_is_peak"),
        (c("ship_month").is_in(PEAK).cast(pl.Float32) * c("hub__capacity_index")).alias("ix_peak_x_cap"),
        (c("ship_month").is_in(PEAK).cast(pl.Float32) * c("hub__density_index")).alias("ix_peak_x_dens"),
        (c("ship_month").is_in(PEAK).cast(pl.Float32) * c("courier__experience_years")).alias("ix_peak_x_exp"),
        (c("customer__address_quality") * c("flag_alamat_baru")).alias("ix_aq_x_baru"),
        (c("customer__address_quality") * c("jumlah_catatan")).alias("ix_aq_x_catatan"),
        (c("customer__complaint_index") * c("jumlah_catatan")).alias("ix_ci_x_catatan"),
        (c("sc_n_upaya") * c("customer__address_quality")).alias("ix_upaya_x_aq"),
    )
IX = ["ix_is_peak", "ix_peak_x_cap", "ix_peak_x_dens", "ix_peak_x_exp", "ix_aq_x_baru", "ix_aq_x_catatan", "ix_ci_x_catatan", "ix_upaya_x_aq"]

def load(groups):
    fo = pl.read_parquet("folds.parquet").filter("in_sample")
    df = (pl.scan_parquet(FEAT_CACHE).filter(pl.col("_split") == "train")
          .select(["shipment_id", "status_penanganan"] + BASE_FEATS).collect().join(fo, on="shipment_id", how="inner"))
    ids = pl.read_csv(f"{D}/train/shipments.csv", columns=["shipment_id", "hub_id", "courier_id"])
    df = df.join(ids, on="shipment_id", how="left")
    for g in groups:
        df = df.join(pl.read_parquet(f"{GROUP_DIR}/{g}.parquet"), on="shipment_id", how="left")
    return df

def target_encode(ids_tr, y_tr, ids_va, alpha=20, inner=5, seed=0):
    """TE per kelas: OOF di train (inner fold), full-train untuk valid. Smoothing ke prior."""
    prior = np.bincount(y_tr, minlength=K) / len(y_tr)
    def enc(fit_ids, fit_y, app_ids):
        u, inv = np.unique(fit_ids, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(u)).astype(np.float64)
        out = np.zeros((len(app_ids), K), np.float32)
        pos = np.searchsorted(u, app_ids); pos = np.clip(pos, 0, len(u) - 1); hit = u[pos] == app_ids
        for k in range(K):
            s = np.bincount(inv, weights=(fit_y == k).astype(float), minlength=len(u))
            m = (s + alpha * prior[k]) / (cnt + alpha)
            out[:, k] = np.where(hit, m[pos], prior[k])
        return out
    rng = np.random.default_rng(seed); f = rng.integers(0, inner, len(y_tr))
    tr = np.zeros((len(y_tr), K), np.float32)
    for i in range(inner):
        tr[f == i] = enc(ids_tr[f != i], y_tr[f != i], ids_tr[f == i])
    return tr, enc(ids_tr, y_tr, ids_va)

BASE_P = dict(objective="multiclass", num_class=K, learning_rate=0.1, num_leaves=63, min_child_samples=40, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, n_jobs=8, seed=42)

_FULL = None
def full_train_ids():
    global _FULL
    if _FULL is None:
        fo = pl.read_parquet("folds.parquet")
        sh = pl.read_csv(f"{D}/train/shipments.csv", columns=["shipment_id", "hub_id", "courier_id", "status_penanganan"])
        _FULL = sh.join(fo, on="shipment_id")
    return _FULL

def run_scheme(df, y, va, feats, cats, te, params, cw_pow, te_full=False, te_alpha=20, sch="random"):
    X = to_matrix(df, feats, cats)
    names = list(feats)
    tr = ~va
    Xtr, Xva = X[tr], X[va]
    for ent in te:
        ids = df[ent].to_numpy().astype(str)
        if te_full:   # statistik TE dari SELURUH train kecuali fold holdout (meniru kepadatan full data)
            F = full_train_ids(); keep = (F[f"fold_{sch}"] != 0).to_numpy()
            fid = F[ent].to_numpy().astype(str)[keep]; fy = encode_y(F["status_penanganan"])[keep]
            fsid = F["shipment_id"].to_numpy()[keep]
            a_all, b = target_encode(fid, fy, ids[va], alpha=te_alpha)
            pos = {s: i for i, s in enumerate(fsid)}
            a = a_all[[pos[s] for s in df["shipment_id"].to_numpy()[tr]]]
        else:
            a, b = target_encode(ids[tr], y[tr], ids[va], alpha=te_alpha)
        Xtr = np.hstack([Xtr, a]); Xva = np.hstack([Xva, b]); names += [f"te_{ent}_{k}" for k in range(K)]
    cw = (np.bincount(y).max() / np.bincount(y)) ** cw_pow
    cat_idx = [i for i, f in enumerate(feats) if f in cats]
    dtr = lgb.Dataset(Xtr, y[tr], weight=cw[y[tr]], feature_name=names, categorical_feature=cat_idx, free_raw_data=True)
    dva = lgb.Dataset(Xva, y[va], weight=cw[y[va]], reference=dtr)
    m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    p = m.predict(Xva, num_iteration=m.best_iteration)
    imp = m.feature_importance("gain"); top = [names[i] for i in np.argsort(-imp)[:8]]
    return macro_f1(y[va], p.argmax(1)), m.best_iteration, top, p, dict(zip(names, imp))

def experiment(eid, desc, groups=(), drop=(), add=(), te=(), params=None, cw_pow=0.5, cats_numeric=False, keep_only=None, log=True, te_full=False, te_alpha=20):
    t0 = time.time()
    df = load(groups)
    if any(c.startswith("ix_") for c in add) or "IX" in add:
        df = interactions(df); add = [a for a in add if a != "IX"] + (IX if "IX" in add else [])
    feats = [f for f in BASE_FEATS if f not in set(drop)]
    for g in groups:
        feats += [c for c in pl.read_parquet_schema(f"{GROUP_DIR}/{g}.parquet") if c != "shipment_id"]
    feats += [a for a in add if a not in feats]
    if keep_only is not None: feats = [f for f in feats if f in keep_only]
    cats = set() if cats_numeric else (BASE_CATS & set(feats))
    p = {**BASE_P, **(params or {})}
    y = encode_y(df["status_penanganan"])
    res = {}
    for sch in ["random", "group"]:
        va = (df[f"fold_{sch}"] == 0).to_numpy()
        f, it, top, _, _ = run_scheme(df, y, va, feats, cats, te, p, cw_pow, te_full, te_alpha, sch)
        res[sch] = f
        print(f"{eid:8s} {sch:6s} F1={f:.4f} it={it:4d} nfeat={len(feats)+K*len(te)} top={top[:6]}", flush=True)
        gc.collect()
    print(f"{eid:8s} {desc} | random {res['random']:.4f} group {res['group']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if log: log_exp(dict(id=eid, deskripsi=desc, cv_random=round(res["random"], 4), cv_group=round(res["group"], 4), catatan="harness 35% cust, holdout fold0"))
    return res

N8 = NOISE8
ALLG = ["scan2", "route2", "inv2"]
EXPS = {
    "H0":    dict(desc="baseline harness (189 fitur)"),
    "E2.1":  dict(desc="buang 8 noise", drop=N8),
    "E2.3a": dict(desc="E2.1 + kategori jadi kode numerik", drop=N8, cats_numeric=True),
    "E2.3b": dict(desc="E2.1 + regularisasi kategori", drop=N8, params=dict(min_data_per_group=500, cat_l2=50, cat_smooth=50, max_cat_threshold=16)),
    "E3.1":  dict(desc="E2.1 + TE hub & courier", drop=N8, te=["hub_id", "courier_id"]),
    "E3.1c": dict(desc="E2.1 + TE hub, courier, customer", drop=N8, te=["hub_id", "courier_id", "customer_id"]),
    "E3.1f": dict(desc="E2.1 + TE hub & courier (stat dari full train)", drop=N8, te=["hub_id", "courier_id"], te_full=True),
    "E3.1fa5": dict(desc="E3.1f alpha=5", drop=N8, te=["hub_id", "courier_id"], te_full=True, te_alpha=5),
    "E3.1fa50": dict(desc="E3.1f alpha=50", drop=N8, te=["hub_id", "courier_id"], te_full=True, te_alpha=50),
    "E3.1fk": dict(desc="E3.1f courier saja", drop=N8, te=["courier_id"], te_full=True),
    "E3.8":  dict(desc="E3.7 + TE hub & courier (full train)", drop=N8, groups=["entity"], te=["hub_id", "courier_id"], te_full=True),
    "E3.9":  dict(desc="E3.7 + scan2+route2+inv2", drop=N8, groups=["scan2", "route2", "inv2", "entity"]),
    "E3.2":  dict(desc="E2.1 + is_peak & interaksi", drop=N8, groups=["scan2"], add=["IX"], keep_only=None),
    "E3.3":  dict(desc="E2.1 + scan2 (laten robust)", drop=N8, groups=["scan2"]),
    "E3.4":  dict(desc="E2.1 + route2", drop=N8, groups=["route2"]),
    "E3.5":  dict(desc="E2.1 + inv2", drop=N8, groups=["inv2"]),
    "E3.7":  dict(desc="E2.1 + agregat LOO customer/kurir/hub (tanpa label)", drop=N8, groups=["entity"]),
    "E3.all":dict(desc="E2.1 + scan2+route2+inv2+entity+IX", drop=N8, groups=ALLG + ["entity"], add=["IX"]),
}
if __name__ == "__main__":
    for eid in sys.argv[1:]:
        experiment(eid, **EXPS[eid])
