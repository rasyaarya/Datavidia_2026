"""Full data 5-fold untuk kandidat (E1.2 / konfirmasi). Simpan OOF, proba test, dan submission kandidat.
Pakai: python experiments/full_run.py <EXP_ID> [random|group] [--lr 0.05] [--seeds 1]"""
import sys, time, gc, json, argparse, os
import numpy as np, polars as pl, lightgbm as lgb
from common import *
from harness import EXPS, BASE_P, IX, interactions, target_encode

ap = argparse.ArgumentParser(); ap.add_argument("eid"); ap.add_argument("scheme", nargs="?", default="random")
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--tag", default="")
a = ap.parse_args(); cfg = EXPS[a.eid]; t0 = time.time()
groups = cfg.get("groups", ()); drop = set(cfg.get("drop", ())); add = list(cfg.get("add", ())); te = cfg.get("te", ())
fo = pl.read_parquet("folds.parquet").select("shipment_id", "fold_random", "fold_group")
df = pl.scan_parquet(FEAT_CACHE).select(["shipment_id", "_split", "status_penanganan"] + [f for f in BASE_FEATS if f not in drop]).collect()
ids = pl.concat([pl.read_csv(f"{D}/{s}/shipments.csv", columns=["shipment_id", "hub_id", "courier_id", "customer_id"]) for s in ["train", "test"]])
df = df.join(ids, on="shipment_id", how="left")
for g in groups: df = df.join(pl.read_parquet(f"{GROUP_DIR}/{g}.parquet"), on="shipment_id", how="left")
if "IX" in add: df = interactions(df); add = [x for x in add if x != "IX"] + IX
feats = [f for f in BASE_FEATS if f not in drop]
for g in groups: feats += [c for c in pl.read_parquet_schema(f"{GROUP_DIR}/{g}.parquet") if c != "shipment_id"]
feats += [x for x in add if x not in feats]
cats = set() if cfg.get("cats_numeric") else (BASE_CATS & set(feats))
tr_df = df.filter(pl.col("_split") == "train").join(fo, on="shipment_id", how="left")
te_df = df.filter(pl.col("_split") == "test").sort("shipment_id"); del df; gc.collect()
y = encode_y(tr_df["status_penanganan"]); fold = tr_df[f"fold_{a.scheme}"].to_numpy()
Xtr = to_matrix(tr_df, feats, cats); Xte = to_matrix(te_df, feats, cats)
id_tr = {e: tr_df[e].to_numpy().astype(str) for e in te}; id_te = {e: te_df[e].to_numpy().astype(str) for e in te}
test_ids = te_df["shipment_id"].to_list(); tr_ids = tr_df["shipment_id"].to_list(); del tr_df, te_df; gc.collect()
print(f"load {time.time()-t0:.0f}s  Xtr {Xtr.shape} Xte {Xte.shape}", flush=True)
cw = (np.bincount(y).max() / np.bincount(y)) ** cfg.get("cw_pow", 0.5)
P = {**BASE_P, **cfg.get("params", {}), "learning_rate": a.lr}
cat_idx = [i for i, f in enumerate(feats) if f in cats]
names = feats + [f"te_{e}_{k}" for e in te for k in range(K)]
oof = np.zeros((len(y), K), np.float32); ptest = np.zeros((len(test_ids), K), np.float64); iters = []
for k in range(5):
    t1 = time.time(); va = fold == k; tr = ~va
    A, B, Ct = Xtr[tr], Xtr[va], Xte
    for e in te:
        a1, b1 = target_encode(id_tr[e][tr], y[tr], np.concatenate([id_tr[e][va], id_te[e]]))
        A = np.hstack([A, a1]); B = np.hstack([B, b1[:va.sum()]]); Ct = np.hstack([Ct, b1[va.sum():]])
    for s in range(a.seeds):
        dtr = lgb.Dataset(A, y[tr], weight=cw[y[tr]], feature_name=names, categorical_feature=cat_idx, free_raw_data=True)
        dva = lgb.Dataset(B, y[va], weight=cw[y[va]], reference=dtr)
        m = lgb.train({**P, "seed": 42 + s}, dtr, 10000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] += m.predict(B, num_iteration=m.best_iteration) / a.seeds
        ptest += m.predict(Ct, num_iteration=m.best_iteration) / (5 * a.seeds); iters.append(m.best_iteration)
        del dtr, dva, m; gc.collect()
    print(f"fold {k}: F1 {macro_f1(y[va], oof[va].argmax(1)):.4f} iters {iters[-1]} ({time.time()-t1:.0f}s)", flush=True)
    del A, B, Ct; gc.collect()
f_raw = macro_f1(y, oof.argmax(1))
# E1.3 nested: pengali di-fit di 4 fold, dievaluasi di fold ke-5
nest = np.zeros(len(y), int)
for k in range(5):
    w, _ = fit_class_mult(oof[fold != k], y[fold != k], iters=2); nest[fold == k] = (oof[fold == k] * w).argmax(1)
f_nest = macro_f1(y, nest); w_all, f_tuned = fit_class_mult(oof, y, iters=2)
print(f"OOF macro-F1 raw {f_raw:.4f} | nested mult {f_nest:.4f} | in-sample mult {f_tuned:.4f} | w {np.round(w_all,3)}", flush=True)
tag = f"{a.eid}_{a.scheme}{a.tag}"; os.makedirs("runs", exist_ok=True)
np.save(f"runs/{tag}_oof.npy", oof); np.save(f"runs/{tag}_test.npy", ptest)
use_w = w_all if f_nest > f_raw else np.ones(K)
pred = np.array(CLASSES)[(ptest * use_w).argmax(1)]
sub = pl.read_csv(f"{D}/sample_submission.csv").select("shipment_id").join(pl.DataFrame({"shipment_id": test_ids, "status_penanganan": pred}), on="shipment_id", how="left")
assert sub["status_penanganan"].null_count() == 0
sub.write_csv(f"runs/submission_{tag}.csv")
json.dump(dict(eid=a.eid, scheme=a.scheme, lr=a.lr, seeds=a.seeds, feats=names, iters=iters, f_raw=f_raw, f_nested=f_nest, f_tuned=f_tuned,
               mult=w_all.tolist(), used_mult=bool(f_nest > f_raw)), open(f"runs/{tag}_meta.json", "w"), indent=1)
log_exp(dict(id=f"FULL-{tag}", deskripsi=f"full 5-fold {cfg['desc']} lr={a.lr} seeds={a.seeds}",
             **{f"cv_{a.scheme}": round(f_raw, 4)}, catatan=f"nested mult {f_nest:.4f}; {time.time()-t0:.0f}s"))
print(f"done {time.time()-t0:.0f}s -> runs/submission_{tag}.csv", flush=True)
