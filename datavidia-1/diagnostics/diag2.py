import numpy as np, polars as pl, json
from sklearn.metrics import precision_recall_fscore_support, f1_score, confusion_matrix
meta = json.load(open("models/meta.json")); C = meta["classes"]; K = len(C)
oof = np.load("models/oof_proba.npy"); te = np.load("models/test_proba.npy")
# y in the same order as X (sorted by shipment_id, train rows)
ids = pl.read_parquet("cache/features.parquet", columns=["shipment_id", "_split", "status_penanganan"])
tr = ids.filter(pl.col("_split") == "train")
y = tr["status_penanganan"].replace_strict({c: i for i, c in enumerate(C)}).to_numpy()
print("oof", oof.shape, "test", te.shape, "y", y.shape)
p = oof.argmax(1); w = np.array(meta["class_weights"]); pt = (oof * w).argmax(1)
print("OOF macro F1 argmax %.4f | tuned %.4f | accuracy %.4f" % (f1_score(y, p, average="macro"), f1_score(y, pt, average="macro"), (p == y).mean()))
pr = precision_recall_fscore_support(y, pt, labels=range(K), zero_division=0)
for k in range(K): print(f"  {C[k]:22s} P={pr[0][k]:.3f} R={pr[1][k]:.3f} F1={pr[2][k]:.3f} n={pr[3][k]}")
cm = confusion_matrix(y, pt, normalize="true")
print("confusion (row=true, recall-normalized):"); print("   " + " ".join(f"{c[:6]:>7s}" for c in C))
for k in range(K): print(f"{C[k][:6]:>6s} " + " ".join(f"{v:7.3f}" for v in cm[k]))

def ent(P): return -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
print("\nconfidence  OOF vs TEST")
for name, P in [("oof", oof), ("test", te)]:
    mx = P.max(1)
    print(f"  {name:5s} max-prob mean={mx.mean():.4f} q10={np.quantile(mx,.1):.3f} q50={np.quantile(mx,.5):.3f} q90={np.quantile(mx,.9):.3f} | entropy mean={ent(P).mean():.4f}")
print("mean prob per class  OOF vs TEST:")
for k in range(K): print(f"  {C[k]:22s} oof={oof[:,k].mean():.4f} test={te[:,k].mean():.4f}  | q90 oof={np.quantile(oof[:,k],.9):.3f} test={np.quantile(te[:,k],.9):.3f}")
# expected macro-F1 on test if the model is calibrated: simulate labels from test probs
rng = np.random.default_rng(0)
def sim_f1(P, pred, n=3):
    out = []
    cum = P.cumsum(1)
    for _ in range(n):
        u = rng.random(len(P))[:, None]
        ysim = (u > cum).sum(1).clip(0, K-1)
        out.append(f1_score(ysim, pred, average="macro"))
    return np.mean(out)
print("\nself-consistency: macro-F1 if labels ~ model probs  | OOF(probs)=%.4f  TEST(probs)=%.4f" % (sim_f1(oof, pt), sim_f1(te, (te*w).argmax(1))))
