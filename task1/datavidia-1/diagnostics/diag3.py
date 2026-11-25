import numpy as np, polars as pl, lightgbm as lgb, json, time
from sklearn.metrics import roc_auc_score
meta = json.load(open("models/meta.json")); FEATS = meta["features"]; CATS = set(meta["categorical"])
lf = pl.scan_parquet("cache/features.parquet")
samp = lf.filter((pl.col("shipment_id").hash(7) % 100) < 30).select(["shipment_id", "_split"] + FEATS).collect()
print("sample", samp.shape, samp["_split"].value_counts())
# numeric matrix; categoricals -> physical codes (same dictionary for train/test since built jointly)
cols = []
for c in FEATS:
    s = samp[c]
    if c in CATS or s.dtype in (pl.Categorical, pl.Enum, pl.String):
        s = s.cast(pl.String).cast(pl.Categorical).to_physical().cast(pl.Float32)
    cols.append(s.cast(pl.Float32).to_numpy())
Xs = np.column_stack(cols); is_te = (samp["_split"] == "test").to_numpy().astype(int)
del cols
# balance: subsample train to the test count
rng = np.random.default_rng(0)
i_tr = np.where(is_te == 0)[0]; i_te = np.where(is_te == 1)[0]
i_tr = rng.choice(i_tr, len(i_te), replace=False)
idx = rng.permutation(np.concatenate([i_tr, i_te]))
Xa, ya = Xs[idx], is_te[idx]
half = len(idx) // 2
cat_idx = [i for i, c in enumerate(FEATS) if c in CATS]
params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=8, seed=0)
aucs, imp = [], np.zeros(len(FEATS))
for a, b in [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]:
    t0 = time.time()
    dtr = lgb.Dataset(Xa[a], ya[a], feature_name=FEATS, categorical_feature=cat_idx)
    m = lgb.train(params, dtr, num_boost_round=300)
    p = m.predict(Xa[b]); aucs.append(roc_auc_score(ya[b], p)); imp += m.feature_importance("gain")
    print(f"adv fold AUC={aucs[-1]:.4f} ({time.time()-t0:.0f}s)")
print("ADVERSARIAL AUC mean = %.4f  (0.5 = train & test tak bisa dibedakan)" % np.mean(aucs))
order = np.argsort(-imp)
print("top adversarial features:"); [print(f"  {FEATS[i]:45s} {imp[i]/imp.sum():.3f}") for i in order[:15]]

# ---- correlation-structure shift (label-free check for 'trap' features)
num_idx = [i for i, c in enumerate(FEATS) if c not in CATS]
imp_tbl = {k: v for k, v in zip(FEATS, range(len(FEATS)))}
top_num = [c for c in __import__("pandas").read_csv("models/feature_importance_gain.csv", index_col=0).index if c not in CATS][:45]
ti = [FEATS.index(c) for c in top_num]
def rank_corr(M):
    import pandas as pd
    return pd.DataFrame(M).rank().corr().values
Xtr_s = Xs[np.where(is_te == 0)[0]][:, ti]; Xte_s = Xs[np.where(is_te == 1)[0]][:, ti]
Xtr_s = Xtr_s[rng.choice(len(Xtr_s), min(len(Xtr_s), 150000), replace=False)]
Xte_s = Xte_s[rng.choice(len(Xte_s), min(len(Xte_s), 150000), replace=False)]
import pandas as pd
Ctr = pd.DataFrame(Xtr_s, columns=top_num).corr(method="spearman"); Cte = pd.DataFrame(Xte_s, columns=top_num).corr(method="spearman")
D = (Ctr - Cte)
pairs = []
for i in range(len(top_num)):
    for j in range(i + 1, len(top_num)):
        pairs.append((abs(D.iat[i, j]), top_num[i], top_num[j], Ctr.iat[i, j], Cte.iat[i, j]))
pairs.sort(reverse=True)
se = 1 / np.sqrt(150000) * np.sqrt(2)
print(f"\nlargest |spearman_train - spearman_test| among top-45 numeric features (SE of diff ~ {se:.4f}):")
for d, a, b, ct, ce in pairs[:15]: print(f"  {a:38s} x {b:38s} train={ct:+.4f} test={ce:+.4f} diff={d:.4f}")
