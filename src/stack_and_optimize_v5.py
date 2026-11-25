"""Stage 4 / V5 (audit-fixed): Pure Clean V5 Stack (NO sub_02 anchor).

Models: lgbm_v5 + lgbm_v5_div (ExtraTrees) + xgb_v5. All trained on the same 466 clean features.
Pipeline: nested per-model temperature -> nested simplex logit blend -> nested log-multiplier tuning.

Reporting (side-by-side): LogLoss, Raw F1, Nested Tuned F1, Test-Frequency-Weighted F1,
Q4 slice F1, LowCust F1 (count measured in training folds `folds != fold`), theta stability
(std across folds < 0.05). Compared against single V5 models and the previous sub_06 stack
(which contained the poisoned sub_02 anchor).

Artifacts written to NEW names (sub_06 artifacts are preserved):
  data/processed/oof_stack_v5_pure.npy, test_stack_v5_pure.npy, models/stack_v5_pure/config.json
"""

import os
import time
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedShuffleSplit

SEED = 42
ROOT = "/home/rasyaarya/lomba/datavidia/Datavidia_2026"
PROCESSED_DIR = f"{ROOT}/data/processed"
OUT_DIR = f"{ROOT}/models/stack_v5_pure"
TRAIN_PARQUET = f"{PROCESSED_DIR}/train_features_v5.parquet"
TEST_PARQUET = f"{PROCESSED_DIR}/test_features_v5.parquet"
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = ['gagal_antar_awal', 'klaim_hilang', 'konfirmasi_alamat', 'normal',
           'retur_pengirim', 'rusak_perjalanan', 'tertunda_operasional']
K = 7
THETA_STD_LIMIT = 0.05
# Test-frequency profile of n_cust (given by user): 1, 2, 3, 4, 5+
TEST_NCUST_FREQ = np.array([0.5330, 0.3348, 0.1059, 0.0223, 0.0040])
TEST_NCUST_FREQ = TEST_NCUST_FREQ / TEST_NCUST_FREQ.sum()

MODEL_CANDIDATES = [
    ("lgbm_v5", "oof_lgbm_v5.npy", "test_lgbm_v5.npy"),
    ("lgbm_v5_div", "oof_lgbm_v5_div.npy", "test_lgbm_v5_div.npy"),
    ("xgb_v5", "oof_xgb_v5.npy", "test_xgb_v5.npy"),
]


def log(msg):
    print(msg, flush=True)


def macro_f1(y, pred, w=None):
    cm = np.bincount(y * K + pred, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)))


def temperature_scale(p, t):
    return softmax(np.log(np.clip(p, 1e-7, 1.0)) / t, axis=1)


def fit_temperature(y, p):
    res = minimize_scalar(lambda t: log_loss(y, temperature_scale(p, t), labels=range(K)),
                          bounds=(0.5, 2.0), method="bounded")
    return float(res.x)


def optimize_theta(y, p):
    """Coordinate ascent + Powell on 6 free log-multipliers (normal=index 3 anchored at 0)."""
    logp = np.log(np.clip(p, 1e-7, 1.0))
    free = [0, 1, 2, 4, 5, 6]
    theta = np.zeros(K)
    best = macro_f1(y, logp.argmax(1))
    for _ in range(3):
        for k in free:
            bw = theta[k]
            for w in np.log(np.linspace(0.4, 2.5, 43)):
                t = theta.copy(); t[k] = w
                f = macro_f1(y, (logp + t).argmax(1))
                if f > best:
                    best, bw = f, w
            theta[k] = bw

    def loss(x):
        t = np.zeros(K); t[free] = x
        return -macro_f1(y, (logp + t).argmax(1))

    res = minimize(loss, theta[free], method="Powell", options={"maxiter": 60, "ftol": 1e-5})
    out = np.zeros(K)
    out[free] = res.x if -res.fun >= best else theta[free]
    return out


def nested_theta(y, p, folds, tune_n=250_000):
    preds = np.zeros(len(y), dtype=np.int64)
    thetas = []
    for f in range(5):
        va, tu = folds == f, folds != f
        py, pp = y[tu], p[tu]
        if len(py) > tune_n:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=tune_n, random_state=SEED + f)
            idx, _ = next(sss.split(np.zeros(len(py)), py))
            py, pp = py[idx], pp[idx]
        th = optimize_theta(py, pp)
        thetas.append(th)
        preds[va] = (np.log(np.clip(p[va], 1e-7, 1.0)) + th).argmax(1)
    return preds, np.array(thetas)


def logit_blend(w, mats):
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    s = np.zeros(mats[0].shape, dtype=np.float64)
    for i, m in enumerate(mats):
        s += w[i] * np.log(np.clip(m, 1e-7, 1.0))
    return softmax(s, axis=1).astype(np.float32)


def evaluate(name, oof, y, folds, ctx):
    t0 = time.time()
    preds, thetas = nested_theta(y, oof, folds)
    raw = oof.argmax(1)
    th_std = thetas.std(axis=0)
    d = {
        "LogLoss": float(log_loss(y, oof, labels=range(K))),
        "Raw_F1": macro_f1(y, raw),
        "Nested_Tuned_F1": macro_f1(y, preds),
        "TestWeighted_Raw_F1": macro_f1(y, raw, ctx["w_test"]),
        "TestWeighted_Tuned_F1": macro_f1(y, preds, ctx["w_test"]),
        "Q4_Slice_F1": macro_f1(y[ctx["q4"]], preds[ctx["q4"]]),
        "LowCust_F1": macro_f1(y[ctx["low"]], preds[ctx["low"]]),
        "Theta_Std_Max": float(th_std.max()),
        "Theta_Std_Per_Class": [round(float(v), 4) for v in th_std],
        "Theta_Stable(<0.05)": bool(th_std.max() < THETA_STD_LIMIT),
        "mean_thetas": thetas.mean(axis=0).tolist(),
    }
    log(f"[{name}] tuned={d['Nested_Tuned_F1']:.5f} wTuned={d['TestWeighted_Tuned_F1']:.5f} "
        f"ll={d['LogLoss']:.5f} thetaStdMax={d['Theta_Std_Max']:.3f} ({time.time()-t0:.0f}s)")
    return d, preds


def main():
    t_start = time.time()
    log("=== Stage 4 / V5 Pure Clean Stack (no sub_02 anchor) ===")
    tr = pd.read_parquet(TRAIN_PARQUET, columns=["shipment_id", "target_idx", "fold", "customer_id", "ship_month"])
    te = pd.read_parquet(TEST_PARQUET, columns=["shipment_id", "customer_id"])
    assert tr["shipment_id"].is_monotonic_increasing and te["shipment_id"].is_monotonic_increasing
    y = tr["target_idx"].to_numpy().astype(np.int64)
    folds = tr["fold"].to_numpy().astype(np.int64)

    # --- LowCust mask: customer's row count within training folds (folds != fold) <= 1 ---
    low = np.zeros(len(tr), dtype=bool)
    cid = tr["customer_id"].astype(str)
    for f in range(5):
        va = folds == f
        cnt = cid[~va].value_counts()
        low[va] = cid[va].map(cnt).fillna(0).to_numpy() <= 1
    log(f"LowCust rows (count in training folds <= 1): {low.mean()*100:.2f}%")

    # --- Test-frequency weights over n_cust bins (1,2,3,4,5+), n_cust = rows of the customer in its own split ---
    def bin_ncust(series):
        n = series.map(series.value_counts()).to_numpy()
        return np.minimum(n, 5) - 1
    b_tr, b_te = bin_ncust(cid), bin_ncust(te["customer_id"].astype(str))
    tr_share = np.bincount(b_tr, minlength=5) / len(b_tr)
    te_share = np.bincount(b_te, minlength=5) / len(b_te)
    log(f"n_cust bins [1,2,3,4,5+] | train rows share: {np.round(tr_share*100,2)} | test rows share (measured): {np.round(te_share*100,2)} | target (user): {np.round(TEST_NCUST_FREQ*100,2)}")
    w_bin = TEST_NCUST_FREQ / np.maximum(tr_share, 1e-9)
    w_test = w_bin[b_tr]
    ctx = {"w_test": w_test, "q4": tr["ship_month"].to_numpy() >= 10, "low": low}

    # --- Load models, assert alignment ---
    names, oofs, tests = [], [], []
    for name, of, tf in MODEL_CANDIDATES:
        po, pt = f"{PROCESSED_DIR}/{of}", f"{PROCESSED_DIR}/{tf}"
        assert os.path.exists(po) and os.path.exists(pt), f"Missing artifact for {name}"
        o, t = np.load(po).astype(np.float32), np.load(pt).astype(np.float32)
        assert o.shape == (len(tr), K) and t.shape == (len(te), K), f"shape mismatch {name}"
        assert np.isfinite(o).all() and np.isfinite(t).all()
        assert np.allclose(o.sum(1), 1, atol=1e-3)
        names.append(name); oofs.append(o); tests.append(t)
    M = len(names)
    log(f"Models: {names}")
    agree = np.array([[np.mean(a.argmax(1) == b.argmax(1)) * 100 for b in oofs] for a in oofs])
    log("Argmax agreement (%):\n" + pd.DataFrame(agree, index=names, columns=names).round(1).to_string())

    # --- Nested temperature scaling ---
    oof_s = [np.zeros_like(o) for o in oofs]
    temps = {n: [] for n in names}
    for f in range(5):
        va, tu = folds == f, folds != f
        for i, n in enumerate(names):
            T = fit_temperature(y[tu], oofs[i][tu]); temps[n].append(T)
            oof_s[i][va] = temperature_scale(oofs[i][va], T)
    mean_T = {n: float(np.mean(temps[n])) for n in names}
    test_s = [temperature_scale(tests[i], mean_T[n]) for i, n in enumerate(names)]
    log(f"Mean temperatures: {mean_T}")

    # --- Nested simplex logit-blend weights ---
    stack_oof = np.zeros((len(y), K), dtype=np.float32)
    fw = []
    for f in range(5):
        va, tu = folds == f, folds != f
        sub = [m[tu] for m in oof_s]
        res = minimize(lambda w: log_loss(y[tu], logit_blend(w, sub), labels=range(K)),
                       np.ones(M) / M, bounds=[(0, 1)] * M,
                       constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
        w = res.x / res.x.sum(); fw.append(w)
        stack_oof[va] = logit_blend(w, [m[va] for m in oof_s])
    mean_w = np.mean(fw, axis=0); mean_w /= mean_w.sum()
    stack_test = logit_blend(mean_w, test_s)
    log(f"Blend weights: {dict(zip(names, np.round(mean_w, 4)))}")

    # --- Side-by-side evaluation ---
    results = {}
    for i, n in enumerate(names):
        results[f"single:{n}"], _ = evaluate(f"single:{n}", oofs[i], y, folds, ctx)
    results["PURE_CLEAN_V5_STACK"], stack_preds = evaluate("PURE_CLEAN_V5_STACK", stack_oof, y, folds, ctx)
    s06 = f"{PROCESSED_DIR}/oof_stack_v5.npy"
    if os.path.exists(s06):
        results["sub_06_stack(with sub_02 anchor)"], _ = evaluate("sub_06", np.load(s06).astype(np.float32), y, folds, ctx)

    table = pd.DataFrame({k: {m: v[m] for m in ["LogLoss", "Raw_F1", "Nested_Tuned_F1", "TestWeighted_Tuned_F1",
                                                "Q4_Slice_F1", "LowCust_F1", "Theta_Std_Max", "Theta_Stable(<0.05)"]}
                          for k, v in results.items()}).T
    log("\n===== SIDE-BY-SIDE =====\n" + table.to_string(float_format=lambda v: f"{v:.5f}"))

    mean_theta = np.array(results["PURE_CLEAN_V5_STACK"]["mean_thetas"])
    final = (np.log(np.clip(stack_test, 1e-7, 1.0)) + mean_theta).argmax(1)
    cand = pd.DataFrame({"shipment_id": te["shipment_id"].values, "status_penanganan": [CLASSES[i] for i in final]})
    cand.to_csv(f"{OUT_DIR}/submission_v5_pure_candidate_npy.csv", index=False)
    dist = cand["status_penanganan"].value_counts(normalize=True).to_dict()
    log("Candidate class distribution: " + ", ".join(f"{k}={v*100:.2f}%" for k, v in dist.items()))

    np.save(f"{PROCESSED_DIR}/oof_stack_v5_pure.npy", stack_oof)
    np.save(f"{PROCESSED_DIR}/test_stack_v5_pure.npy", stack_test)
    cfg = {
        "models": names,
        "weights": dict(zip(names, mean_w.tolist())),
        "temperatures": mean_T,
        "mean_thetas": mean_theta.tolist(),
        "theta_std_per_class": results["PURE_CLEAN_V5_STACK"]["Theta_Std_Per_Class"],
        "theta_stability_pass": results["PURE_CLEAN_V5_STACK"]["Theta_Stable(<0.05)"],
        "diagnostics": results["PURE_CLEAN_V5_STACK"],
        "comparison": results,
        "class_distribution": dist,
        "ncust_weights": {"test_target": TEST_NCUST_FREQ.tolist(), "train_share": tr_share.tolist(),
                          "test_share_measured": te_share.tolist()},
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(f"{OUT_DIR}/config.json", "w") as fh:
        json.dump(cfg, fh, indent=2)
    log(f"Done in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
