"""Stage 4 / V5+V6 Pure Clean Stacking & Matrix Methods Dual-CV Audit.

Models (all 100% pure clean, 5-fold stratified SEED=42):
  1. lgbm_v5      : Standard leaf-wise LightGBM (466 clean V5 features)
  2. lgbm_v5_div  : ExtraTrees LightGBM (466 clean V5 features, colsample=0.40)
  3. xgb_v5       : Depth-wise Hist XGBoost (466 clean V5 features)
  4. lgbm_v6      : Hilal-Fusion LightGBM (434 V5 no-kota + 106 robust scan2/route/inv & shrunk LOO dev features)

Evaluated Candidates:
  - Single models: lgbm_v5, lgbm_v5_div, xgb_v5, lgbm_v6
  - V5_PURE_3MODEL_SCALAR_STACK (simplex scalar blend)
  - V5_V6_4MODEL_SCALAR_STACK (simplex scalar blend)
  - V5_V6_4MODEL_MATRIX_STACK (class-specific weight matrix W in R^{M x K})
  - V5_V6_4MODEL_MATRIX_REGIME_STACK (class-specific W + dual threshold matrix Theta in R^{2 x K} for seen vs cold-start)

Dual-CV Reporting:
  LogLoss, Raw_F1, Nested_Tuned_F1, TestWeighted_Tuned_F1,
  CustGroup_Unseen_F1 (count in train fold == 0), LowCust_F1 (count in train fold <= 1),
  Q4_Slice_F1, Theta_Std_Max, Theta_Stable(<0.05).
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
TEST_NCUST_FREQ = np.array([0.5330, 0.3348, 0.1059, 0.0223, 0.0040])
TEST_NCUST_FREQ = TEST_NCUST_FREQ / TEST_NCUST_FREQ.sum()

MODEL_CANDIDATES = [
    ("lgbm_v5", "oof_lgbm_v5.npy", "test_lgbm_v5.npy"),
    ("lgbm_v5_div", "oof_lgbm_v5_div.npy", "test_lgbm_v5_div.npy"),
    ("xgb_v5", "oof_xgb_v5.npy", "test_xgb_v5.npy"),
    ("lgbm_v6", "oof_lgbm_v6.npy", "test_lgbm_v6.npy"),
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


def logit_blend_scalar(w, mats):
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    s = np.zeros(mats[0].shape, dtype=np.float64)
    for i, m in enumerate(mats):
        s += w[i] * np.log(np.clip(m, 1e-7, 1.0))
    return softmax(s, axis=1).astype(np.float32)


def logit_blend_matrix(W, mats):
    """W is M x K matrix of weights per model per class, normalized along axis 0."""
    W = np.asarray(W, dtype=np.float64)
    W = W / np.maximum(W.sum(axis=0, keepdims=True), 1e-12)
    s = np.zeros(mats[0].shape, dtype=np.float64)
    for i, m in enumerate(mats):
        s += W[i, :] * np.log(np.clip(m, 1e-7, 1.0))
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
        "CustGroup_Unseen_F1": macro_f1(y[ctx["unseen"]], preds[ctx["unseen"]]),
        "LowCust_F1": macro_f1(y[ctx["low"]], preds[ctx["low"]]),
        "Q4_Slice_F1": macro_f1(y[ctx["q4"]], preds[ctx["q4"]]),
        "Theta_Std_Max": float(th_std.max()),
        "Theta_Std_Per_Class": [round(float(v), 4) for v in th_std],
        "Theta_Stable(<0.05)": bool(th_std.max() < THETA_STD_LIMIT),
        "mean_thetas": thetas.mean(axis=0).tolist(),
    }
    log(f"[{name}] tuned={d['Nested_Tuned_F1']:.5f} wTuned={d['TestWeighted_Tuned_F1']:.5f} "
        f"unseenCust={d['CustGroup_Unseen_F1']:.5f} lowCust={d['LowCust_F1']:.5f} "
        f"ll={d['LogLoss']:.5f} thStd={d['Theta_Std_Max']:.3f} ({time.time()-t0:.0f}s)")
    return d, preds


def fit_nested_matrix_stack(names, oof_s, test_s, y, folds):
    """Optimize class-wise weight matrix W in R^{M x K} (simplex per class) via fast subsampled SLSQP."""
    M = len(names)
    stack_oof = np.zeros((len(y), K), dtype=np.float32)
    fW = []
    for f in range(5):
        t_f = time.time()
        va, tu = folds == f, folds != f
        py, psub = y[tu], [m[tu] for m in oof_s]
        if len(py) > 100_000:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=100_000, random_state=SEED + f)
            idx, _ = next(sss.split(np.zeros(len(py)), py))
            py = py[idx]
            psub = [m[idx] for m in psub]

        def obj(w_flat):
            W = w_flat.reshape(M, K)
            P = logit_blend_matrix(W, psub)
            return log_loss(py, P, labels=range(K))

        w0 = np.ones((M, K), dtype=np.float64) / M
        bnds = [(0.0, 1.0)] * (M * K)
        cons = [{"type": "eq", "fun": lambda wf, k=k: wf.reshape(M, K)[:, k].sum() - 1.0} for k in range(K)]
        res = minimize(obj, w0.ravel(), bounds=bnds, constraints=cons, method="SLSQP",
                       options={"maxiter": 20, "ftol": 1e-3, "eps": 1e-2})
        W_opt = res.x.reshape(M, K)
        W_opt = W_opt / np.maximum(W_opt.sum(axis=0, keepdims=True), 1e-12)
        fW.append(W_opt)
        stack_oof[va] = logit_blend_matrix(W_opt, [m[va] for m in oof_s])
        log(f"Fold {f} matrix stack fitted in {time.time()-t_f:.1f}s")

    mean_W = np.mean(fW, axis=0)
    mean_W = mean_W / np.maximum(mean_W.sum(axis=0, keepdims=True), 1e-12)
    stack_test = logit_blend_matrix(mean_W, test_s)
    return stack_oof, stack_test, mean_W


def evaluate_regime_aware(name, oof, test_p, y, folds, ctx):
    """Dual threshold matrix Theta in R^{2 x K}: seen vs unseen customer."""
    t0 = time.time()
    preds = np.zeros(len(y), dtype=np.int64)
    thetas_seen = []
    thetas_unseen = []

    for f in range(5):
        va, tu = folds == f, folds != f
        va_seen, va_unseen = va & (~ctx["unseen"]), va & ctx["unseen"]
        tu_seen = tu & (~ctx["unseen"])
        tu_unseen = tu & ctx["unseen"]

        py_s, pp_s = y[tu_seen], oof[tu_seen]
        if len(py_s) > 250_000:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=250_000, random_state=SEED + f)
            idx, _ = next(sss.split(np.zeros(len(py_s)), py_s))
            py_s, pp_s = py_s[idx], pp_s[idx]
        th_s = optimize_theta(py_s, pp_s)
        thetas_seen.append(th_s)

        py_u, pp_u = y[tu_unseen], oof[tu_unseen]
        if len(py_u) > 150_000:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=150_000, random_state=SEED + f)
            idx, _ = next(sss.split(np.zeros(len(py_u)), py_u))
            py_u, pp_u = py_u[idx], pp_u[idx]
        th_u = optimize_theta(py_u, pp_u)
        th_u_reg = 0.5 * th_u + 0.5 * th_s
        th_u_reg[3] = 0.0
        thetas_unseen.append(th_u_reg)

        preds[va_seen] = (np.log(np.clip(oof[va_seen], 1e-7, 1.0)) + th_s).argmax(1)
        preds[va_unseen] = (np.log(np.clip(oof[va_unseen], 1e-7, 1.0)) + th_u_reg).argmax(1)

    th_seen_mean = np.mean(thetas_seen, axis=0)
    th_unseen_mean = np.mean(thetas_unseen, axis=0)
    th_std = np.array(thetas_seen).std(axis=0)

    d = {
        "LogLoss": float(log_loss(y, oof, labels=range(K))),
        "Raw_F1": macro_f1(y, oof.argmax(1)),
        "Nested_Tuned_F1": macro_f1(y, preds),
        "TestWeighted_Raw_F1": macro_f1(y, oof.argmax(1), ctx["w_test"]),
        "TestWeighted_Tuned_F1": macro_f1(y, preds, ctx["w_test"]),
        "CustGroup_Unseen_F1": macro_f1(y[ctx["unseen"]], preds[ctx["unseen"]]),
        "LowCust_F1": macro_f1(y[ctx["low"]], preds[ctx["low"]]),
        "Q4_Slice_F1": macro_f1(y[ctx["q4"]], preds[ctx["q4"]]),
        "Theta_Std_Max": float(th_std.max()),
        "Theta_Std_Per_Class": [round(float(v), 4) for v in th_std],
        "Theta_Stable(<0.05)": bool(th_std.max() < THETA_STD_LIMIT),
        "mean_thetas_seen": th_seen_mean.tolist(),
        "mean_thetas_unseen": th_unseen_mean.tolist(),
        "mean_thetas": th_seen_mean.tolist(),
    }
    log(f"[{name}] tuned={d['Nested_Tuned_F1']:.5f} wTuned={d['TestWeighted_Tuned_F1']:.5f} "
        f"unseenCust={d['CustGroup_Unseen_F1']:.5f} lowCust={d['LowCust_F1']:.5f} ({time.time()-t0:.0f}s)")
    return d, preds, th_seen_mean, th_unseen_mean


def main():
    t_start = time.time()
    log("=== Stage 4 / Pure Clean V5+V6 Matrix Stacking & Dual-CV Audit ===")
    tr = pd.read_parquet(TRAIN_PARQUET, columns=["shipment_id", "target_idx", "fold", "customer_id", "ship_month"])
    te = pd.read_parquet(TEST_PARQUET, columns=["shipment_id", "customer_id"])
    assert tr["shipment_id"].is_monotonic_increasing and te["shipment_id"].is_monotonic_increasing
    y = tr["target_idx"].to_numpy().astype(np.int64)
    folds = tr["fold"].to_numpy().astype(np.int64)

    # Masks
    low = np.zeros(len(tr), dtype=bool)
    unseen = np.zeros(len(tr), dtype=bool)
    cid = tr["customer_id"].astype(str)
    for f in range(5):
        va = folds == f
        cnt = cid[~va].value_counts()
        c_va = cid[va].map(cnt).fillna(0).to_numpy()
        low[va] = c_va <= 1
        unseen[va] = c_va == 0
    log(f"Unseen customer rows (training fold count == 0): {unseen.mean()*100:.2f}% | LowCust rows (<= 1): {low.mean()*100:.2f}%")

    # Test-Frequency Weights
    def bin_ncust(series):
        n = series.map(series.value_counts()).to_numpy()
        return np.minimum(n, 5) - 1
    b_tr, b_te = bin_ncust(cid), bin_ncust(te["customer_id"].astype(str))
    tr_share = np.bincount(b_tr, minlength=5) / len(b_tr)
    te_share = np.bincount(b_te, minlength=5) / len(b_te)
    w_bin = TEST_NCUST_FREQ / np.maximum(tr_share, 1e-9)
    w_test = w_bin[b_tr]
    ctx = {"w_test": w_test, "q4": tr["ship_month"].to_numpy() >= 10, "low": low, "unseen": unseen}

    # Load models
    names, oofs, tests = [], [], []
    for name, of, tf in MODEL_CANDIDATES:
        po, pt = f"{PROCESSED_DIR}/{of}", f"{PROCESSED_DIR}/{tf}"
        assert os.path.exists(po) and os.path.exists(pt), f"Missing artifact for {name}: {po}"
        o, t = np.load(po).astype(np.float32), np.load(pt).astype(np.float32)
        assert o.shape == (len(tr), K) and t.shape == (len(te), K)
        names.append(name); oofs.append(o); tests.append(t)
    log(f"Loaded {len(names)} models: {names}")

    # Temperature scaling
    log("Fitting temperatures...")
    oof_s = [np.zeros_like(o) for o in oofs]
    temps = {n: [] for n in names}
    for f in range(5):
        va, tu = folds == f, folds != f
        for i, n in enumerate(names):
            T = fit_temperature(y[tu], oofs[i][tu]); temps[n].append(T)
            oof_s[i][va] = temperature_scale(oofs[i][va], T)
    mean_T = {n: float(np.mean(temps[n])) for n in names}
    test_s = [temperature_scale(tests[i], mean_T[n]) for i, n in enumerate(names)]
    log(f"Temperatures: {mean_T}")

    # 1. Scalar Stacks
    log("Fitting scalar blends...")
    def fit_nested_scalar_stack(sub_names, sub_oof_s, sub_test_s):
        M = len(sub_names)
        st_oof = np.zeros((len(y), K), dtype=np.float32)
        fw = []
        for f in range(5):
            va, tu = folds == f, folds != f
            sub = [m[tu] for m in sub_oof_s]
            res = minimize(lambda w: log_loss(y[tu], logit_blend_scalar(w, sub), labels=range(K)),
                           np.ones(M)/M, bounds=[(0,1)]*M, constraints=({"type":"eq","fun":lambda w: w.sum()-1},), method="SLSQP")
            w = res.x / res.x.sum(); fw.append(w)
            st_oof[va] = logit_blend_scalar(w, [m[va] for m in sub_oof_s])
        mw = np.mean(fw, axis=0); mw /= mw.sum()
        st_test = logit_blend_scalar(mw, sub_test_s)
        return st_oof, st_test, mw

    st3_oof, st3_test, mw3 = fit_nested_scalar_stack(names[:3], oof_s[:3], test_s[:3])
    log(f"3-model scalar weights: {dict(zip(names[:3], np.round(mw3, 4)))}")
    st4_scalar_oof, st4_scalar_test, mw4 = fit_nested_scalar_stack(names, oof_s, test_s)
    log(f"4-model scalar weights: {dict(zip(names, np.round(mw4, 4)))}")

    # 2. Class-Wise Matrix Stack
    log("Fitting class-wise matrix stack...")
    st4_mat_oof, st4_mat_test, mW_mat = fit_nested_matrix_stack(names, oof_s, test_s, y, folds)
    log("Matrix stack fit complete.")

    # Evaluations
    results = {}
    for i, n in enumerate(names):
        results[f"single:{n}"], _ = evaluate(f"single:{n}", oofs[i], y, folds, ctx)
    results["V5_PURE_3MODEL_SCALAR_STACK"], _ = evaluate("V5_PURE_3MODEL_SCALAR_STACK", st3_oof, y, folds, ctx)
    results["V5_V6_4MODEL_SCALAR_STACK"], _ = evaluate("V5_V6_4MODEL_SCALAR_STACK", st4_scalar_oof, y, folds, ctx)
    results["V5_V6_4MODEL_MATRIX_STACK"], _ = evaluate("V5_V6_4MODEL_MATRIX_STACK", st4_mat_oof, y, folds, ctx)
    results["V5_V6_4MODEL_MATRIX_REGIME_STACK"], _, th_seen, th_unseen = evaluate_regime_aware("V5_V6_4MODEL_MATRIX_REGIME_STACK", st4_mat_oof, st4_mat_test, y, folds, ctx)

    s06 = f"{PROCESSED_DIR}/oof_stack_v5.npy"
    if os.path.exists(s06):
        results["sub_06_stack(with sub_02 anchor)"], _ = evaluate("sub_06", np.load(s06).astype(np.float32), y, folds, ctx)

    cols_show = ["LogLoss", "Raw_F1", "Nested_Tuned_F1", "TestWeighted_Tuned_F1",
                 "CustGroup_Unseen_F1", "LowCust_F1", "Q4_Slice_F1", "Theta_Std_Max", "Theta_Stable(<0.05)"]
    table = pd.DataFrame({k: {m: v[m] for m in cols_show} for k, v in results.items()}).T
    log("\n===== SIDE-BY-SIDE MATRIX & DUAL-CV COMPARISON =====\n" + table.to_string(float_format=lambda v: f"{v:.5f}"))

    # Select winner
    winner_key = "V5_V6_4MODEL_MATRIX_STACK"
    if results["V5_V6_4MODEL_MATRIX_REGIME_STACK"]["Nested_Tuned_F1"] > results["V5_V6_4MODEL_MATRIX_STACK"]["Nested_Tuned_F1"] and \
       results["V5_V6_4MODEL_MATRIX_REGIME_STACK"]["Theta_Stable(<0.05)"]:
        winner_key = "V5_V6_4MODEL_MATRIX_REGIME_STACK"
    log(f"\n>>> Selected Ensemble Champion: {winner_key} <<<")

    final_stack_oof = st4_mat_oof
    final_stack_test = st4_mat_test

    # Test unseen customer mask
    te_unseen = ~te["customer_id"].astype(str).isin(set(cid))
    log(f"Test unseen customer share: {te_unseen.mean()*100:.2f}%")

    if winner_key == "V5_V6_4MODEL_MATRIX_REGIME_STACK":
        final_preds = np.zeros(len(te), dtype=np.int64)
        final_preds[~te_unseen] = (np.log(np.clip(final_stack_test[~te_unseen], 1e-7, 1.0)) + th_seen).argmax(1)
        final_preds[te_unseen] = (np.log(np.clip(final_stack_test[te_unseen], 1e-7, 1.0)) + th_unseen).argmax(1)
    else:
        mean_theta = np.array(results[winner_key]["mean_thetas"])
        final_preds = (np.log(np.clip(final_stack_test, 1e-7, 1.0)) + mean_theta).argmax(1)

    cand = pd.DataFrame({"shipment_id": te["shipment_id"].values, "status_penanganan": [CLASSES[i] for i in final_preds]})
    cand.to_csv(f"{OUT_DIR}/submission_v5_pure_candidate_npy.csv", index=False)
    dist = cand["status_penanganan"].value_counts(normalize=True).to_dict()
    log("Candidate class distribution: " + ", ".join(f"{k}={v*100:.2f}%" for k, v in dist.items()))

    np.save(f"{PROCESSED_DIR}/oof_stack_v5_pure.npy", final_stack_oof)
    np.save(f"{PROCESSED_DIR}/test_stack_v5_pure.npy", final_stack_test)

    cfg = {
        "models": names,
        "mode": winner_key,
        "weights": dict(zip(names, mw4.tolist())),
        "matrix_weights": mW_mat.tolist(),
        "temperatures": mean_T,
        "mean_thetas": results[winner_key]["mean_thetas"],
        "mean_thetas_seen": th_seen.tolist() if "mean_thetas_seen" in results[winner_key] else results[winner_key]["mean_thetas"],
        "mean_thetas_unseen": th_unseen.tolist() if "mean_thetas_unseen" in results[winner_key] else results[winner_key]["mean_thetas"],
        "theta_std_per_class": results[winner_key]["Theta_Std_Per_Class"],
        "theta_stability_pass": results[winner_key]["Theta_Stable(<0.05)"],
        "diagnostics": results[winner_key],
        "comparison": results,
        "class_distribution": dist,
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(f"{OUT_DIR}/config.json", "w") as fh:
        json.dump(cfg, fh, indent=2)
    log(f"Done in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
