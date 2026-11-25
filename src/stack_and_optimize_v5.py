"""Stage 4 / V5: Calibration -> Level-2 Stacking -> Exact Nested Macro-F1 Post-Processing
Authors: Team 'ETS rata kiri, lomba rata kanan'

Combines:
1. LightGBM V5 Standard (466 features)
2. LightGBM V5 ExtraTrees (if available)
3. XGBoost V5 Hist (if available)
4. Verified sub_02 anchor (reconciled by shipment_id)
With:
- Per-model temperature scaling
- Multi-model logit ensembling
- Exact 5-fold nested Macro-F1 threshold multiplier optimization
"""

import os
import sys
import time
import json
import gc
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss, classification_report
from sklearn.model_selection import StratifiedShuffleSplit

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/stack_v5"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v5.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v5.parquet")

os.makedirs(MODELS_DIR, exist_ok=True)

CLASSES = [
    'gagal_antar_awal',      # 0
    'klaim_hilang',          # 1
    'konfirmasi_alamat',     # 2
    'normal',                # 3
    'retur_pengirim',        # 4
    'rusak_perjalanan',      # 5
    'tertunda_operasional'   # 6
]

def temperature_scale(probs, temp):
    """Apply scalar temperature to probability matrix."""
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    return softmax(log_p / temp, axis=1)

def fit_temperature(y_true, probs):
    """Find scalar temperature T in [0.5, 2.0] minimizing multiclass log_loss."""
    def obj(t):
        p_scaled = temperature_scale(probs, t)
        return log_loss(y_true, p_scaled)
    res = minimize_scalar(obj, bounds=(0.5, 2.0), method='bounded')
    return float(res.x)

def optimize_log_multipliers(y_true, probs):
    """Powell-polished coordinate ascent on 6 free multipliers (normal anchored at index 3)."""
    mult = np.ones(7, dtype=np.float64)
    best_f1 = f1_score(y_true, probs.argmax(axis=1), average="macro")
    
    for _ in range(3):
        for k in [0, 1, 2, 4, 5, 6]:
            best_w = mult[k]
            for w in np.linspace(0.4, 2.5, 43):
                m_try = mult.copy()
                m_try[k] = w
                preds = (probs * m_try).argmax(axis=1)
                f1 = f1_score(y_true, preds, average="macro")
                if f1 > best_f1:
                    best_f1 = f1
                    best_w = w
            mult[k] = best_w

    theta_init = np.log(np.clip(mult, 1e-4, 5.0))
    free_init = np.array([theta_init[0], theta_init[1], theta_init[2],
                          theta_init[4], theta_init[5], theta_init[6]], dtype=np.float64)
    
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    
    def loss_fn(free_theta):
        full_theta = np.zeros(7, dtype=np.float64)
        full_theta[0] = free_theta[0]
        full_theta[1] = free_theta[1]
        full_theta[2] = free_theta[2]
        full_theta[3] = 0.0
        full_theta[4] = free_theta[3]
        full_theta[5] = free_theta[4]
        full_theta[6] = free_theta[5]
        preds = (log_p + full_theta).argmax(axis=1)
        return -f1_score(y_true, preds, average="macro")

    res = minimize(loss_fn, free_init, method="Powell", options={"maxiter": 60, "ftol": 1e-5})
    best_free = res.x
    
    final_theta = np.zeros(7, dtype=np.float64)
    final_theta[0] = best_free[0]
    final_theta[1] = best_free[1]
    final_theta[2] = best_free[2]
    final_theta[3] = 0.0
    final_theta[4] = best_free[3]
    final_theta[5] = best_free[4]
    final_theta[6] = best_free[5]
    return final_theta

def main():
    start_time = time.time()
    print("=== Stage 4 / V5: Calibration -> Stacking -> Exact Nested Post-Processing ===", flush=True)
    
    # 1. Load Alignment & Metadata
    print("Loading train & test metadata for alignment...", flush=True)
    t0 = time.time()
    df_train_meta = pd.read_parquet(TRAIN_PARQUET, columns=["shipment_id", "target_idx", "fold", "customer_id", "ship_month"])
    df_test_meta = pd.read_parquet(TEST_PARQUET, columns=["shipment_id"])
    print(f"Loaded metadata in {time.time()-t0:.2f}s", flush=True)
    
    assert df_train_meta["shipment_id"].is_monotonic_increasing, "Train shipment_id not sorted!"
    assert df_test_meta["shipment_id"].is_monotonic_increasing, "Test shipment_id not sorted!"
    
    y_train = df_train_meta["target_idx"].values
    folds = df_train_meta["fold"].values
    ship_months = df_train_meta["ship_month"].values if "ship_month" in df_train_meta.columns else np.zeros(len(df_train_meta))
    cust_train_counts = df_train_meta["customer_id"].value_counts().to_dict()
    low_cust_mask = df_train_meta["customer_id"].map(cust_train_counts).values <= 1
    q4_mask = (ship_months >= 10)

    # 2. Collect Available V5 Models
    model_candidates = [
        ("lgbm_v5", "oof_lgbm_v5.npy", "test_lgbm_v5.npy"),
        ("lgbm_v5_div", "oof_lgbm_v5_div.npy", "test_lgbm_v5_div.npy"),
        ("xgb_v5", "oof_xgb_v5.npy", "test_xgb_v5.npy")
    ]
    
    loaded_models = []
    oof_mats = []
    test_mats = []
    
    for name, oof_file, test_file in model_candidates:
        oof_path = os.path.join(PROCESSED_DIR, oof_file)
        test_path = os.path.join(PROCESSED_DIR, test_file)
        if os.path.exists(oof_path) and os.path.exists(test_path):
            oof_m = np.load(oof_path).astype(np.float32)
            test_m = np.load(test_path).astype(np.float32)
            assert oof_m.shape == (len(df_train_meta), 7), f"Shape mismatch in {oof_file}: {oof_m.shape}"
            assert test_m.shape == (len(df_test_meta), 7), f"Shape mismatch in {test_file}: {test_m.shape}"
            loaded_models.append(name)
            oof_mats.append(oof_m)
            test_mats.append(test_m)
            raw_f1 = f1_score(y_train, oof_m.argmax(axis=1), average="macro")
            ll = log_loss(y_train, oof_m)
            print(f"Loaded {name:15s} | Raw Macro F1: {raw_f1:.5f} | LogLoss: {ll:.5f}", flush=True)

    # Also load and reconcile sub_02 anchor via shipment_id merge
    anchor_oof_path = os.path.join(PROCESSED_DIR, "oof_xgb.npy")
    anchor_test_path = os.path.join(PROCESSED_DIR, "test_xgb.npy")
    anchor_tr_meta = os.path.join(PROCESSED_DIR, "train_features.parquet")
    anchor_te_meta = os.path.join(PROCESSED_DIR, "test_features.parquet")
    
    if os.path.exists(anchor_oof_path) and os.path.exists(anchor_tr_meta):
        print("\nLoading and reconciling verified sub_02 anchor via shipment_id merge...", flush=True)
        df_tr_v2 = pd.read_parquet(anchor_tr_meta, columns=["shipment_id"])
        oof_s2_raw = 0.4 * np.load(os.path.join(PROCESSED_DIR, "oof_lgbm.npy")) + 0.6 * np.load(anchor_oof_path)
        
        df_p_v2 = pd.DataFrame(oof_s2_raw, columns=[f"p_{i}" for i in range(7)])
        df_p_v2["shipment_id"] = df_tr_v2["shipment_id"].values
        df_p_v2_aligned = df_train_meta[["shipment_id"]].merge(df_p_v2, on="shipment_id", how="left")
        oof_anchor = df_p_v2_aligned[[f"p_{i}" for i in range(7)]].values.astype(np.float32)
        
        df_te_v2 = pd.read_parquet(anchor_te_meta, columns=["shipment_id"])
        test_s2_raw = 0.4 * np.load(os.path.join(PROCESSED_DIR, "test_lgbm.npy")) + 0.6 * np.load(anchor_test_path)
        df_pt_v2 = pd.DataFrame(test_s2_raw, columns=[f"p_{i}" for i in range(7)])
        df_pt_v2["shipment_id"] = df_te_v2["shipment_id"].values
        df_pt_v2_aligned = df_test_meta[["shipment_id"]].merge(df_pt_v2, on="shipment_id", how="left")
        test_anchor = df_pt_v2_aligned[[f"p_{i}" for i in range(7)]].values.astype(np.float32)
        
        raw_f1_anc = f1_score(y_train, oof_anchor.argmax(axis=1), average="macro")
        ll_anc = log_loss(y_train, oof_anchor)
        print(f"Loaded sub_02_anchor  | Raw Macro F1: {raw_f1_anc:.5f} | LogLoss: {ll_anc:.5f}", flush=True)
        loaded_models.append("sub_02_anchor")
        oof_mats.append(oof_anchor)
        test_mats.append(test_anchor)

    assert len(loaded_models) >= 2, f"Need at least 2 models for stacking, found {len(loaded_models)}"
    print(f"\nTotal models assembled for stacking: {len(loaded_models)} -> {loaded_models}", flush=True)

    # Pairwise agreement
    print("\nPairwise Prediction Agreement Matrix (Argmax match %):", flush=True)
    for i, m1 in enumerate(loaded_models):
        row = []
        for j, m2 in enumerate(loaded_models):
            agree = np.mean(oof_mats[i].argmax(axis=1) == oof_mats[j].argmax(axis=1)) * 100.0
            row.append(f"{agree:5.1f}%")
        print(f"{m1:15s}: {' '.join(row)}", flush=True)

    # 3. Multi-Model Temperature Scaling
    print("\n--- Fitting 5-Fold Nested Temperature Scaling ---", flush=True)
    M = len(loaded_models)
    oof_scaled = [np.zeros_like(m) for m in oof_mats]
    test_scaled = [np.zeros_like(m) for m in test_mats]
    model_temperatures = {m: [] for m in loaded_models}

    for fold in range(5):
        val_mask = (folds == fold)
        tr_mask = (folds != fold)
        for i, m_name in enumerate(loaded_models):
            T = fit_temperature(y_train[tr_mask], oof_mats[i][tr_mask])
            model_temperatures[m_name].append(T)
            oof_scaled[i][val_mask] = temperature_scale(oof_mats[i][val_mask], T)

    for i, m_name in enumerate(loaded_models):
        mean_T = float(np.mean(model_temperatures[m_name]))
        test_scaled[i] = temperature_scale(test_mats[i], mean_T)
        raw_ll = log_loss(y_train, oof_mats[i])
        scaled_ll = log_loss(y_train, oof_scaled[i])
        print(f"{m_name:15s} | Mean T: {mean_T:.4f} | LogLoss: {raw_ll:.5f} -> {scaled_ll:.5f} ({scaled_ll-raw_ll:+.5f})", flush=True)

    # 4. Level-2 Meta-Learner (Simplex Logit Blend)
    print("\n--- Optimizing Stacking Weights (5-Fold Nested CV) ---", flush=True)
    
    def logit_blend(weights, mats):
        w = np.array(weights, dtype=np.float64)
        w = w / np.sum(w)
        log_sum = np.zeros_like(mats[0], dtype=np.float64)
        for i in range(len(mats)):
            log_sum += w[i] * np.log(np.clip(mats[i], 1e-7, 1.0))
        return softmax(log_sum, axis=1).astype(np.float32)

    stack_oof = np.zeros((len(y_train), 7), dtype=np.float32)
    fold_weights = []

    for fold in range(5):
        val_mask = (folds == fold)
        tr_mask = (folds != fold)
        
        # Optimize weights on training folds
        def obj(w):
            p = logit_blend(w, [m[tr_mask] for m in oof_scaled])
            return log_loss(y_train[tr_mask], p)
            
        init_w = np.ones(M) / M
        bnds = [(0.0, 1.0) for _ in range(M)]
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        res = minimize(obj, init_w, bounds=bnds, constraints=cons, method='SLSQP')
        w_opt = res.x / np.sum(res.x)
        fold_weights.append(w_opt)
        
        # Predict on validation fold
        stack_oof[val_mask] = logit_blend(w_opt, [m[val_mask] for m in oof_scaled])

    mean_weights = np.mean(fold_weights, axis=0)
    mean_weights = mean_weights / np.sum(mean_weights)
    stack_test = logit_blend(mean_weights, test_scaled)

    stack_raw_ll = log_loss(y_train, stack_oof)
    stack_raw_f1 = f1_score(y_train, stack_oof.argmax(axis=1), average="macro")
    print(f"\nOptimal Stacking Weights: {dict(zip(loaded_models, np.round(mean_weights, 4)))}", flush=True)
    print(f"Stacking Global OOF LogLoss: {stack_raw_ll:.5f}", flush=True)
    print(f"Stacking Global Raw Macro F1: {stack_raw_f1:.5f}", flush=True)

    # 5. Exact Macro-F1 Threshold Optimization (5-Fold Nested)
    print("\n--- Running 5-Fold Nested OOF Macro-F1 Multiplier Optimization ---", flush=True)
    nested_preds = np.zeros(len(y_train), dtype=np.int32)
    final_thetas = []

    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        
        p_tune, y_tune = stack_oof[tune_mask], y_train[tune_mask]
        p_val = stack_oof[val_mask]
        
        idx_tune = np.arange(len(y_tune))
        if len(y_tune) > 250000:
            np.random.seed(42 + fold)
            sss = StratifiedShuffleSplit(n_splits=1, train_size=250000, random_state=42 + fold)
            sub_idx, _ = next(sss.split(idx_tune, y_tune))
            p_tune_sub, y_tune_sub = p_tune[sub_idx], y_tune[sub_idx]
        else:
            p_tune_sub, y_tune_sub = p_tune, y_tune
            
        theta = optimize_log_multipliers(y_tune_sub, p_tune_sub)
        final_thetas.append(theta)
        
        val_scores = np.log(np.clip(p_val, 1e-7, 1.0)) + theta
        nested_preds[val_mask] = val_scores.argmax(axis=1)

    nested_tuned_f1 = float(f1_score(y_train, nested_preds, average="macro"))
    mean_theta = np.mean(final_thetas, axis=0)

    q4_f1 = float(f1_score(y_train[q4_mask], nested_preds[q4_mask], average="macro"))
    low_cust_f1 = float(f1_score(y_train[low_cust_mask], nested_preds[low_cust_mask], average="macro"))

    print("\n=======================================================", flush=True)
    print(f">>> FINAL STACK V5 NESTED TUNED MACRO F1: {nested_tuned_f1:.5f} <<<", flush=True)
    print(f">>> Gain over Raw: +{nested_tuned_f1 - stack_raw_f1:.5f} <<<", flush=True)
    print(f">>> Q4 Slice Tuned F1: {q4_f1:.5f} | LowCust Tuned F1: {low_cust_f1:.5f} <<<", flush=True)
    print(f"Mean Theta Multipliers: {np.round(mean_theta, 4)}", flush=True)
    print(classification_report(y_train, nested_preds, target_names=CLASSES, digits=4), flush=True)
    print("=======================================================", flush=True)

    # Save artifacts
    np.save(os.path.join(PROCESSED_DIR, "oof_stack_v5.npy"), stack_oof)
    np.save(os.path.join(PROCESSED_DIR, "test_stack_v5.npy"), stack_test)

    # Generate final test predictions with mean theta
    final_test_scores = np.log(np.clip(stack_test, 1e-7, 1.0)) + mean_theta
    final_test_preds = final_test_scores.argmax(axis=1)
    
    # Save test predictions mapped to class strings
    df_sub = pd.DataFrame({
        "shipment_id": df_test_meta["shipment_id"].values,
        "status_penanganan": [CLASSES[i] for i in final_test_preds]
    })
    sub_path = os.path.join(MODELS_DIR, "submission_v5_candidate.csv")
    df_sub.to_csv(sub_path, index=False)
    print(f"Saved candidate submission to {sub_path} ({len(df_sub):,} rows)", flush=True)
    
    class_dist = df_sub["status_penanganan"].value_counts(normalize=True).to_dict()
    print("\nSubmission Class Distribution:")
    for c, prop in class_dist.items():
        print(f"  {c:22s}: {prop*100:5.2f}%")

    config = {
        "models": loaded_models,
        "weights": dict(zip(loaded_models, mean_weights.tolist())),
        "temperatures": {m: float(np.mean(model_temperatures[m])) for m in loaded_models},
        "mean_thetas": mean_theta.tolist(),
        "diagnostics": {
            "LogLoss": stack_raw_ll,
            "Raw_F1": stack_raw_f1,
            "Nested_Tuned_F1": nested_tuned_f1,
            "Q4_Slice_F1": q4_f1,
            "LowCust_F1": low_cust_f1
        },
        "class_distribution": class_dist,
        "elapsed_seconds": round(time.time() - start_time, 2)
    }

    with open(os.path.join(MODELS_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nAll Stage 4 V5 stacking artifacts complete in {time.time()-start_time:.2f}s!")

if __name__ == "__main__":
    main()

