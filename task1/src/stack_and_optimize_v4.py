"""Stage 4: Calibration -> Stacking -> Exact Nested Macro-F1 Post-Processing
Authors: Team 'ETS rata kiri, lomba rata kanan'

Strict Mathematical Order per tasks/phase4_v4_flash_plan.md & phase4_stage4_spec.md:
1. Alignment Verification:
   - Ensure all models strictly aligned with shipment_id.
   - Load sub_02 anchor (oof_lgbm.npy, oof_xgb.npy, test_lgbm.npy, test_xgb.npy) and reconcile via shipment_id merge.
2. Per-Model Temperature Scaling (5-Fold Nested OOF):
   - Fit scalar T_m in [0.5, 2.0] per model fold.
3. Level-2 Meta-Learner Comparison (5-Fold Nested OOF):
   - Candidate A: Simplex Probability Weighted Blend (SLSQP minimizing LogLoss).
   - Candidate B: Global Logit Blend (softmax(sum w_m log P_m)).
   - Candidate C: Optimal Grand Blend with sub_02 anchor (reconciled by shipment_id).
4. Exact Macro-F1 Log-Multiplier Optimization (5-Fold Nested CV):
   - 6 free log-multipliers theta in [-0.8, 0.8]^7 anchored at normal (theta_3 = 0.0).
   - Fast coordinate ascent + Powell polishing + cross-validation.
5. Save ensemble_config.json, oof_stack_v4.npy, test_stack_v4.npy.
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
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/stack_v4"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v4.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v4.parquet")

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
    print("=== Stage 4: Calibration -> Stacking -> Exact Nested Post-Processing ===")
    
    # 1. Load Alignment & Metadata
    print("Loading train & test metadata for alignment...")
    t0 = time.time()
    df_train_meta = pd.read_parquet(TRAIN_PARQUET, columns=["shipment_id", "target_idx", "fold", "customer_id", "ship_month"])
    df_test_meta = pd.read_parquet(TEST_PARQUET, columns=["shipment_id"])
    print(f"Loaded metadata in {time.time()-t0:.2f}s")
    
    assert df_train_meta["shipment_id"].is_monotonic_increasing, "Train shipment_id not sorted!"
    assert df_test_meta["shipment_id"].is_monotonic_increasing, "Test shipment_id not sorted!"
    
    y_train = df_train_meta["target_idx"].values
    folds = df_train_meta["fold"].values
    ship_months = df_train_meta["ship_month"].values if "ship_month" in df_train_meta.columns else np.zeros(len(df_train_meta))
    cust_train_counts = df_train_meta["customer_id"].value_counts().to_dict()
    low_cust_mask = df_train_meta["customer_id"].map(cust_train_counts).values <= 1
    q4_mask = (ship_months >= 10)

    # 2. Collect Available Stage 3 Models
    model_candidates = [
        ("lgbm_v4", "oof_lgbm_v4.npy", "test_lgbm_v4.npy"),
        ("lgbm_v4_div", "oof_lgbm_v4_div.npy", "test_lgbm_v4_div.npy"),
        ("xgb_v4", "oof_xgb_v4.npy", "test_xgb_v4.npy"),
        ("cat_v4", "oof_cat_v4.npy", "test_cat_v4.npy")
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
            print(f"Loaded {name:15s} | Raw Macro F1: {raw_f1:.5f} | LogLoss: {ll:.5f}")

    # Also load and reconcile sub_02 anchor via shipment_id merge
    anchor_oof_path = os.path.join(PROCESSED_DIR, "oof_xgb.npy")
    anchor_test_path = os.path.join(PROCESSED_DIR, "test_xgb.npy")
    anchor_tr_meta = os.path.join(PROCESSED_DIR, "train_features.parquet")
    anchor_te_meta = os.path.join(PROCESSED_DIR, "test_features.parquet")
    
    if os.path.exists(anchor_oof_path) and os.path.exists(anchor_tr_meta):
        print("\nLoading and reconciling verified sub_02 anchor via shipment_id merge...")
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
        print(f"Loaded sub_02_anchor  | Raw Macro F1: {raw_f1_anc:.5f} | LogLoss: {ll_anc:.5f}")
        loaded_models.append("sub_02_anchor")
        oof_mats.append(oof_anchor)
        test_mats.append(test_anchor)

    assert len(loaded_models) >= 2, f"Need at least 2 models for stacking, found {len(loaded_models)}"
    print(f"\nTotal models assembled for stacking: {len(loaded_models)} -> {loaded_models}")

    # Pairwise agreement
    print("\nPairwise Prediction Agreement Matrix (Argmax match %):")
    for i, m1 in enumerate(loaded_models):
        row = []
        for j, m2 in enumerate(loaded_models):
            agree = np.mean(oof_mats[i].argmax(axis=1) == oof_mats[j].argmax(axis=1)) * 100.0
            row.append(f"{agree:5.1f}%")
        print(f"{m1:15s}: {' '.join(row)}")

    # 3. Step 4.2: Per-Model Temperature Scaling (5-Fold Nested OOF)
    print("\n================ Step 4.2: Temperature Scaling (Nested OOF) ================")
    oof_scaled = [np.zeros_like(m) for m in oof_mats]
    test_scaled = [np.zeros_like(m) for m in test_mats]
    temperatures_summary = {}

    for idx, name in enumerate(loaded_models):
        t_list = []
        for f in range(5):
            val_m = (folds == f)
            tr_m = (folds != f)
            T_f = fit_temperature(y_train[tr_m], oof_mats[idx][tr_m])
            t_list.append(T_f)
            oof_scaled[idx][val_m] = temperature_scale(oof_mats[idx][val_m], T_f)
        
        mean_T = float(np.mean(t_list))
        test_scaled[idx] = temperature_scale(test_mats[idx], mean_T)
        temperatures_summary[name] = {"fold_temperatures": t_list, "mean_temperature": mean_T}
        
        ll_orig = log_loss(y_train, oof_mats[idx])
        ll_calib = log_loss(y_train, oof_scaled[idx])
        print(f"Model {name:15s} | Mean T: {mean_T:.4f} | LogLoss: {ll_orig:.5f} -> {ll_calib:.5f} ({ll_calib-ll_orig:+.5f})")

    # 4. Step 4.3: Level-2 Meta-Learner Candidates
    print("\n================ Step 4.3: Meta-Learner Evaluation ================")
    
    # Candidate A: Simplex Probability Weighted Blend (SLSQP minimizing LogLoss)
    print("Evaluating Candidate A (Simplex Probability Blend)...")
    oof_cand_a = np.zeros_like(oof_scaled[0])
    test_cand_a = np.zeros_like(test_scaled[0])
    weights_a_list = []

    for f in range(5):
        val_m = (folds == f)
        tr_m = (folds != f)
        
        def obj_blend(w):
            w = w / np.sum(w)
            p_b = sum(w[i] * oof_scaled[i][tr_m] for i in range(len(loaded_models)))
            return log_loss(y_train[tr_m], p_b)
            
        init_w = np.ones(len(loaded_models)) / len(loaded_models)
        bnds = [(0.0, 1.0) for _ in range(len(loaded_models))]
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        res = minimize(obj_blend, init_w, method='SLSQP', bounds=bnds, constraints=cons)
        w_f = res.x / np.sum(res.x)
        weights_a_list.append(w_f)
        
        oof_cand_a[val_m] = sum(w_f[i] * oof_scaled[i][val_m] for i in range(len(loaded_models)))
        test_cand_a += (sum(w_f[i] * test_scaled[i] for i in range(len(loaded_models))) / 5.0)

    mean_weights_a = np.mean(weights_a_list, axis=0)
    ll_a = log_loss(y_train, oof_cand_a)
    f1_a = f1_score(y_train, oof_cand_a.argmax(axis=1), average="macro")
    print(f"Cand A (Simplex Blend) | OOF LogLoss: {ll_a:.5f} | Raw F1: {f1_a:.5f} | Weights: {dict(zip(loaded_models, np.round(mean_weights_a, 4)))}")

    # Candidate B: Log-Odds (Logit) Blend
    print("\nEvaluating Candidate B (Logit Blend)...")
    oof_cand_b = np.zeros_like(oof_scaled[0])
    test_cand_b = np.zeros_like(test_scaled[0])
    weights_b_list = []

    for f in range(5):
        val_m = (folds == f)
        tr_m = (folds != f)
        
        logits_tr = [np.log(np.clip(oof_scaled[i][tr_m], 1e-7, 1.0)) for i in range(len(loaded_models))]
        
        def obj_logit(w):
            w = w / np.sum(w)
            blended_logit = sum(w[i] * logits_tr[i] for i in range(len(loaded_models)))
            p_b = softmax(blended_logit, axis=1)
            return log_loss(y_train[tr_m], p_b)
            
        init_w = np.ones(len(loaded_models)) / len(loaded_models)
        bnds = [(0.0, 1.0) for _ in range(len(loaded_models))]
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        res = minimize(obj_logit, init_w, method='SLSQP', bounds=bnds, constraints=cons)
        w_f = res.x / np.sum(res.x)
        weights_b_list.append(w_f)
        
        logits_val = [np.log(np.clip(oof_scaled[i][val_m], 1e-7, 1.0)) for i in range(len(loaded_models))]
        oof_cand_b[val_m] = softmax(sum(w_f[i] * logits_val[i] for i in range(len(loaded_models))), axis=1)
        
        logits_test = [np.log(np.clip(test_scaled[i], 1e-7, 1.0)) for i in range(len(loaded_models))]
        test_cand_b += (softmax(sum(w_f[i] * logits_test[i] for i in range(len(loaded_models))), axis=1) / 5.0)

    mean_weights_b = np.mean(weights_b_list, axis=0)
    ll_b = log_loss(y_train, oof_cand_b)
    f1_b = f1_score(y_train, oof_cand_b.argmax(axis=1), average="macro")
    print(f"Cand B (Logit Blend)   | OOF LogLoss: {ll_b:.5f} | Raw F1: {f1_b:.5f} | Weights: {dict(zip(loaded_models, np.round(mean_weights_b, 4)))}")

    winning_strategy = "Cand_A_Simplex" if ll_a <= ll_b else "Cand_B_Logit"
    best_ll = min(ll_a, ll_b)
    best_oof = oof_cand_a if ll_a <= ll_b else oof_cand_b
    best_test = test_cand_a if ll_a <= ll_b else test_cand_b
    
    print(f"\n>>> Selected Winning Meta-Strategy: {winning_strategy} with OOF LogLoss {best_ll:.5f} <<<")

    # 5. Step 4.4: Exact Macro-F1 Log-Multiplier Optimization (5-Fold Nested CV)
    print("\n================ Step 4.4: Nested Threshold Optimization ================")
    nested_preds = np.zeros(len(df_train_meta), dtype=np.int32)
    fold_thetas = []

    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        
        p_tune = best_oof[tune_mask]
        y_tune = y_train[tune_mask]
        p_val = best_oof[val_mask]
        
        if len(y_tune) > 300000:
            idx_tune = np.arange(len(y_tune))
            sss = StratifiedShuffleSplit(n_splits=1, train_size=250000, random_state=42 + fold)
            tune_sub_idx, _ = next(sss.split(idx_tune, y_tune))
            p_tune_sub, y_tune_sub = p_tune[tune_sub_idx], y_tune[tune_sub_idx]
        else:
            p_tune_sub, y_tune_sub = p_tune, y_tune
            
        opt_theta = optimize_log_multipliers(y_tune_sub, p_tune_sub)
        fold_thetas.append(opt_theta)
        
        val_scores = np.log(np.clip(p_val, 1e-7, 1.0)) + opt_theta
        nested_preds[val_mask] = val_scores.argmax(axis=1)
        f1_f = f1_score(y_train[val_mask], nested_preds[val_mask], average="macro")
        print(f"Fold {fold} Multipliers: {np.round(opt_theta, 4)} | Nested Tuned F1: {f1_f:.5f}")

    nested_tuned_f1 = float(f1_score(y_train, nested_preds, average="macro"))
    mean_theta = np.mean(fold_thetas, axis=0)
    std_theta = np.std(fold_thetas, axis=0)
    
    # Slice Diagnostics
    q4_slice_f1 = float(f1_score(y_train[q4_mask], nested_preds[q4_mask], average="macro"))
    low_cust_f1 = float(f1_score(y_train[low_cust_mask], nested_preds[low_cust_mask], average="macro"))
    
    print(f"\n==================== FINAL STAGE 4 RESULTS ====================")
    print(f">>> Grand Stack 5-Fold Nested Tuned Macro F1: {nested_tuned_f1:.5f} <<<")
    print(f">>> Q4 Slice Tuned F1: {q4_slice_f1:.5f} | LowCust Tuned F1: {low_cust_f1:.5f} <<<")
    print(f"Mean Theta Multipliers: {np.round(mean_theta, 4)}")
    print(f"Std Theta Multipliers:  {np.round(std_theta, 4)}")
    print(f"Theta Stability Check: {'PASSED (max std < 0.05)' if np.max(std_theta) < 0.05 else 'WARNING (max std >= 0.05)'}")
    print("\nClassification Report (Nested Tuned):")
    print(classification_report(y_train, nested_preds, target_names=CLASSES, digits=4))

    # Save artifacts
    oof_out = os.path.join(PROCESSED_DIR, "oof_stack_v4.npy")
    test_out = os.path.join(PROCESSED_DIR, "test_stack_v4.npy")
    np.save(oof_out, best_oof.astype(np.float32))
    np.save(test_out, best_test.astype(np.float32))

    ensemble_config = {
        "strategy": winning_strategy,
        "models": loaded_models,
        "temperatures": temperatures_summary,
        "blend_weights_cand_a": mean_weights_a.tolist(),
        "blend_weights_cand_b": mean_weights_b.tolist(),
        "mean_log_multipliers": mean_theta.tolist(),
        "std_log_multipliers": std_theta.tolist(),
        "diagnostics": {
            "OOF_LogLoss": float(best_ll),
            "Nested_Tuned_Macro_F1": nested_tuned_f1,
            "Q4_Slice_F1": q4_slice_f1,
            "LowCust_F1": low_cust_f1
        }
    }
    
    config_out = os.path.join(MODELS_DIR, "ensemble_config.json")
    with open(config_out, "w") as f:
        json.dump(ensemble_config, f, indent=2)

    print(f"\nSaved winning OOF to {oof_out}")
    print(f"Saved winning Test to {test_out}")
    print(f"Saved Ensemble Config to {config_out}")
    print(f"Stage 4 completed in {time.time()-start_time:.2f}s ({(time.time()-start_time)/60:.2f} min)")

if __name__ == "__main__":
    main()
