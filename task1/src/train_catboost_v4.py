"""5-Fold CatBoost Multiclass Training Pipeline (V4 Plain Oblivious Trees)
Authors: Team 'ETS rata kiri, lomba rata kanan'

Specification per tasks/phase4_v4_flash_plan.md:
- Boosting Type: Plain (oblivious trees)
- Depth: 7
- Learning Rate: 0.06
- Iterations: 2200
- L2 Leaf Reg: 5.0
- Early Stopping: 60
- Thread Count: 16
- Random Seed: 42
- CRITICAL RAM/SPEED RULE: Pass low/medium-cardinality categoricals + hub_id, package_id, promo_id,
  kota_asal, kota_tujuan as cat_features. DO NOT pass customer_id or courier_id strings.
- Outputs: oof_cat_v4.npy, test_cat_v4.npy, models/cat_v4/cat_fold_{0..4}.cbm
"""

import os
import sys
import time
import json
import gc
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, log_loss, classification_report
from sklearn.model_selection import StratifiedShuffleSplit

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/cat_v4"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v4.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v4.parquet")
SELECTED_FEATS_JSON = os.path.join(PROCESSED_DIR, "v4_selected_features.json")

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

def optimize_log_multipliers(y_true, probs):
    """Powell-polished coordinate ascent on 6 free multipliers (normal anchored at index 3)."""
    from scipy.optimize import minimize
    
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
    print("=== 5-Fold CatBoost Multiclass Training Pipeline (V4 Plain Oblivious Trees, flush=True) ===")
    
    # 1. Load Selected Features
    print(f"Reading selected features configuration from {SELECTED_FEATS_JSON}...", flush=True)
    with open(SELECTED_FEATS_JSON, "r") as f:
        meta = json.load(f)
    feat_cols = meta["features"]
    print(f"Total locked features to train: {len(feat_cols, flush=True)}")

    # 2. Load Train and Test
    print("Loading Train and Test parquet...", flush=True)
    t0 = time.time()
    cols_to_load_train = list(set(feat_cols + ["shipment_id", "status_penanganan", "target_idx", "fold", "customer_id", "ship_month"]))
    cols_to_load_test = list(set(feat_cols + ["shipment_id"]))
    
    df_train = pd.read_parquet(TRAIN_PARQUET, columns=cols_to_load_train)
    df_test = pd.read_parquet(TEST_PARQUET, columns=cols_to_load_test)
    print(f"Loaded Train {df_train.shape} and Test {df_test.shape} in {time.time()-t0:.2f}s")

    # Safety: Verify row order
    assert df_train["shipment_id"].is_monotonic_increasing, "Train shipment_id is NOT sorted!"
    assert df_test["shipment_id"].is_monotonic_increasing, "Test shipment_id is NOT sorted!"

    y_train = df_train["target_idx"].values
    folds = df_train["fold"].values
    ship_months = df_train["ship_month"].values if "ship_month" in df_train.columns else np.zeros(len(df_train))
    cust_train_counts = df_train["customer_id"].value_counts().to_dict()

    # 3. Categorical features detection per specification
    # CRITICAL: DO NOT include customer_id or courier_id strings!
    cat_features = []
    for c in feat_cols:
        col_type = df_train[c].dtype.name
        if col_type in ["category", "object", "string"] or c in [
            "hub_id", "package_id", "promo_id", "channel", "pickup_type",
            "goods_category", "dest_region", "kota_asal", "kota_tujuan",
            "cust_notif", "cust_pref_pay", "cust_region", "cust_segment",
            "cust_loyalty", "cust_kota_tipe", "cour_vehicle", "cour_shift",
            "cour_contract", "hub_region", "hub_type", "pkg_speed",
            "pkg_handling", "prm_nama", "prm_tipe", "sc_first_event",
            "sc_last_event", "sc_last_device", "rt_s1_moda", "rt_s2_moda",
            "rt_s3_moda", "inv_base_type", "inv_base_pmeth", "inv_base_pstat",
            "inv_klaim_pmeth", "inv_klaim_pstat"
        ]:
            if c in feat_cols:
                df_train[c] = df_train[c].astype(str).fillna("__MISSING__")
                df_test[c] = df_test[c].astype(str).fillna("__MISSING__")
                cat_features.append(c)

    print(f"Native CatBoost categorical features ({len(cat_features, flush=True)}): {cat_features}")

    oof_probs = np.zeros((len(df_train), 7), dtype=np.float32)
    test_probs = np.zeros((len(df_test), 7), dtype=np.float32)
    fold_f1s = []

    # Prepare Test Pool
    print("Creating Test Pool...", flush=True)
    test_pool = Pool(df_test[feat_cols], cat_features=cat_features)

    for fold in range(5):
        print(f"\n==================== Training CatBoost Fold {fold}/5 ====================", flush=True)
        t_fold = time.time()
        
        tr_mask = (folds != fold)
        val_mask = (folds == fold)
        
        X_tr = df_train.loc[tr_mask, feat_cols]
        y_tr = y_train[tr_mask]
        X_val = df_train.loc[val_mask, feat_cols]
        y_val = y_train[val_mask]
        
        train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
        val_pool = Pool(X_val, y_val, cat_features=cat_features)
        
        model = CatBoostClassifier(
            loss_function="MultiClass",
            boosting_type="Plain",
            depth=7,
            learning_rate=0.06,
            iterations=2200,
            l2_leaf_reg=5.0,
            one_hot_max_size=10,
            early_stopping_rounds=60,
            random_seed=42 + fold,
            thread_count=16,
            verbose=200
        )
        
        model.fit(
            train_pool,
            eval_set=val_pool,
            use_best_model=True
        )
        
        val_preds = model.predict_proba(val_pool).astype(np.float32)
        oof_probs[val_mask] = val_preds
        
        test_fold_preds = model.predict_proba(test_pool).astype(np.float32)
        test_probs += (test_fold_preds / 5.0)
        
        fold_f1 = f1_score(y_val, val_preds.argmax(axis=1), average="macro")
        fold_ll = log_loss(y_val, val_preds)
        fold_f1s.append(fold_f1)
        print(f"Fold {fold} Finished in {time.time()-t_fold:.2f}s | Raw Macro F1: {fold_f1:.5f} | LogLoss: {fold_ll:.5f}")
        
        model_path = os.path.join(MODELS_DIR, f"cat_fold_{fold}.cbm")
        model.save_model(model_path)
        print(f"Saved model to {model_path}", flush=True)
        
        del train_pool, val_pool, X_tr, y_tr, X_val, y_val, model
        gc.collect()

    del test_pool
    gc.collect()

    # 4. Evaluation & Calibration
    print("\n==================== 5-Fold Evaluation & Diagnostics ====================", flush=True)
    global_raw_f1 = float(f1_score(y_train, oof_probs.argmax(axis=1), average="macro"))
    global_logloss = float(log_loss(y_train, oof_probs))
    print(f"5-Fold CatBoost V4 Raw Macro F1: {global_raw_f1:.5f}", flush=True)
    print(f"5-Fold CatBoost V4 MultiClass LogLoss: {global_logloss:.5f}", flush=True)

    # Nested Out-Of-Fold Multiplier Optimization
    print("\nRunning Nested 5-Fold Threshold Optimization...", flush=True)
    nested_preds = np.zeros(len(df_train), dtype=np.int32)
    fold_thetas = []

    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        
        p_tune = oof_probs[tune_mask]
        y_tune = y_train[tune_mask]
        p_val = oof_probs[val_mask]
        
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

    nested_tuned_f1 = float(f1_score(y_train, nested_preds, average="macro"))
    mean_theta = np.mean(fold_thetas, axis=0)
    
    # Q4 Slice F1
    q4_mask = (ship_months >= 10)
    q4_slice_f1 = float(f1_score(y_train[q4_mask], nested_preds[q4_mask], average="macro"))
    
    # Low Customer F1
    low_cust_mask = df_train["customer_id"].map(cust_train_counts).values <= 1
    low_cust_f1 = float(f1_score(y_train[low_cust_mask], nested_preds[low_cust_mask], average="macro"))
    
    print(f"\n>>> 5-Fold CatBoost V4 Nested Tuned Macro F1: {nested_tuned_f1:.5f} (+{nested_tuned_f1-global_raw_f1:.5f}, flush=True) <<<")
    print(f">>> Q4 Slice Tuned F1: {q4_slice_f1:.5f} | LowCust Tuned F1: {low_cust_f1:.5f} <<<", flush=True)
    print(f"Mean Theta Multipliers: {np.round(mean_theta, 4, flush=True)}")
    print(classification_report(y_train, nested_preds, target_names=CLASSES, digits=4, flush=True))

    # Save OOF and Test probability matrices
    oof_out = os.path.join(PROCESSED_DIR, "oof_cat_v4.npy")
    test_out = os.path.join(PROCESSED_DIR, "test_cat_v4.npy")
    np.save(oof_out, oof_probs)
    np.save(test_out, test_probs)
    
    results = {
        "model": "cat_v4",
        "n_features": len(feat_cols),
        "feat_cols": feat_cols,
        "diagnostics": {
            "LogLoss": global_logloss,
            "Raw_F1": global_raw_f1,
            "Nested_Tuned_F1": nested_tuned_f1,
            "Q4_Slice_F1": q4_slice_f1,
            "LowCust_F1": low_cust_f1
        },
        "mean_log_multipliers": mean_theta.tolist(),
        "fold_f1s": [float(x) for x in fold_f1s]
    }
    
    config_out = os.path.join(MODELS_DIR, "config.json")
    with open(config_out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved OOF to {oof_out}", flush=True)
    print(f"Saved Test to {test_out}", flush=True)
    print(f"Saved Config to {config_out}", flush=True)
    print(f"CatBoost V4 pipeline completed in {time.time()-start_time:.2f}s ({(time.time()-start_time)/60:.2f} min)")

if __name__ == "__main__":
    main()
