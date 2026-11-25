"""5-Fold LightGBM Multiclass Training Pipeline (V5 ExtraTrees / Deep Diversity)
Authors: Team 'ETS rata kiri, lomba rata kanan'

Features: 466 selected V5 features with randomized split thresholds (extra_trees=True)
and deep feature subsampling (colsample_bytree=0.40) for maximal ensemble orthogonality.
"""

import os
import sys
import time
import json
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, log_loss, classification_report
from scipy.optimize import minimize

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/lgbm_v5_div"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v5.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v5.parquet")
SELECTED_FEATS_JSON = os.path.join(PROCESSED_DIR, "v5_selected_features.json")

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
    mult = np.ones(7, dtype=np.float64)
    best_f1 = f1_score(y_true, probs.argmax(axis=1), average="macro")
    
    for _ in range(3):
        for k in [0, 1, 2, 4, 5, 6]:
            best_w = mult[k]
            for w in np.linspace(0.4, 2.5, 43):
                m_try = mult.copy()
                m_try[k] = w
                pred = (probs * m_try).argmax(axis=1)
                f1_val = f1_score(y_true, pred, average="macro")
                if f1_val > best_f1:
                    best_f1 = f1_val
                    best_w = w
            mult[k] = best_w
            
    theta_init = np.log(np.clip(mult, 1e-4, 10.0))
    free_indices = [0, 1, 2, 4, 5, 6]
    
    def loss_fn(free_theta):
        theta = np.zeros(7, dtype=np.float64)
        for i, idx in enumerate(free_indices):
            theta[idx] = free_theta[i]
        scores = np.log(np.clip(probs, 1e-7, 1.0)) + theta
        pred = scores.argmax(axis=1)
        return -f1_score(y_true, pred, average="macro")
    
    res = minimize(
        loss_fn,
        theta_init[free_indices],
        method='Powell',
        options={'maxiter': 100, 'ftol': 1e-5}
    )
    
    opt_theta = np.zeros(7, dtype=np.float64)
    if res.success:
        for i, idx in enumerate(free_indices):
            opt_theta[idx] = res.x[i]
    else:
        opt_theta = theta_init
        opt_theta[3] = 0.0
        
    return opt_theta

def main():
    start_time = time.time()
    print("=== 5-Fold LightGBM Multiclass Training Pipeline (V5 ExtraTrees Diversity) ===", flush=True)
    
    with open(SELECTED_FEATS_JSON, "r") as f:
        config = json.load(f)
    feat_cols = config["feature_columns"]
    print(f"Loaded {len(feat_cols)} selected V5 features from {SELECTED_FEATS_JSON}", flush=True)

    print("Loading train and test features from Parquet...", flush=True)
    t0 = time.time()
    df_train = pd.read_parquet(TRAIN_PARQUET)
    df_test = pd.read_parquet(TEST_PARQUET)
    print(f"Loaded Train {df_train.shape} and Test {df_test.shape} in {time.time()-t0:.2f}s", flush=True)


    # --- V5 integrity guards (audit fix) ---
    assert len(feat_cols) == 466, f"Expected 466 clean features, got {len(feat_cols)}"
    assert len(set(feat_cols)) == 466, "Duplicate feature names"
    assert not any(c in feat_cols for c in ["customer_id","courier_id","hub_id","kota_asal","kota_tujuan","target_idx","fold","shipment_id","status_penanganan"]), "ID/meta column leaked into features"
    assert df_train["shipment_id"].is_monotonic_increasing and df_test["shipment_id"].is_monotonic_increasing, "shipment_id not sorted"
    assert sorted(pd.unique(df_train["fold"]).tolist()) == [0,1,2,3,4], "Unexpected fold schema"
    _fo = pd.read_parquet(os.path.join(PROCESSED_DIR, "folds_5stratified_seed42.parquet"))
    _chk = df_train[["shipment_id","fold"]].merge(_fo[["shipment_id","fold"]], on="shipment_id", suffixes=("","_ref"), validate="one_to_one")
    assert len(_chk)==len(df_train) and (_chk["fold"]==_chk["fold_ref"]).all(), "Fold assignment differs from folds_5stratified_seed42.parquet"
    del _fo, _chk

    y_train = df_train["target_idx"].values
    folds = df_train["fold"].values
    ship_months = df_train["ship_month"].values

    cust_train_counts = df_train["customer_id"].value_counts()
    
    # Ensure categorical dtypes match
    for c in feat_cols:
        if df_train[c].dtype == "object" or str(df_train[c].dtype) in ["string", "str", "category"]:
            df_train[c] = df_train[c].astype("category")
            df_test[c] = df_test[c].astype("category")

    oof_probs = np.zeros((len(df_train), 7), dtype=np.float32)
    test_probs = np.zeros((len(df_test), 7), dtype=np.float32)

    lgb_params = {
        "objective": "multiclass",
        "num_class": 7,
        "extra_trees": True,
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_child_samples": 40,
        "colsample_bytree": 0.40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
        "importance_type": "gain"
    }

    fold_f1s = []
    
    for fold in range(5):
        print(f"\n--- Training LightGBM V5 ExtraTrees Fold {fold}/4 ---", flush=True)
        t_fold = time.time()
        
        tr_mask = (folds != fold)
        val_mask = (folds == fold)
        
        X_tr, y_tr = df_train.loc[tr_mask, feat_cols], y_train[tr_mask]
        X_val, y_val = df_train.loc[val_mask, feat_cols], y_train[val_mask]
        
        model = lgb.LGBMClassifier(**lgb_params, n_estimators=2500)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)]
        )
        
        # OOF Predictions
        val_preds_prob = model.predict_proba(X_val)
        oof_probs[val_mask] = val_preds_prob
        
        # Test Predictions
        test_preds_prob = model.predict_proba(df_test[feat_cols])
        test_probs += (test_preds_prob / 5.0)
        
        fold_raw_f1 = f1_score(y_val, val_preds_prob.argmax(axis=1), average="macro")
        fold_f1s.append(fold_raw_f1)
        print(f"Fold {fold} finished in {time.time()-t_fold:.2f}s | Best Iter: {model.best_iteration_} | Raw Macro F1: {fold_raw_f1:.5f}", flush=True)
        
        # Save model artifact
        model_path = os.path.join(MODELS_DIR, f"lgbm_et_fold_{fold}.txt")
        model.booster_.save_model(model_path)
        
        del X_tr, y_tr, X_val, y_val, model
        gc.collect()

    # Diagnostics
    global_logloss = float(log_loss(y_train, oof_probs))
    global_raw_f1 = float(f1_score(y_train, oof_probs.argmax(axis=1), average="macro"))
    
    print("\n=======================================================", flush=True)
    print(f">>> 5-Fold LightGBM V5 ExtraTrees Global OOF LogLoss: {global_logloss:.5f} <<<", flush=True)
    print(f">>> 5-Fold LightGBM V5 ExtraTrees Global Raw Macro F1: {global_raw_f1:.5f} <<<", flush=True)
    print(classification_report(y_train, oof_probs.argmax(axis=1), target_names=CLASSES, digits=4), flush=True)
    print("=======================================================", flush=True)

    # Nested Out-of-Fold Threshold Multiplier Optimization
    print("\n--- Running 5-Fold Nested OOF Log-Multiplier Search ---", flush=True)
    nested_preds = np.zeros(len(y_train), dtype=np.int32)
    fold_thetas = []
    
    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        
        p_tune, y_tune = oof_probs[tune_mask], y_train[tune_mask]
        p_val = oof_probs[val_mask]
        
        idx_tune = np.arange(len(y_tune))
        if len(y_tune) > 250000:
            np.random.seed(42 + fold)
            from sklearn.model_selection import StratifiedShuffleSplit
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
    
    q4_mask = (ship_months >= 10)
    q4_slice_f1 = float(f1_score(y_train[q4_mask], nested_preds[q4_mask], average="macro"))
    
    low_cust_mask = df_train["customer_id"].map(cust_train_counts).values <= 1
    low_cust_f1 = float(f1_score(y_train[low_cust_mask], nested_preds[low_cust_mask], average="macro"))
    
    print(f"\n>>> 5-Fold LightGBM V5 ExtraTrees Nested Tuned Macro F1: {nested_tuned_f1:.5f} (+{nested_tuned_f1-global_raw_f1:.5f}) <<<", flush=True)
    print(f">>> Q4 Slice Tuned F1: {q4_slice_f1:.5f} | LowCust Tuned F1: {low_cust_f1:.5f} <<<", flush=True)
    print(f"Mean Theta Multipliers: {np.round(mean_theta, 4)}", flush=True)
    print(classification_report(y_train, nested_preds, target_names=CLASSES, digits=4), flush=True)

    # Save OOF and Test probability matrices
    oof_out = os.path.join(PROCESSED_DIR, "oof_lgbm_v5_div.npy")
    test_out = os.path.join(PROCESSED_DIR, "test_lgbm_v5_div.npy")
    np.save(oof_out, oof_probs)
    np.save(test_out, test_probs)
    
    results = {
        "model": "lgbm_v5_div",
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
        "fold_f1s": fold_f1s
    }
    
    config_out = os.path.join(MODELS_DIR, "config.json")
    with open(config_out, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nAll LightGBM V5 ExtraTrees artifacts saved successfully! Total time: {time.time()-start_time:.2f}s", flush=True)

if __name__ == "__main__":
    main()

