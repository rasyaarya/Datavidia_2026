"""
5-Fold LightGBM Multiclass Training Pipeline (V3: DGP-Exact Within-Split)
Authors: Team 'ETS rata kiri, lomba rata kanan'
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, classification_report

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/lgbm_v3"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v3.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v3.parquet")

os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    start_time = time.time()
    print("=== 5-Fold LightGBM Multiclass Training Pipeline (V3: DGP-Exact) ===")
    
    print("Loading train and test features from Parquet...")
    t0 = time.time()
    df_train = pd.read_parquet(TRAIN_PARQUET)
    df_test = pd.read_parquet(TEST_PARQUET)
    print(f"Loaded Train {df_train.shape} and Test {df_test.shape} in {time.time()-t0:.2f}s")

    classes = [
        'gagal_antar_awal', 'klaim_hilang', 'konfirmasi_alamat', 'normal',
        'retur_pengirim', 'rusak_perjalanan', 'tertunda_operasional'
    ]
    y_train = df_train["target_idx"].values
    folds = df_train["fold"].values
    
    # Feature columns to drop: omit target, meta, and high-cardinality raw categoricals
    drop_cols = [
        "shipment_id", "status_penanganan", "target_idx", "fold",
        "customer_id", "courier_id", "hub_id", "kota_asal", "kota_tujuan"
    ]
    feat_cols = [c for c in df_train.columns if c not in drop_cols]
    print(f"Number of training features: {len(feat_cols)}")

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
        "learning_rate": 0.06,
        "num_leaves": 63,
        "min_child_samples": 50,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
        "importance_type": "gain"
    }

    fold_f1s = []
    
    for fold in range(5):
        print(f"\n--- Training LightGBM V3 Fold {fold} ---")
        t_fold = time.time()
        
        tr_mask = (folds != fold)
        val_mask = (folds == fold)
        
        X_tr, y_tr = df_train.loc[tr_mask, feat_cols], y_train[tr_mask]
        X_val, y_val = df_train.loc[val_mask, feat_cols], y_train[val_mask]
        
        model = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(35, verbose=False), lgb.log_evaluation(100)]
        )
        
        # OOF Predictions
        val_preds_prob = model.predict_proba(X_val)
        oof_probs[val_mask] = val_preds_prob
        
        # Test Predictions
        test_preds_prob = model.predict_proba(df_test[feat_cols])
        test_probs += (test_preds_prob / 5.0)
        
        fold_raw_f1 = f1_score(y_val, val_preds_prob.argmax(axis=1), average="macro")
        fold_f1s.append(fold_raw_f1)
        print(f"Fold {fold} finished in {time.time()-t_fold:.2f}s | Best Iter: {model.best_iteration_} | Raw Macro F1: {fold_raw_f1:.5f}")
        
        # Save model artifact
        model_path = os.path.join(MODELS_DIR, f"lgbm_v3_fold_{fold}.txt")
        model.booster_.save_model(model_path)

    # Global Raw Macro F1
    global_raw_f1 = f1_score(y_train, oof_probs.argmax(axis=1), average="macro")
    print(f"\n=======================================================")
    print(f">>> 5-Fold LightGBM V3 Global Raw Argmax Macro F1: {global_raw_f1:.5f} <<<")
    print(f"Mean Fold F1: {np.mean(fold_f1s):.5f} +/- {np.std(fold_f1s):.5f}")
    print(classification_report(y_train, oof_probs.argmax(axis=1), target_names=classes, digits=4))
    print(f"=======================================================")

    # Nested Out-of-Fold Threshold Multiplier Optimization
    print("\n--- Running 5-Fold Nested OOF Multiplier Search ---")
    nested_preds = np.zeros(len(y_train), dtype=np.int32)
    fold_multipliers = []
    
    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        
        p_tune, y_tune = oof_probs[tune_mask], y_train[tune_mask]
        p_val = oof_probs[val_mask]
        
        mult = np.ones(7)
        best_f1 = f1_score(y_tune, p_tune.argmax(axis=1), average="macro")
        
        for _ in range(3):
            for k in range(7):
                best_w = mult[k]
                for w in np.linspace(0.4, 2.5, 43):
                    m_try = mult.copy()
                    m_try[k] = w
                    f1_try = f1_score(y_tune, (p_tune * m_try).argmax(axis=1), average="macro")
                    if f1_try > best_f1:
                        best_f1 = f1_try
                        best_w = w
                mult[k] = best_w
                
        fold_multipliers.append(mult)
        nested_preds[val_mask] = (p_val * mult).argmax(axis=1)

    nested_tuned_f1 = f1_score(y_train, nested_preds, average="macro")
    mean_multipliers = np.mean(fold_multipliers, axis=0)
    print(f"\n>>> NESTED OOF TUNED MULTIPLIER MACRO F1: {nested_tuned_f1:.5f} (+{nested_tuned_f1-global_raw_f1:.5f}) <<<")
    print(f"Mean Multipliers: {np.round(mean_multipliers, 3)}")
    print(classification_report(y_train, nested_preds, target_names=classes, digits=4))

    # Evaluate Test-n_split-Weighted Macro F1
    print("\n--- Evaluation on Test-n_split Distribution ---")
    test_weights = {1: 0.5330, 2: 0.3348, 3: 0.1059, 4: 0.0223, 5: 0.0040}
    n_tr = df_train["cust_split_cnt"].values
    w_f1_raw, w_f1_tuned = 0.0, 0.0
    for nb in [1, 2, 3, 4, 5]:
        m = (n_tr == nb) if nb < 5 else (n_tr >= 5)
        f_raw = f1_score(y_train[m], oof_probs[m].argmax(1), average="macro")
        f_tun = f1_score(y_train[m], nested_preds[m], average="macro")
        w_f1_raw += test_weights[nb] * f_raw
        w_f1_tuned += test_weights[nb] * f_tun
        print(f"  n_split == {nb}{'+' if nb==5 else ' '} (n={m.sum():7,d}, test_wt={100*test_weights[nb]:5.2f}%): RawF1={f_raw:.5f} | TunedF1={f_tun:.5f}")
    print(f">>> TEST-WEIGHTED RAW F1: {w_f1_raw:.5f} | TEST-WEIGHTED TUNED F1: {w_f1_tuned:.5f} <<<")

    # Save OOF and Test probability matrices
    np.save(os.path.join(PROCESSED_DIR, "oof_lgbm_v3.npy"), oof_probs)
    np.save(os.path.join(PROCESSED_DIR, "test_lgbm_v3.npy"), test_probs)
    
    with open(os.path.join(MODELS_DIR, "lgbm_v3_results.json"), "w") as f:
        json.dump({
            "global_raw_f1": float(global_raw_f1),
            "nested_tuned_f1": float(nested_tuned_f1),
            "test_weighted_raw_f1": float(w_f1_raw),
            "test_weighted_tuned_f1": float(w_f1_tuned),
            "mean_multipliers": mean_multipliers.tolist(),
            "fold_f1s": [float(x) for x in fold_f1s]
        }, f, indent=2)

    print(f"\nSaved OOF to {os.path.join(PROCESSED_DIR, 'oof_lgbm_v3.npy')}")
    print(f"Saved Test to {os.path.join(PROCESSED_DIR, 'test_lgbm_v3.npy')}")
    print(f"Pipeline finished in {time.time()-start_time:.2f}s ({(time.time()-start_time)/60:.2f} min)")

if __name__ == "__main__":
    main()
