"""
5-Fold CatBoost Multiclass Training Pipeline (EXP-02)
Authors: Team 'ETS rata kiri, lomba rata kanan'
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, classification_report

PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/cat_v1"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features.parquet")

os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    start_time = time.time()
    print("=== 5-Fold CatBoost Multiclass Training Pipeline (EXP-02) ===")
    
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
    
    drop_cols = [
        "shipment_id", "status_penanganan", "target_idx", "fold",
        "customer_id", "courier_id"
    ]
    feat_cols = [c for c in df_train.columns if c not in drop_cols]
    
    cat_features = []
    for c in feat_cols:
        if df_train[c].dtype.name == "category" or df_train[c].dtype == "object":
            df_train[c] = df_train[c].astype(str).fillna("missing")
            df_test[c] = df_test[c].astype(str).fillna("missing")
            cat_features.append(c)

    print(f"Total features: {len(feat_cols)} | Categorical features: {len(cat_features)}")

    oof_probs = np.zeros((len(df_train), 7), dtype=np.float32)
    test_probs = np.zeros((len(df_test), 7), dtype=np.float32)

    fold_f1s = []
    
    for fold in range(5):
        print(f"\n--- Training CatBoost Fold {fold} ---")
        t_fold = time.time()
        
        tr_mask = (folds != fold)
        val_mask = (folds == fold)
        
        train_pool = Pool(df_train.loc[tr_mask, feat_cols], y_train[tr_mask], cat_features=cat_features)
        val_pool = Pool(df_train.loc[val_mask, feat_cols], y_train[val_mask], cat_features=cat_features)
        
        model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1500,
            learning_rate=0.06,
            depth=7,
            random_seed=42,
            thread_count=16,
            early_stopping_rounds=40,
            verbose=150
        )
        
        model.fit(train_pool, eval_set=val_pool)
        
        val_preds_prob = model.predict_proba(val_pool)
        oof_probs[val_mask] = val_preds_prob
        
        test_pool = Pool(df_test[feat_cols], cat_features=cat_features)
        test_preds_prob = model.predict_proba(test_pool)
        test_probs += (test_preds_prob / 5.0)
        
        fold_raw_f1 = f1_score(y_train[val_mask], val_preds_prob.argmax(axis=1), average="macro")
        fold_f1s.append(fold_raw_f1)
        print(f"CatBoost Fold {fold} finished in {time.time()-t_fold:.2f}s | Raw Macro F1: {fold_raw_f1:.5f}")
        
        model_path = os.path.join(MODELS_DIR, f"cat_fold_{fold}.cbm")
        model.save_model(model_path)

    global_raw_f1 = f1_score(y_train, oof_probs.argmax(axis=1), average="macro")
    print(f"\n>>> 5-Fold CatBoost Global Raw Macro F1: {global_raw_f1:.5f} <<<")
    print(classification_report(y_train, oof_probs.argmax(axis=1), target_names=classes, digits=4))

    # Save OOF and Test
    oof_out = os.path.join(PROCESSED_DIR, "oof_cat.npy")
    test_out = os.path.join(PROCESSED_DIR, "test_cat.npy")
    np.save(oof_out, oof_probs)
    np.save(test_out, test_probs)
    print(f"Saved CatBoost OOF to: {oof_out}")
    print(f"Saved CatBoost Test to: {test_out}")

    total_time = time.time() - start_time
    print(f"CatBoost pipeline complete in {total_time/60:.2f} mins.")

if __name__ == "__main__":
    main()
