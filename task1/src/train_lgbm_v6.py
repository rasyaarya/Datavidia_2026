"""5-Fold LightGBM Multiclass Training Pipeline — V6 Hilal-Fusion
Authors: Team 'ETS rata kiri, lomba rata kanan'

Features:
- 466 V5 clean features MINUS 32 noisy kota features (hcbm_kota_*, te_kota_*) = 434 features
- PLUS 42 V6 Hilal-Fusion features (14 robust scan2 + 28 transductive unlabeled entity LOO) = 476 features
Regularization & Training:
- Strict categorical regularization: min_data_per_group=500, cat_l2=50.0, cat_smooth=50.0, max_cat_threshold=16
- Tree params: colsample_bytree=0.55, learning_rate=0.05, num_leaves=63, SEED=42
- Mild class weighting: cw = (n_max / n_k) ** 0.25 passed as sample_weight in model.fit(...)
"""

import os
import time
import json
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, log_loss, classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.optimize import minimize

SEED = 42
PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
MODELS_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/models/lgbm_v6"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features_v5.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features_v5.parquet")
EXTRA_TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "v6_hilal_extra_train.parquet")
EXTRA_TEST_PARQUET = os.path.join(PROCESSED_DIR, "v6_hilal_extra_test.parquet")
V5_FEATS_JSON = os.path.join(PROCESSED_DIR, "v5_selected_features.json")
V6_FEATS_JSON = os.path.join(PROCESSED_DIR, "v6_selected_features.json")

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
        method="Powell",
        options={"maxiter": 100, "ftol": 1e-5}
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
    print("=== 5-Fold LightGBM V6 Hilal-Fusion Training Pipeline ===", flush=True)

    with open(V5_FEATS_JSON, "r") as f:
        v5_feats = json.load(f)["feature_columns"]
    assert len(v5_feats) == 466, f"Expected 466 V5 features, got {len(v5_feats)}"

    dropped_kota = [c for c in v5_feats if c.startswith("hcbm_kota_") or c.startswith("te_kota_")]
    assert len(dropped_kota) == 32, f"Expected 32 kota features to drop, got {len(dropped_kota)}: {dropped_kota}"
    kept_v5_feats = [c for c in v5_feats if c not in set(dropped_kota)]

    print("Loading V5 train/test parquets and V6 Hilal-Fusion extra parquets...", flush=True)
    t0 = time.time()
    base_meta = ["shipment_id", "target_idx", "fold", "customer_id"]
    load_meta_tr = [c for c in base_meta if c not in set(kept_v5_feats)]
    load_meta_te = [c for c in ["shipment_id", "customer_id"] if c not in set(kept_v5_feats)]

    df_train = pd.read_parquet(TRAIN_PARQUET, columns=load_meta_tr + kept_v5_feats)
    df_test = pd.read_parquet(TEST_PARQUET, columns=load_meta_te + kept_v5_feats)

    ex_train = pd.read_parquet(EXTRA_TRAIN_PARQUET)
    ex_test = pd.read_parquet(EXTRA_TEST_PARQUET)

    assert (df_train["shipment_id"].values == ex_train["shipment_id"].values).all(), "Train shipment_id mismatch!"
    assert (df_test["shipment_id"].values == ex_test["shipment_id"].values).all(), "Test shipment_id mismatch!"
    assert df_train["shipment_id"].is_monotonic_increasing and df_test["shipment_id"].is_monotonic_increasing

    existing_cols = set(df_train.columns)
    extra_cols = [c for c in ex_train.columns if c != "shipment_id" and c not in existing_cols]
    
    df_train = pd.concat([df_train, ex_train[extra_cols]], axis=1)
    df_test = pd.concat([df_test, ex_test[extra_cols]], axis=1)
    del ex_train, ex_test
    gc.collect()

    assert len(df_train.columns) == len(set(df_train.columns)), "Duplicate columns in df_train!"
    assert len(df_test.columns) == len(set(df_test.columns)), "Duplicate columns in df_test!"

    feat_cols = kept_v5_feats + extra_cols
    assert len(feat_cols) == len(set(feat_cols)), "Duplicate columns detected in feat_cols!"
    print(f"V6 Feature Matrix Ready in {time.time()-t0:.2f}s: {len(kept_v5_feats)} kept V5 + {len(extra_cols)} V6 extra = {len(feat_cols)} total features", flush=True)

    # Save V6 selected features JSON
    with open(V6_FEATS_JSON, "w") as f:
        json.dump({
            "version": "v6_hilal_fusion",
            "n_features": len(feat_cols),
            "dropped_kota_features": dropped_kota,
            "v6_extra_features": extra_cols,
            "feature_columns": feat_cols
        }, f, indent=2)

    # Verify fold alignment with folds_5stratified_seed42.parquet
    _fo = pd.read_parquet(os.path.join(PROCESSED_DIR, "folds_5stratified_seed42.parquet"))
    _chk = df_train[["shipment_id", "fold"]].merge(_fo[["shipment_id", "fold"]], on="shipment_id", suffixes=("", "_ref"), validate="one_to_one")
    assert len(_chk) == len(df_train) and (_chk["fold"] == _chk["fold_ref"]).all(), "Fold schema mismatch!"
    del _fo, _chk

    y_train = df_train["target_idx"].values.astype(np.int64)
    folds = df_train["fold"].values.astype(np.int64)
    ship_months = df_train["ship_month"].values

    for c in feat_cols:
        if df_train[c].dtype == "object" or str(df_train[c].dtype) in ["string", "str", "category"]:
            df_train[c] = df_train[c].astype("category")
            df_test[c] = df_test[c].astype("category")

    oof_probs = np.zeros((len(df_train), 7), dtype=np.float32)
    test_probs = np.zeros((len(df_test), 7), dtype=np.float32)

    lgb_params = {
        "objective": "multiclass",
        "num_class": 7,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 50,
        "colsample_bytree": 0.55,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "min_data_per_group": 500,
        "cat_l2": 50.0,
        "cat_smooth": 50.0,
        "max_cat_threshold": 16,
        "n_jobs": 16,
        "random_state": SEED,
        "verbose": -1,
    }

    fold_f1s = []
    for fold in range(5):
        print(f"\n--- Training LightGBM V6 Hilal-Fusion Fold {fold}/4 ---", flush=True)
        t_fold = time.time()
        tr_mask = (folds != fold)
        val_mask = (folds == fold)

        X_tr, y_tr = df_train.loc[tr_mask, feat_cols], y_train[tr_mask]
        X_val, y_val = df_train.loc[val_mask, feat_cols], y_train[val_mask]

        # Mild class weighting: cw = (n_max / n_k) ** 0.25
        cls_counts = np.bincount(y_tr, minlength=7).astype(np.float64)
        cw = (cls_counts.max() / np.maximum(cls_counts, 1.0)) ** 0.25
        sw_tr = cw[y_tr].astype(np.float32)

        model = lgb.LGBMClassifier(**lgb_params, n_estimators=2500)
        model.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=True),
                lgb.log_evaluation(100)
            ]
        )

        val_preds_prob = model.predict_proba(X_val, num_iteration=model.best_iteration_)
        oof_probs[val_mask] = val_preds_prob

        test_preds_prob = model.predict_proba(df_test[feat_cols], num_iteration=model.best_iteration_)
        test_probs += (test_preds_prob / 5.0)

        fold_raw_f1 = f1_score(y_val, val_preds_prob.argmax(axis=1), average="macro")
        fold_f1s.append(fold_raw_f1)
        print(f"Fold {fold} finished in {time.time()-t_fold:.2f}s | Best Iter: {model.best_iteration_} | Raw Macro F1: {fold_raw_f1:.5f}", flush=True)

        model_path = os.path.join(MODELS_DIR, f"lgbm_v6_fold_{fold}.txt")
        model.booster_.save_model(model_path, num_iteration=model.best_iteration_)

        del X_tr, y_tr, X_val, y_val, model
        gc.collect()

    global_logloss = float(log_loss(y_train, oof_probs))
    global_raw_f1 = float(f1_score(y_train, oof_probs.argmax(axis=1), average="macro"))

    print("\n=======================================================", flush=True)
    print(f">>> 5-Fold LightGBM V6 Global OOF LogLoss: {global_logloss:.5f} <<<", flush=True)
    print(f">>> 5-Fold LightGBM V6 Global Raw Macro F1: {global_raw_f1:.5f} <<<", flush=True)
    print(classification_report(y_train, oof_probs.argmax(axis=1), target_names=CLASSES, digits=4), flush=True)
    print("=======================================================", flush=True)

    print("\n--- Running 5-Fold Nested OOF Log-Multiplier Search ---", flush=True)
    nested_preds = np.zeros(len(y_train), dtype=np.int32)
    fold_thetas = []
    for fold in range(5):
        val_mask = (folds == fold)
        tune_mask = (folds != fold)
        p_tune, y_tune = oof_probs[tune_mask], y_train[tune_mask]
        p_val = oof_probs[val_mask]

        if len(y_tune) > 250000:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=250000, random_state=SEED + fold)
            tune_sub_idx, _ = next(sss.split(np.zeros(len(y_tune)), y_tune))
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

    low_cust_mask = np.zeros(len(df_train), dtype=bool)
    cid = df_train["customer_id"].astype(str)
    for f in range(5):
        va = (folds == f)
        cnt = cid[~va].value_counts()
        low_cust_mask[va] = cid[va].map(cnt).fillna(0).to_numpy() <= 1
    low_cust_f1 = float(f1_score(y_train[low_cust_mask], nested_preds[low_cust_mask], average="macro"))

    print(f"\n>>> 5-Fold LightGBM V6 Nested Tuned Macro F1: {nested_tuned_f1:.5f} (+{nested_tuned_f1-global_raw_f1:.5f}) <<<", flush=True)
    print(f">>> Q4 Slice Tuned F1: {q4_slice_f1:.5f} | LowCust Tuned F1: {low_cust_f1:.5f} <<<", flush=True)
    print(f"Mean Theta Multipliers: {np.round(mean_theta, 4)}", flush=True)

    np.save(os.path.join(PROCESSED_DIR, "oof_lgbm_v6.npy"), oof_probs)
    np.save(os.path.join(PROCESSED_DIR, "test_lgbm_v6.npy"), test_probs)

    results = {
        "model": "lgbm_v6",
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
    with open(os.path.join(MODELS_DIR, "config.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll LightGBM V6 artifacts saved successfully! Total time: {time.time()-start_time:.2f}s", flush=True)


if __name__ == "__main__":
    main()
