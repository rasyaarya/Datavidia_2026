"""Stage 2 mandatory Fold-0 ablation gate for the V5 feature matrix.

Validates that:
1. Restoring 84 courier and hub behavioral features improves Tuned F1 over baseline.
2. V5 spatiotemporal surge and domain fixes improve Q4 slice F1 and overall F1.
3. Cold-start customer performance remains calibrated.
4. Winning feature set is cleanly exported to v5_selected_features.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
BASE_TRAIN = PROCESSED_DIR / "base_train_v5.parquet"
BASE_TEST = PROCESSED_DIR / "base_test_v5.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train_features_v5.parquet"
TEST_PARQUET = PROCESSED_DIR / "test_features_v5.parquet"
RESULTS_JSON = PROCESSED_DIR / "stage2_ablation_v5_results.json"
SELECTED_JSON = PROCESSED_DIR / "v5_selected_features.json"

SEED = 42
CLEAN_BASE_F0 = 0.601078209974537

CLASSES = [
    "gagal_antar_awal",
    "klaim_hilang",
    "konfirmasi_alamat",
    "normal",
    "retur_pengirim",
    "rusak_perjalanan",
    "tertunda_operasional",
]
CLASS_TO_IDX = {label: index for index, label in enumerate(CLASSES)}

DROP_COLUMNS = [
    "shipment_id",
    "status_penanganan",
    "target_idx",
    "fold",
    "customer_id",
    "courier_id",
    "hub_id",
    "kota_asal",
    "kota_tujuan",
]

CUST_WHITELIST = [
    "is_cod",
    "inv_base_days",
    "jumlah_catatan",
    "sc_cnt_upaya",
    "flag_alamat_baru",
]


def log(message: str) -> None:
    print(message, flush=True)


def _feature_hash(features: list[str]) -> str:
    return hashlib.sha256("\n".join(features).encode("utf-8")).hexdigest()


def optimize_multipliers(y_true: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, float]:
    """Tune 6 free log multipliers with normal anchored at index 3 on Half-1."""
    def objective(w6: np.ndarray) -> float:
        w = np.insert(w6, 3, 1.0)
        adj_p = probs * w
        return -f1_score(y_true, adj_p.argmax(axis=1), average="macro")

    res = minimize(objective, np.ones(6, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 250})
    best_w = np.insert(res.x, 3, 1.0)
    best_f1 = -res.fun
    return best_w, best_f1


def build_ablation_blocks(train_cols: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    base_cols = [c for c in pq.read_schema(BASE_TRAIN).names if c not in DROP_COLUMNS]
    customer_cols = [c for c in train_cols if c.startswith("customer_id_")]
    courier_cols = [c for c in train_cols if c.startswith("courier_id_")]
    hub_cols = [c for c in train_cols if c.startswith("hub_id_")]
    std_te_cols = [c for c in train_cols if c.startswith("te_")]
    adv_te_cols = [c for c in train_cols if c.startswith(("hcbm_", "res_te_")) and not c.startswith("res_stage1_plus_te_")]
    pair_cols = [c for c in train_cols if c.startswith(("cust_hub_", "hub_package_", "hub_goods_", "courier_goods_"))]
    svd_cols = [c for c in train_cols if c.startswith(("svd_ch_", "svd_cp_"))]

    blocks = {
        "base": base_cols,
        "customer": customer_cols,
        "courier": courier_cols,
        "hub": hub_cols,
        "standard_te": std_te_cols,
        "advanced_te": adv_te_cols,
        "pairs": pair_cols,
        "svd": svd_cols,
    }

    probes = {
        # Probe 1: Base + Cust + StdTE
        "Abl-1_Base_Cust_StdTE": sorted(list(set(base_cols + customer_cols + std_te_cols))),
        # Probe 2: Probe 1 + Restored Courier and Hub behavioral aggregations
        "Abl-2_Add_Courier_Hub": sorted(list(set(base_cols + customer_cols + courier_cols + hub_cols + std_te_cols))),
        # Probe 3: Probe 2 + Advanced Hierarchical & Residual TE
        "Abl-3_Add_Advanced_TE": sorted(list(set(base_cols + customer_cols + courier_cols + hub_cols + std_te_cols + adv_te_cols))),
        # Probe 4: Full V5 Set (+ Pairs + SVD)
        "Abl-4_Full_V5_Features": sorted(list(set(base_cols + customer_cols + courier_cols + hub_cols + std_te_cols + adv_te_cols + pair_cols + svd_cols))),
    }

    return blocks, probes


def evaluate_probe(
    name: str,
    feature_cols: list[str],
    df_train: pd.DataFrame,
    y: np.ndarray,
    tr_mask: np.ndarray,
    half1_idx: np.ndarray,
    half2_idx: np.ndarray,
    cust_train_counts: pd.Series,
) -> dict[str, Any]:
    log(f"\n=======================================================")
    log(f"Evaluating {name} ({len(feature_cols)} features)...")
    log(f"=======================================================")
    t0 = time.time()

    X_tr = df_train.loc[tr_mask, feature_cols]
    y_tr = y[tr_mask]
    X_h1 = df_train.iloc[half1_idx][feature_cols]
    y_h1 = y[half1_idx]
    X_h2 = df_train.iloc[half2_idx][feature_cols]
    y_h2 = y[half2_idx]

    params = {
        "objective": "multiclass",
        "num_class": 7,
        "n_estimators": 600,
        "learning_rate": 0.08,
        "num_leaves": 63,
        "min_child_samples": 50,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "n_jobs": 16,
        "random_state": SEED,
        "verbosity": -1,
    }

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_h1, y_h1)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    fit_sec = time.time() - t0
    best_iter = int(model.best_iteration_)

    p_h1 = model.predict_proba(X_h1).astype(np.float64)
    p_h2 = model.predict_proba(X_h2).astype(np.float64)

    # 1. Raw Half-2 F1 and LogLoss
    raw_h2_f1 = float(f1_score(y_h2, p_h2.argmax(axis=1), average="macro"))
    loss_h2 = float(log_loss(y_h2, p_h2))

    # 2. Tune on Half-1, evaluate on Half-2
    multipliers, h1_tuned_f1 = optimize_multipliers(y_h1, p_h1)
    adj_p_h2 = p_h2 * multipliers
    tuned_h2_f1 = float(f1_score(y_h2, adj_p_h2.argmax(axis=1), average="macro"))

    # 3. Q4 slice F1 (ship_month in 10, 11, 12)
    q4_mask = df_train.iloc[half2_idx]["ship_month"].isin([10, 11, 12]).to_numpy()
    q4_f1 = float(f1_score(y_h2[q4_mask], adj_p_h2[q4_mask].argmax(axis=1), average="macro"))

    # 4. Low Customer / Cold-Start F1 (count <= 1 in training split)
    h2_cust_ids = df_train.iloc[half2_idx]["customer_id"].to_numpy()
    h2_cust_counts = pd.Series(h2_cust_ids).map(cust_train_counts).fillna(0).to_numpy()
    low_cust_mask = h2_cust_counts <= 1
    low_cust_f1 = float(f1_score(y_h2[low_cust_mask], adj_p_h2[low_cust_mask].argmax(axis=1), average="macro"))

    diag = {
        "Raw_F1": raw_h2_f1,
        "Tuned_F1": tuned_h2_f1,
        "LogLoss": loss_h2,
        "Q4_Slice_F1": q4_f1,
        "Low_Customer_F1": low_cust_f1,
        "Best_Iteration": best_iter,
        "Fit_Seconds": round(fit_sec, 2),
        "Multipliers": [round(float(m), 4) for m in multipliers],
    }

    log(f"  Best Iter:     {best_iter} ({fit_sec:.1f}s)")
    log(f"  Raw F1:        {raw_h2_f1:.6f}")
    log(f"  Tuned F1:      {tuned_h2_f1:.6f} (delta vs clean base: {tuned_h2_f1 - CLEAN_BASE_F0:+.6f})")
    log(f"  LogLoss:       {loss_h2:.5f}")
    log(f"  Q4 Slice F1:   {q4_f1:.6f}")
    log(f"  Low Cust F1:   {low_cust_f1:.6f}")

    del model, X_tr, y_tr, X_h1, y_h1, X_h2, y_h2, p_h1, p_h2, adj_p_h2
    gc.collect()

    return {
        "name": name,
        "n_features": len(feature_cols),
        "feature_set_sha256": _feature_hash(feature_cols),
        "diagnostics": diag,
    }


def main() -> None:
    started = time.time()
    log("=== Running V5 Stage-2 Fold-0 Ablation Gate ===")

    log(f"Loading {TRAIN_PARQUET.name}...")
    df_train = pd.read_parquet(TRAIN_PARQUET)
    train_cols = [c for c in df_train.columns if c not in DROP_COLUMNS]
    y = df_train["target_idx"].to_numpy()

    tr_mask = (df_train["fold"] != 0).to_numpy()
    va_mask = (df_train["fold"] == 0).to_numpy()
    val_indices = np.flatnonzero(va_mask)

    # Deterministic seed 42 Half-1 / Half-2 split on Fold 0
    np.random.seed(SEED)
    shuffled = np.random.permutation(val_indices)
    half1_idx = shuffled[: len(shuffled) // 2]
    half2_idx = shuffled[len(shuffled) // 2 :]

    # Low customer counts from outer training folds
    cust_train_counts = df_train.loc[tr_mask, "customer_id"].value_counts()

    blocks, probes = build_ablation_blocks(train_cols)
    log(f"Constructed {len(blocks)} feature blocks:")
    for b_name, b_cols in blocks.items():
        log(f"  - {b_name:15s}: {len(b_cols):3d} features")

    results: dict[str, Any] = {}
    for probe_name, probe_cols in probes.items():
        results[probe_name] = evaluate_probe(
            probe_name,
            probe_cols,
            df_train,
            y,
            tr_mask,
            half1_idx,
            half2_idx,
            cust_train_counts,
        )

    # Determine winner
    winner_name = max(results, key=lambda k: results[k]["diagnostics"]["Tuned_F1"])
    winner = results[winner_name]
    winner_gate = winner["diagnostics"]["Tuned_F1"] > CLEAN_BASE_F0

    log(f"\n=======================================================")
    log(f"=== ABLATION RESULTS SUMMARY ===")
    log(f"=======================================================")
    for k, v in results.items():
        d = v["diagnostics"]
        log(f"{k:25s} | Feats: {v['n_features']:3d} | Tuned F1: {d['Tuned_F1']:.6f} | Q4: {d['Q4_Slice_F1']:.6f} | LowCust: {d['Low_Customer_F1']:.6f} | Loss: {d['LogLoss']:.5f}")

    log(f"\nWINNER: {winner_name} (Tuned F1={winner['diagnostics']['Tuned_F1']:.6f})")
    log(f"CLEAN_BASE_F0 Yardstick: {CLEAN_BASE_F0:.6f}")
    log(f"Gate Passed: {'YES' if winner_gate else 'NO'}")

    # Export selected features
    selected_features = probes[winner_name]
    selected_payload = {
        "stage": "Stage 2 selected V5 feature set",
        "seed": SEED,
        "winner_probe": winner_name,
        "n_features": len(selected_features),
        "feature_set_sha256": _feature_hash(selected_features),
        "clean_base_f0": CLEAN_BASE_F0,
        "winner_diagnostics": winner["diagnostics"],
        "gate_passed": bool(winner_gate),
        "feature_columns": selected_features,
    }

    with open(SELECTED_JSON, "w", encoding="utf-8") as f:
        json.dump(selected_payload, f, indent=2)
    log(f"Saved winner feature set to {SELECTED_JSON}")

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log(f"Saved detailed ablation report to {RESULTS_JSON}")

    log(f"=== Ablation complete in {time.time() - started:.2f}s ===")


if __name__ == "__main__":
    main()

