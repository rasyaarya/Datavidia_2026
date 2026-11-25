"""Stage 0: adversarial shift audit and clean-room Fold 0 baselines.

Run 0A uses the original V2 feature matrix. Run 0B removes the specified
customer poison aggregations and conditionally removes customer_id_count.
Threshold multipliers are tuned on validation Half-1 and evaluated on Half-2.
"""

import gc
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


PROCESSED_DIR = "/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed"
TRAIN_PARQUET = os.path.join(PROCESSED_DIR, "train_features.parquet")
TEST_PARQUET = os.path.join(PROCESSED_DIR, "test_features.parquet")
OUT_WEIGHTS = os.path.join(PROCESSED_DIR, "adv_weights_train.npy")
OUT_JSON = os.path.join(PROCESSED_DIR, "stage0_results.json")

SEED = 42
CLASSES = [
    "gagal_antar_awal",
    "klaim_hilang",
    "konfirmasi_alamat",
    "normal",
    "retur_pengirim",
    "rusak_perjalanan",
    "tertunda_operasional",
]
CLASS_INDICES = np.arange(len(CLASSES), dtype=np.int64)
ANCHOR_CLASS_INDEX = 3
MULTIPLIER_BOUNDS = (-0.8, 0.8)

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
POISON_CUSTOMER_COLUMNS = [
    "customer_id_mean_inv_has_klaim",
    "customer_id_diff_inv_has_klaim",
    "customer_id_mean_inv_klaim_amt",
    "customer_id_diff_inv_klaim_amt",
    "customer_id_mean_declared_value",
    "customer_id_diff_declared_value",
    "customer_id_mean_distance_km",
    "customer_id_diff_distance_km",
    "customer_id_mean_sc_avg_qual",
    "customer_id_diff_sc_avg_qual",
    "customer_id_mean_weight_kg",
    "customer_id_diff_weight_kg",
]
WHITELISTED_CUSTOMER_AGGREGATIONS = [
    "customer_id_mean_jumlah_catatan",
    "customer_id_diff_jumlah_catatan",
    "customer_id_mean_flag_alamat_baru",
    "customer_id_diff_flag_alamat_baru",
    "customer_id_mean_sc_cnt_upaya",
    "customer_id_diff_sc_cnt_upaya",
    "customer_id_mean_is_cod",
    "customer_id_diff_is_cod",
    "customer_id_mean_inv_base_days",
    "customer_id_diff_inv_base_days",
]

ADVERSARIAL_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "n_jobs": -1,
}
BASELINE_PARAMS = {
    "objective": "multiclass",
    "num_class": 7,
    "learning_rate": 0.06,
    "num_leaves": 63,
    "min_child_samples": 50,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "n_estimators": 800,
    "random_state": SEED,
    "n_jobs": -1,
}


def _log(message):
    print(message, flush=True)


def _is_model_dtype(dtype):
    return pd.api.types.is_numeric_dtype(dtype) or isinstance(
        dtype, pd.CategoricalDtype
    )


def get_feature_columns(df):
    """Return numeric/categorical model features and reject unexpected types."""
    columns = [column for column in df.columns if column not in DROP_COLUMNS]
    invalid = [column for column in columns if not _is_model_dtype(df[column].dtype)]
    if invalid:
        raise TypeError(f"Non-numeric/non-categorical feature columns: {invalid}")
    return columns


def get_adversarial_feature_columns(df):
    """Adversarial features also exclude every target-encoding column."""
    return [
        column
        for column in get_feature_columns(df)
        if not column.startswith("te_")
    ]


def align_categorical_categories(left, right, columns):
    """Give train/test categorical columns identical category vocabularies."""
    for column in columns:
        if not isinstance(left[column].dtype, pd.CategoricalDtype):
            raise TypeError(f"Expected categorical dtype for {column}")
        if not isinstance(right[column].dtype, pd.CategoricalDtype):
            raise TypeError(f"Expected categorical dtype for {column}")
        categories = left[column].cat.categories.union(
            right[column].cat.categories, sort=False
        )
        left[column] = left[column].cat.set_categories(categories)
        right[column] = right[column].cat.set_categories(categories)


def univariate_roc_auc(series, labels):
    """Compute a univariate AUC, median-imputing missing numeric values."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes, _ = pd.factorize(series, sort=True)
        values = codes.astype(np.float64)
    else:
        values = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )

    finite = np.isfinite(values)
    if finite.sum() == 0 or np.unique(labels[finite]).size < 2:
        return None
    if np.unique(values[finite]).size < 2:
        return None

    if not finite.all():
        values = values.copy()
        values[~finite] = np.median(values[finite])
    return float(roc_auc_score(labels, values))


def _macro_f1(labels, log_probabilities, theta=None):
    scores = log_probabilities if theta is None else log_probabilities + theta
    predictions = np.argmax(scores, axis=1)
    return float(
        f1_score(
            labels,
            predictions,
            labels=CLASS_INDICES,
            average="macro",
            zero_division=0,
        )
    )


def optimize_log_multipliers(labels, probabilities):
    """Tune six bounded log-multipliers while anchoring normal at zero."""
    free_classes = [index for index in CLASS_INDICES if index != ANCHOR_CLASS_INDEX]
    log_probabilities = np.log(probabilities + 1e-7)

    def expand(free_theta):
        theta = np.zeros(len(CLASSES), dtype=np.float64)
        theta[free_classes] = free_theta
        theta[ANCHOR_CLASS_INDEX] = 0.0
        return theta

    def objective(free_theta):
        return -_macro_f1(labels, log_probabilities, expand(free_theta))

    initial_theta = np.zeros(len(CLASSES), dtype=np.float64)
    initial_score = _macro_f1(labels, log_probabilities, initial_theta)
    result = minimize(
        objective,
        x0=np.zeros(len(free_classes), dtype=np.float64),
        method="Powell",
        bounds=[MULTIPLIER_BOUNDS] * len(free_classes),
        options={"xtol": 1e-4, "ftol": 1e-6, "maxiter": 200, "maxfev": 5000},
    )

    candidate_theta = initial_theta.copy()
    candidate_score = initial_score
    if np.all(np.isfinite(result.x)):
        powell_theta = expand(np.clip(result.x, *MULTIPLIER_BOUNDS))
        powell_score = _macro_f1(labels, log_probabilities, powell_theta)
        if powell_score > candidate_score:
            candidate_theta = powell_theta
            candidate_score = powell_score

    # Powell can stop early on a piecewise-constant F1 objective. A bounded
    # deterministic coordinate pass polishes the result without using Half-2.
    grid = np.linspace(*MULTIPLIER_BOUNDS, 33)
    coordinate_evaluations = 0
    for _ in range(3):
        improved = False
        for class_index in free_classes:
            best_value = candidate_theta[class_index]
            for value in grid:
                trial_theta = candidate_theta.copy()
                trial_theta[class_index] = value
                trial_score = _macro_f1(labels, log_probabilities, trial_theta)
                coordinate_evaluations += 1
                if trial_score > candidate_score:
                    candidate_score = trial_score
                    best_value = value
                    improved = True
            candidate_theta[class_index] = best_value
        if not improved:
            break

    candidate_theta = expand(candidate_theta[free_classes])
    info = {
        "method": "Powell + bounded coordinate ascent",
        "free_class_indices": [int(index) for index in free_classes],
        "anchored_class_index": ANCHOR_CLASS_INDEX,
        "bounds": list(MULTIPLIER_BOUNDS),
        "powell_success": bool(result.success),
        "powell_message": str(result.message),
        "powell_nfev": int(result.nfev),
        "coordinate_evaluations": coordinate_evaluations,
        "half1_raw_macro_f1": initial_score,
        "half1_tuned_macro_f1": float(candidate_score),
    }
    return candidate_theta, info


def run_adversarial_validation(train_df, test_df):
    """Run 3-fold adversarial CV and return normalized train density weights."""
    started = time.time()
    feature_columns = get_adversarial_feature_columns(train_df)
    missing_test = [column for column in feature_columns if column not in test_df]
    if missing_test:
        raise ValueError(f"Test data lacks adversarial features: {missing_test}")

    _log(
        f"Adversarial features: {len(feature_columns)} | "
        f"train={len(train_df):,} | test={len(test_df):,}"
    )
    train_features = train_df.loc[:, feature_columns].copy()
    test_features = test_df.loc[:, feature_columns].copy()
    categorical_columns = [
        column
        for column in feature_columns
        if isinstance(train_features[column].dtype, pd.CategoricalDtype)
    ]
    align_categorical_categories(
        train_features, test_features, categorical_columns
    )
    features = pd.concat([train_features, test_features], ignore_index=True)
    del train_features, test_features
    gc.collect()

    labels = np.concatenate(
        [
            np.zeros(len(train_df), dtype=np.int8),
            np.ones(len(test_df), dtype=np.int8),
        ]
    )
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof_probability = np.zeros(len(features), dtype=np.float32)
    gain_importance = np.zeros(len(feature_columns), dtype=np.float64)
    fold_aucs = []

    for fold, (fit_indices, valid_indices) in enumerate(
        splitter.split(features, labels), start=1
    ):
        fold_started = time.time()
        _log(f"Adversarial fold {fold}/3: fitting 200 trees...")
        model = lgb.LGBMClassifier(**ADVERSARIAL_PARAMS)
        model.fit(features.iloc[fit_indices], labels[fit_indices])
        oof_probability[valid_indices] = model.predict_proba(
            features.iloc[valid_indices]
        )[:, 1]
        gain_importance += model.booster_.feature_importance(
            importance_type="gain"
        )
        fold_auc = float(roc_auc_score(labels[valid_indices], oof_probability[valid_indices]))
        fold_aucs.append(fold_auc)
        _log(
            f"Adversarial fold {fold}/3: AUC={fold_auc:.6f} | "
            f"elapsed={time.time() - fold_started:.2f}s"
        )
        del model
        gc.collect()

    global_auc = float(roc_auc_score(labels, oof_probability))
    ranked_indices = sorted(
        range(len(feature_columns)),
        key=lambda index: (-gain_importance[index], feature_columns[index]),
    )
    top20_indices = ranked_indices[:20]
    total_gain = float(gain_importance.sum())
    top20 = []
    univariate_aucs = {}
    for rank, index in enumerate(top20_indices, start=1):
        feature = feature_columns[index]
        auc = univariate_roc_auc(features[feature], labels)
        univariate_aucs[feature] = auc
        top20.append(
            {
                "rank": rank,
                "feature": feature,
                "gain": float(gain_importance[index]),
                "gain_share": (
                    float(gain_importance[index] / total_gain)
                    if total_gain > 0
                    else None
                ),
                "univariate_adv_auc": auc,
            }
        )

    if "customer_id_count" not in univariate_aucs:
        univariate_aucs["customer_id_count"] = univariate_roc_auc(
            features["customer_id_count"], labels
        )

    _log("\nTop-20 adversarial features by total gain:")
    _log(f"{'Rank':>4}  {'Feature':<45}  {'Gain':>14}  {'Univariate AUC':>15}")
    for item in top20:
        auc_text = (
            f"{item['univariate_adv_auc']:.6f}"
            if item["univariate_adv_auc"] is not None
            else "NA"
        )
        _log(
            f"{item['rank']:>4}  {item['feature']:<45}  "
            f"{item['gain']:>14.2f}  {auc_text:>15}"
        )
    _log(f"Global adversarial ROC-AUC: {global_auc:.6f}")

    train_probability = oof_probability[: len(train_df)].astype(np.float64)
    clipped_probability = np.clip(train_probability, 1e-6, 1.0 - 1e-6)
    prior_ratio = len(train_df) / len(test_df)
    raw_weights = (
        clipped_probability
        / (1.0 - clipped_probability)
        * prior_ratio
    )
    clipped_weights = np.clip(raw_weights, 0.3, 3.0)
    normalized_weights = clipped_weights / clipped_weights.mean()
    weights = normalized_weights.astype(np.float32)

    summary = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_columns)),
        "n_categorical_features": int(len(categorical_columns)),
        "cv": "3-fold StratifiedKFold",
        "seed": SEED,
        "params": ADVERSARIAL_PARAMS,
        "global_roc_auc": global_auc,
        "fold_roc_aucs": fold_aucs,
        "train_oof_probability": {
            "min": float(train_probability.min()),
            "max": float(train_probability.max()),
            "mean": float(train_probability.mean()),
        },
        "top20_features": top20,
        "customer_id_count_univariate_adv_auc": univariate_aucs[
            "customer_id_count"
        ],
        "density_ratio": {
            "prior_ratio_train_over_test": float(prior_ratio),
            "probability_clip": [1e-6, 1.0 - 1e-6],
            "weight_clip_before_normalization": [0.3, 3.0],
            "fraction_clipped_before_normalization": float(
                np.mean((raw_weights < 0.3) | (raw_weights > 3.0))
            ),
            "mean_before_normalization": float(clipped_weights.mean()),
            "normalized_float32_mean": float(weights.mean()),
            "normalized_float32_std": float(weights.std()),
            "normalized_float32_min": float(weights.min()),
            "normalized_float32_max": float(weights.max()),
        },
        "elapsed_seconds": float(time.time() - started),
    }
    del features, labels, oof_probability
    gc.collect()
    return summary, univariate_aucs, weights


def _aligned_multiclass_probabilities(model, features):
    raw_probabilities = model.predict_proba(features)
    probabilities = np.zeros((len(features), len(CLASSES)), dtype=np.float64)
    for column, class_index in enumerate(model.classes_):
        class_index = int(class_index)
        if class_index < 0 or class_index >= len(CLASSES):
            raise ValueError(f"Unexpected model class index: {class_index}")
        probabilities[:, class_index] = raw_probabilities[:, column]
    return probabilities


def evaluate_fold0_run(train_df, feature_columns, run_name):
    """Train one baseline and compute the five Half-2 diagnostic metrics."""
    started = time.time()
    folds = train_df["fold"].to_numpy()
    labels = train_df["target_idx"].to_numpy(dtype=np.int64)
    train_mask = folds != 0
    valid_mask = folds == 0
    if not train_mask.any() or not valid_mask.any():
        raise ValueError("Fold 0 and non-Fold-0 training rows must both exist")

    train_features = train_df.loc[train_mask, feature_columns]
    valid_features = train_df.loc[valid_mask, feature_columns]
    train_labels = labels[train_mask]
    valid_labels = labels[valid_mask]

    validation_indices = np.arange(len(valid_labels), dtype=np.int64)
    half1_indices, half2_indices = train_test_split(
        validation_indices,
        test_size=0.5,
        stratify=valid_labels,
        random_state=SEED,
    )
    half1_features = valid_features.iloc[half1_indices]
    half1_labels = valid_labels[half1_indices]

    _log(
        f"\n{run_name}: features={len(feature_columns)} | "
        f"train_rows={len(train_features):,} | fold0_rows={len(valid_features):,}"
    )
    _log(
        f"{run_name}: fitting up to 800 trees with early stopping(40) "
        f"on Half-1 only..."
    )
    model = lgb.LGBMClassifier(**BASELINE_PARAMS)
    model.fit(
        train_features,
        train_labels,
        eval_set=[(half1_features, half1_labels)],
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
    )
    del half1_features
    probabilities = _aligned_multiclass_probabilities(model, valid_features)
    best_iteration = int(model.best_iteration_)
    _log(f"{run_name}: best_iteration={best_iteration}")
    del model, train_features, valid_features
    gc.collect()

    half2_labels = valid_labels[half2_indices]
    half1_probabilities = probabilities[half1_indices]
    half2_probabilities = probabilities[half2_indices]

    theta, tuning_info = optimize_log_multipliers(
        half1_labels, half1_probabilities
    )
    half2_log_probabilities = np.log(half2_probabilities + 1e-7)
    raw_predictions = np.argmax(half2_probabilities, axis=1)
    tuned_predictions = np.argmax(
        half2_log_probabilities + theta, axis=1
    )

    log_loss_value = float(
        log_loss(half2_labels, half2_probabilities, labels=CLASS_INDICES)
    )
    raw_f1 = float(
        f1_score(
            half2_labels,
            raw_predictions,
            labels=CLASS_INDICES,
            average="macro",
            zero_division=0,
        )
    )
    tuned_f1 = _macro_f1(half2_labels, half2_log_probabilities, theta)
    per_class_f1 = f1_score(
        half2_labels,
        tuned_predictions,
        labels=CLASS_INDICES,
        average=None,
        zero_division=0,
    )

    fold0_frame = train_df.loc[valid_mask]
    half2_frame = fold0_frame.iloc[half2_indices]
    q4_mask = half2_frame["ship_month"].to_numpy() >= 10
    q4_f1 = float(
        f1_score(
            half2_labels[q4_mask],
            tuned_predictions[q4_mask],
            labels=CLASS_INDICES,
            average="macro",
            zero_division=0,
        )
    )

    train_customer_counts = (
        train_df.loc[train_mask, "customer_id"]
        .astype("object")
        .value_counts(dropna=False)
    )
    half2_customer_counts = (
        half2_frame["customer_id"]
        .astype("object")
        .map(train_customer_counts)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    low_customer_mask = half2_customer_counts <= 1
    low_customer_f1 = float(
        f1_score(
            half2_labels[low_customer_mask],
            tuned_predictions[low_customer_mask],
            labels=CLASS_INDICES,
            average="macro",
            zero_division=0,
        )
    )

    diagnostics = {
        "LogLoss": log_loss_value,
        "Raw_F1": raw_f1,
        "Tuned_F1": tuned_f1,
        "Q4_Slice_F1": q4_f1,
        "LowCust_F1": low_customer_f1,
    }
    class_support = np.bincount(
        half2_labels, minlength=len(CLASSES)
    ).astype(np.int64)
    prediction_counts = np.bincount(
        tuned_predictions, minlength=len(CLASSES)
    ).astype(np.int64)
    summary = {
        "run_name": run_name,
        "n_features": int(len(feature_columns)),
        "train_rows": int(len(train_labels)),
        "fold0_rows": int(len(valid_labels)),
        "best_iteration": best_iteration,
        "early_stopping_rounds": 40,
        "early_stopping_scope": "Fold 0 validation Half-1 only",
        "early_stopping_rows": int(len(half1_indices)),
        "half1_rows": int(len(half1_indices)),
        "half2_rows": int(len(half2_indices)),
        "q4_half2_rows": int(q4_mask.sum()),
        "low_customer_half2_rows": int(low_customer_mask.sum()),
        "log_multipliers": [float(value) for value in theta],
        "tuning": tuning_info,
        "macro_f1_labels": "all seven classes; absent classes score zero",
        "diagnostics": diagnostics,
        "per_class_f1_half2": {
            class_name: float(per_class_f1[index])
            for index, class_name in enumerate(CLASSES)
        },
        "half2_class_support": {
            class_name: int(class_support[index])
            for index, class_name in enumerate(CLASSES)
        },
        "half2_tuned_prediction_counts": {
            class_name: int(prediction_counts[index])
            for index, class_name in enumerate(CLASSES)
        },
        "elapsed_seconds": float(time.time() - started),
    }

    _log(f"\n{run_name} | 5-number diagnostic block (Half-2)")
    _log(f"  LogLoss       : {log_loss_value:.8f}")
    _log(f"  Raw_F1        : {raw_f1:.8f}")
    _log(f"  Tuned_F1      : {tuned_f1:.8f}")
    _log(f"  Q4_Slice_F1   : {q4_f1:.8f}  (n={int(q4_mask.sum()):,})")
    _log(
        f"  LowCust_F1    : {low_customer_f1:.8f}  "
        f"(n={int(low_customer_mask.sum()):,})"
    )
    _log(f"  theta         : {np.round(theta, 6).tolist()}")
    _log(f"{run_name} | per-class tuned F1 on Half-2")
    for index, class_name in enumerate(CLASSES):
        _log(
            f"  {class_name:<22} F1={per_class_f1[index]:.8f}  "
            f"support={int(class_support[index]):,}"
        )
    _log(f"{run_name}: elapsed={time.time() - started:.2f}s")
    return summary


def _atomic_save_weights(weights):
    temporary_path = OUT_WEIGHTS + ".tmp.npy"
    np.save(temporary_path, weights)
    os.replace(temporary_path, OUT_WEIGHTS)


def _atomic_save_json(payload):
    temporary_path = OUT_JSON + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary_path, OUT_JSON)


def main():
    started = time.time()
    np.random.seed(SEED)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for path in (TRAIN_PARQUET, TEST_PARQUET):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    _log("Loading train_features.parquet and test_features.parquet...")
    load_started = time.time()
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    _log(
        f"Loaded train={train_df.shape} and test={test_df.shape} "
        f"in {time.time() - load_started:.2f}s"
    )
    required_train = set(DROP_COLUMNS) | {"ship_month"}
    missing_train = sorted(required_train - set(train_df.columns))
    if missing_train:
        raise ValueError(f"Train data lacks required columns: {missing_train}")
    if not np.all(np.isin(train_df["target_idx"].unique(), CLASS_INDICES)):
        raise ValueError("target_idx contains values outside the seven classes")

    adversarial_summary, adversarial_aucs, weights = run_adversarial_validation(
        train_df, test_df
    )
    _atomic_save_weights(weights)
    _log(f"Saved adversarial train weights to {OUT_WEIGHTS}")
    del test_df
    gc.collect()

    original_features = get_feature_columns(train_df)
    missing_poison = [
        column for column in POISON_CUSTOMER_COLUMNS if column not in original_features
    ]
    if missing_poison:
        raise ValueError(f"Missing specified poison columns: {missing_poison}")

    customer_count_auc = adversarial_aucs.get("customer_id_count")
    drop_customer_count = (
        customer_count_auc is not None and customer_count_auc > 0.65
    )
    clean_features = [
        column
        for column in original_features
        if column not in POISON_CUSTOMER_COLUMNS
        and not (drop_customer_count and column == "customer_id_count")
    ]
    retained_whitelist = [
        column for column in WHITELISTED_CUSTOMER_AGGREGATIONS if column in clean_features
    ]
    if len(retained_whitelist) != len(WHITELISTED_CUSTOMER_AGGREGATIONS):
        raise ValueError("Run 0B must retain all five whitelisted customer aggregations")
    if any(column.startswith("te_customer_id_") for column in original_features) and not any(
        column.startswith("te_customer_id_") for column in clean_features
    ):
        raise ValueError("Run 0B must retain te_customer_id_* features")

    _log(
        f"Run 0B drops {len(original_features) - len(clean_features)} columns: "
        f"12 poison columns"
        f"{' + customer_id_count' if drop_customer_count else ''} "
        f"(customer_id_count AUC={customer_count_auc})"
    )

    run_0a = evaluate_fold0_run(train_df, original_features, "Run 0A")
    run_0b = evaluate_fold0_run(train_df, clean_features, "Run 0B")
    run_0b["dropped_from_run_0A"] = [
        column for column in original_features if column not in clean_features
    ]
    run_0b["retained_whitelisted_customer_aggregations"] = retained_whitelist
    run_0b["yardstick_name"] = "CLEAN_BASE_F0"

    results = {
        "stage": "Stage 0 Clean-Room Baseline & Adversarial Shift Audit",
        "seed": SEED,
        "classes": CLASSES,
        "source_files": {
            "train": TRAIN_PARQUET,
            "test": TEST_PARQUET,
        },
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "standard_drop_columns": DROP_COLUMNS,
        "adversarial_validation": adversarial_summary,
        "weights_output": {
            "path": OUT_WEIGHTS,
            "shape": [int(weights.size)],
            "dtype": str(weights.dtype),
        },
        "run_0B_customer_id_count": {
            "univariate_adv_auc": customer_count_auc,
            "drop_threshold_gt": 0.65,
            "dropped": bool(drop_customer_count),
        },
        "runs": {
            "Run 0A": run_0a,
            "Run 0B": run_0b,
        },
        "CLEAN_BASE_F0": run_0b["diagnostics"],
        "total_elapsed_seconds": float(time.time() - started),
    }
    _atomic_save_json(results)
    _log(f"\nSaved Stage 0 summary to {OUT_JSON}")
    _log(
        f"Stage 0 finished in {time.time() - started:.2f}s "
        f"({(time.time() - started) / 60:.2f} min)"
    )


if __name__ == "__main__":
    main()
