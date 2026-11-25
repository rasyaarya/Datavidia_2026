"""Stage 2 mandatory Fold-0 ablation gate for the V4 feature matrix.

The evaluation protocol is identical to Stage 0: outer training rows use
fold != 0, Fold 0 is split honestly into Half-1/Half-2 with seed 42, early
stopping and multiplier tuning use Half-1 only, and all five diagnostics are
computed on Half-2 only.

Abl-1 follows the Stage-2 specification exactly: raw base_train_v4 columns,
the 20 clean customer aggregations, and the 54 standard target-encoding
columns. Subsequent probes add hierarchical CBM TE, sparse ridge residual TE,
and pair/SVD blocks. Target-derived columns are rebuilt with inner OOF fits
that exclude Fold-0 labels, so no validation label enters a training feature.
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from exp0_audit_and_baseline import (
    ADVERSARIAL_PARAMS,
    ANCHOR_CLASS_INDEX,
    BASELINE_PARAMS,
    CLASSES,
    CLASS_INDICES,
    DROP_COLUMNS,
    MULTIPLIER_BOUNDS,
    SEED,
    _aligned_multiclass_probabilities,
    _is_model_dtype,
    optimize_log_multipliers,
)
from build_te_v4 import (
    ENTITY_COLUMNS,
    ENTITY_PENALTIES,
    LGBM_PARAMS as STAGE1_PARAMS,
    STAGE1_DROP,
    apply_smoothing,
    build_groupings,
    build_sparse_design,
    encode_target,
    entity_effects,
    grouped_stats,
    hierarchical_te_for_rows,
    solve_ridge_system,
)
from features_v4 import (
    CUST_WHITELIST,
    STANDARD_TE_COLUMNS,
    assert_customer_aggregation_whitelist,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
BASE_TRAIN = PROCESSED_DIR / "base_train_v4.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train_features_v4.parquet"
TEST_PARQUET = PROCESSED_DIR / "test_features_v4.parquet"
BASE_TEST = PROCESSED_DIR / "base_test_v4.parquet"
V2_TRAIN = PROCESSED_DIR / "train_features.parquet"
ADV_WEIGHTS = PROCESSED_DIR / "adv_weights_train.npy"
STAGE1_OOF = PROCESSED_DIR / "oof_stage1_noid.npy"
RESULTS_JSON = PROCESSED_DIR / "stage2_ablation_results.json"
SELECTED_JSON = PROCESSED_DIR / "v4_selected_features.json"
FOLD0_TE_CACHE = PROCESSED_DIR / "fold0_safe_te_v4.parquet"
FOLD0_TE_METADATA = PROCESSED_DIR / "fold0_safe_te_v4.json"
FOLD0_CHECKPOINT_DIR = PROCESSED_DIR / "checkpoints_stage2_fold0"

CLEAN_BASE_F0 = 0.601078209974537
ABL5_MAX_TUNED_DROP = 0.001
ABL6_MIN_TUNED_GAIN = 0.001
EARLY_STOPPING_ROUNDS = 40
EVALUATION_SPEC_VERSION = "stage2-fold0-v3"
FOLD0_TE_VERSION = "fold0-inner-oof-v1"
STANDARD_TE_CONFIG = (
    ("customer_id", 1.5),
    ("courier_id", 10.0),
    ("hub_id", 20.0),
    ("package_id", 50.0),
    ("kota_asal", 50.0),
    ("kota_tujuan", 50.0),
)
TARGET_DERIVED_PREFIXES = ("te_", "hcbm_", "res_")

CUSTOMER_FEATURES = [
    f"customer_id_{aggregation}_{column}"
    for column in CUST_WHITELIST
    for aggregation in ("mean", "std", "diff", "z")
]
PAIR_PREFIXES = ("cust_hub_", "hub_package_", "hub_goods_", "courier_goods_")
SVD_PREFIXES = ("svd_ch_", "svd_cp_")


def log(message: str) -> None:
    print(message, flush=True)


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def _feature_hash(feature_columns: list[str]) -> str:
    payload = "\n".join(feature_columns).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _columns_with_prefix(columns: list[str], prefixes: tuple[str, ...]) -> list[str]:
    return [column for column in columns if column.startswith(prefixes)]


def build_feature_blocks(train_columns: list[str]) -> dict[str, list[str]]:
    """Build deterministic ablation blocks and reject schema drift."""
    base_schema = pq.read_schema(BASE_TRAIN).names
    base_features = [column for column in base_schema if column not in DROP_COLUMNS]
    customer_features = list(CUSTOMER_FEATURES)
    standard_te = list(STANDARD_TE_COLUMNS)
    hcbm = _columns_with_prefix(train_columns, ("hcbm_",))
    residual_te = [
        column
        for column in train_columns
        if column.startswith("res_te_")
        and not column.startswith("res_stage1_plus_te_")
    ]
    pairs = _columns_with_prefix(train_columns, PAIR_PREFIXES)
    svd = _columns_with_prefix(train_columns, SVD_PREFIXES)

    expected_sizes = {
        "base": 207,
        "customer": 20,
        "standard_te": 54,
        "hcbm": 63,
        "residual_te": 29,
        "pairs": 17,
        "svd": 26,
    }
    blocks = {
        "base": base_features,
        "customer": customer_features,
        "standard_te": standard_te,
        "hcbm": hcbm,
        "residual_te": residual_te,
        "pairs": pairs,
        "svd": svd,
    }
    for name, expected in expected_sizes.items():
        if len(blocks[name]) != expected:
            raise AssertionError(
                f"{name}: expected {expected} columns, got {len(blocks[name])}"
            )

    combined = [
        column
        for name in (
            "base",
            "customer",
            "standard_te",
            "hcbm",
            "residual_te",
            "pairs",
            "svd",
        )
        for column in blocks[name]
    ]
    if len(combined) != len(set(combined)):
        raise AssertionError("Ablation feature blocks overlap")
    missing = sorted(set(combined) - set(train_columns))
    if missing:
        raise AssertionError(f"Train matrix lacks ablation columns: {missing}")
    if set(combined) & set(DROP_COLUMNS):
        raise AssertionError("Ablation features contain excluded metadata/ID columns")

    ablations = {
        "Abl-1": [
            *blocks["base"],
            *blocks["customer"],
            *blocks["standard_te"],
        ],
        "Abl-2": [
            *blocks["base"],
            *blocks["customer"],
            *blocks["standard_te"],
            *blocks["hcbm"],
        ],
        "Abl-3": [
            *blocks["base"],
            *blocks["customer"],
            *blocks["standard_te"],
            *blocks["hcbm"],
            *blocks["residual_te"],
        ],
        "Abl-4": combined,
    }
    return {"blocks": blocks, "ablations": ablations}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    paths = (BASE_TRAIN, BASE_TEST, TRAIN_PARQUET, V2_TRAIN, ADV_WEIGHTS, STAGE1_OOF)
    payload = {str(path): _sha256_file(path) for path in paths}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _stage1_outer_oof(
    train_df: pd.DataFrame,
    source_fingerprint: str,
) -> np.ndarray:
    """Build Stage-1 OOF predictions using only folds 1..4.

    Fold-0 predictions come from the verified Stage-1 model trained on
    folds != 0. Outer-training rows are re-predicted with four inner models,
    none of which sees a Fold-0 label.
    """
    target = encode_target(train_df)
    labels = target.argmax(axis=1)
    folds = train_df["fold"].to_numpy(dtype=np.int8)
    outer_indices = np.flatnonzero(folds != 0)
    valid_indices = np.flatnonzero(folds == 0)
    base_schema = pq.read_schema(BASE_TRAIN).names
    feature_columns = [column for column in base_schema if column not in STAGE1_DROP]
    categorical_features = [
        column
        for column in feature_columns
        if isinstance(train_df[column].dtype, pd.CategoricalDtype)
    ]
    oof = np.zeros((len(train_df), len(CLASSES)), dtype=np.float32)
    verified_stage1 = np.load(STAGE1_OOF, allow_pickle=False)
    if verified_stage1.shape != oof.shape or not np.isfinite(verified_stage1).all():
        raise AssertionError("Verified Stage-1 OOF array has invalid shape/values")
    oof[valid_indices] = verified_stage1[valid_indices]

    checkpoint_dir = FOLD0_CHECKPOINT_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    implementation_hash = _sha256_file(Path(__file__))
    for inner_fold in range(1, 5):
        fit_indices = np.flatnonzero((folds != 0) & (folds != inner_fold))
        eval_indices = np.flatnonzero(folds == inner_fold)
        checkpoint_path = checkpoint_dir / f"stage1_outer_inner_fold_{inner_fold}.npz"
        metadata_path = checkpoint_path.with_suffix(".json")
        expected_metadata = {
            "version": FOLD0_TE_VERSION,
            "source_fingerprint": source_fingerprint,
            "implementation_sha256": implementation_hash,
            "inner_fold": inner_fold,
            "params": STAGE1_PARAMS,
            "feature_set_sha256": _feature_hash(feature_columns),
        }
        probabilities = None
        if checkpoint_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
                    saved_indices = checkpoint["eval_indices"]
                    saved_probabilities = checkpoint["probabilities"]
                if (
                    metadata.get("version") == FOLD0_TE_VERSION
                    and metadata.get("source_fingerprint") == source_fingerprint
                    and np.array_equal(saved_indices, eval_indices)
                    and saved_probabilities.shape == (len(eval_indices), len(CLASSES))
                    and saved_probabilities.dtype == np.float32
                    and np.isfinite(saved_probabilities).all()
                ):
                    probabilities = saved_probabilities
                    log(f"Stage-1 inner Fold-{inner_fold}: restored checkpoint")
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                probabilities = None
        if probabilities is None:
            started = time.time()
            log(
                f"Stage-1 inner Fold-{inner_fold}: fitting on {len(fit_indices):,} "
                f"rows without Fold 0..."
            )
            model = lgb.LGBMClassifier(**STAGE1_PARAMS)
            model.fit(
                train_df.iloc[fit_indices][feature_columns],
                labels[fit_indices],
                categorical_feature=categorical_features,
            )
            if model.classes_.tolist() != list(range(len(CLASSES))):
                raise AssertionError("Unexpected Stage-1 class order")
            probabilities = model.predict_proba(
                train_df.iloc[eval_indices][feature_columns]
            ).astype(np.float32)
            temporary = checkpoint_path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    eval_indices=eval_indices,
                    probabilities=probabilities,
                )
            temporary.replace(checkpoint_path)
            _atomic_save_json(metadata_path, expected_metadata)
            log(f"Stage-1 inner Fold-{inner_fold}: {time.time() - started:.2f}s")
            del model
            gc.collect()
        oof[eval_indices] = probabilities

    if not np.isfinite(oof).all():
        raise AssertionError("Fold-0-safe Stage-1 OOF contains non-finite values")
    if not np.allclose(oof.sum(axis=1), 1.0, atol=1e-5):
        raise AssertionError("Fold-0-safe Stage-1 OOF probabilities do not sum to one")
    log("Stage-1 Fold-0-safe OOF predictions verified")
    return oof


def _standard_te_fold0_safe(
    train_df: pd.DataFrame,
    target: np.ndarray,
) -> pd.DataFrame:
    """Recompute standard TE with priors and statistics from the fit split only."""
    folds = train_df["fold"].to_numpy(dtype=np.int8)
    frame = pd.DataFrame({"shipment_id": train_df["shipment_id"].to_numpy()})
    for entity, smoothing in STANDARD_TE_CONFIG:
        codes, uniques = pd.factorize(train_df[entity].astype("string"), sort=False)
        if (codes < 0).any():
            raise ValueError(f"Null key in standard TE entity {entity}")
        probabilities = np.zeros((len(train_df), len(CLASSES)), dtype=np.float32)
        for eval_fold in range(5):
            fit_indices = np.flatnonzero(
                (folds != 0) & ((folds != eval_fold) if eval_fold != 0 else True)
            )
            eval_indices = np.flatnonzero(folds == eval_fold)
            sums, counts, _ = grouped_stats(
                target,
                fit_indices,
                codes,
                codes[eval_indices],
                len(uniques),
            )
            prior = target[fit_indices].mean(axis=0).astype(np.float64)
            probabilities[eval_indices] = apply_smoothing(
                sums, counts, prior, smoothing
            )
        for class_index in range(len(CLASSES)):
            frame[f"te_{entity}_{class_index}"] = probabilities[:, class_index]
        frame[f"te_{entity}_entropy"] = (
            -(probabilities * np.log(probabilities + 1e-7)).sum(axis=1)
        ).astype(np.float32)
        frame[f"te_{entity}_max_prob"] = probabilities.max(axis=1).astype(np.float32)
    if list(frame.columns[1:]) != STANDARD_TE_COLUMNS:
        raise AssertionError("Fold-0-safe standard TE schema/order mismatch")
    return frame


def _hcbm_fold0_safe(
    train_df: pd.DataFrame,
    test_base: pd.DataFrame,
    target: np.ndarray,
) -> pd.DataFrame:
    """Recompute hierarchical CBM TE without Fold-0 labels in any fit split."""
    folds = train_df["fold"].to_numpy(dtype=np.int8)
    groupings = build_groupings(train_df, test_base)
    blocks = []
    for eval_fold in range(5):
        fit_condition = folds != 0
        if eval_fold != 0:
            fit_condition &= folds != eval_fold
        fit_indices = np.flatnonzero(fit_condition)
        eval_indices = np.flatnonzero(folds == eval_fold)
        eval_codes = {
            name: grouping.train_codes[eval_indices]
            for name, grouping in groupings.items()
        }
        blocks.append(
            hierarchical_te_for_rows(
                train_df,
                test_base,
                target,
                groupings,
                fit_indices,
                train_df.iloc[eval_indices],
                eval_codes,
            )
        )
    frame = pd.concat(blocks, ignore_index=True)
    frame = frame.sort_values("shipment_id").reset_index(drop=True)
    if not frame["shipment_id"].equals(train_df["shipment_id"]):
        raise AssertionError("Fold-0-safe CBM TE IDs differ from V4 train order")
    return frame


def _residual_te_fold0_safe(
    train_df: pd.DataFrame,
    test_base: pd.DataFrame,
    target: np.ndarray,
    stage1_oof: np.ndarray,
) -> pd.DataFrame:
    """Fit sparse ridge residual effects without using Fold-0 labels."""
    folds = train_df["fold"].to_numpy(dtype=np.int8)
    entity_columns = ["shipment_id", *ENTITY_COLUMNS]
    design = build_sparse_design(
        train_df[entity_columns], test_base[entity_columns]
    )
    penalties = np.concatenate(
        [
            np.full(size, penalty, dtype=np.float64)
            for size, penalty in zip(design.sizes, ENTITY_PENALTIES)
        ]
    )
    residual = (target - stage1_oof).astype(np.float64)
    effects = {
        name: np.zeros((len(train_df), len(CLASSES)), dtype=np.float32)
        for name in ("cust", "cour", "hub", "sum")
    }

    def fit_effects(fit_indices: np.ndarray, eval_indices: np.ndarray) -> None:
        z_fit = design.matrix[fit_indices]
        z_eval = design.matrix[eval_indices]
        gram = (z_fit.T @ z_fit).tocsr()
        rhs = np.asarray(z_fit.T @ residual[fit_indices], dtype=np.float64)
        theta = solve_ridge_system(gram, rhs, penalties)
        cust, cour, hub, total = entity_effects(theta, design, z_eval)
        effects["cust"][eval_indices] = cust
        effects["cour"][eval_indices] = cour
        effects["hub"][eval_indices] = hub
        effects["sum"][eval_indices] = total

    for inner_fold in range(1, 5):
        fit_indices = np.flatnonzero((folds != 0) & (folds != inner_fold))
        eval_indices = np.flatnonzero(folds == inner_fold)
        fit_effects(fit_indices, eval_indices)
        log(f"Ridge residual inner Fold-{inner_fold}: complete")
    outer_indices = np.flatnonzero(folds != 0)
    valid_indices = np.flatnonzero(folds == 0)
    fit_effects(outer_indices, valid_indices)
    log("Ridge residual Fold-0 fit: complete")

    frame = pd.DataFrame({"shipment_id": train_df["shipment_id"].to_numpy()})
    for short_name in ("cust", "cour", "hub", "sum"):
        for class_index in range(len(CLASSES)):
            frame[f"res_te_{short_name}_{class_index}"] = effects[short_name][
                :, class_index
            ]
    frame["res_te_cust_l2"] = np.linalg.norm(effects["cust"], axis=1).astype(
        np.float32
    )
    return frame


def build_fold0_safe_target_encodings(
    train_df: pd.DataFrame,
    source_fingerprint: str,
) -> pd.DataFrame:
    """Load or build all target-derived features with Fold-0-safe inner OOF."""
    metadata_path = FOLD0_TE_METADATA
    implementation_hash = _sha256_file(Path(__file__))
    if FOLD0_TE_CACHE.is_file() and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("version") == FOLD0_TE_VERSION
                and metadata.get("source_fingerprint") == source_fingerprint
            ):
                cached = pd.read_parquet(FOLD0_TE_CACHE)
                if (
                    len(cached) == len(train_df)
                    and cached["shipment_id"].equals(train_df["shipment_id"])
                ):
                    log("Restored verified Fold-0-safe target encodings")
                    return cached
        except (OSError, ValueError, json.JSONDecodeError):
            log("Ignoring unreadable Fold-0-safe TE cache")

    log("Building Fold-0-safe target encodings (inner OOF; no Fold-0 label fits)...")
    test_columns = [
        "shipment_id",
        "cust_segment",
        "cust_addr_qual",
        "hub_type",
        *ENTITY_COLUMNS,
        "kota_asal",
        "kota_tujuan",
    ]
    test_base = pd.read_parquet(BASE_TEST, columns=test_columns)
    target = encode_target(train_df)
    stage1_oof = _stage1_outer_oof(train_df, source_fingerprint)
    standard = _standard_te_fold0_safe(train_df, target)
    hcbm = _hcbm_fold0_safe(train_df, test_base, target)
    residual = _residual_te_fold0_safe(train_df, test_base, target, stage1_oof)
    for name, frame in (("standard", standard), ("hcbm", hcbm), ("residual", residual)):
        if len(frame) != len(train_df) or frame["shipment_id"].duplicated().any():
            raise AssertionError(f"Invalid {name} TE row keys")
        if not frame["shipment_id"].equals(train_df["shipment_id"]):
            raise AssertionError(f"{name} TE shipment_id order differs from V4 train")

    feature_frame = pd.concat(
        [standard.iloc[:, 1:], hcbm.iloc[:, 1:], residual.iloc[:, 1:]],
        axis=1,
    )
    feature_frame.insert(0, "shipment_id", train_df["shipment_id"].to_numpy())
    for column in feature_frame.columns[1:]:
        if not np.isfinite(feature_frame[column].to_numpy()).all():
            raise AssertionError(f"Fold-0-safe TE contains non-finite values: {column}")
    temporary = FOLD0_TE_CACHE.with_suffix(".parquet.tmp")
    feature_frame.to_parquet(temporary, index=False, compression="snappy")
    temporary.replace(FOLD0_TE_CACHE)
    metadata = {
        "version": FOLD0_TE_VERSION,
        "source_fingerprint": source_fingerprint,
        "implementation_sha256": implementation_hash,
        "rows": len(feature_frame),
        "columns": len(feature_frame.columns),
        "standard_te": len(STANDARD_TE_COLUMNS),
        "hcbm": len(hcbm.columns) - 1,
        "residual_te": len(residual.columns) - 1,
        "policy": "All target-derived fit splits exclude Fold 0; outer rows use inner OOF.",
    }
    _atomic_save_json(metadata_path, metadata)
    log(
        f"Saved Fold-0-safe TE cache: rows={len(feature_frame):,}, "
        f"features={len(feature_frame.columns) - 1}"
    )
    return feature_frame


def replace_target_derived_features(
    train_df: pd.DataFrame,
    safe_te: pd.DataFrame,
) -> pd.DataFrame:
    old_columns = [
        column for column in train_df.columns if column.startswith(TARGET_DERIVED_PREFIXES)
    ]
    if not safe_te["shipment_id"].equals(train_df["shipment_id"]):
        raise AssertionError("Safe TE IDs are not aligned to V4 train rows")
    reduced = train_df.drop(columns=old_columns)
    result = pd.concat([reduced, safe_te.iloc[:, 1:]], axis=1)
    del reduced
    gc.collect()
    log(f"Replaced {len(old_columns)} precomputed TE columns with Fold-0-safe TE")
    return result


def _aligned_raw_scores(model: lgb.LGBMClassifier, features: pd.DataFrame) -> np.ndarray:
    """Align custom-objective raw margins to the immutable seven-class order."""
    raw_scores = np.asarray(model.predict_proba(features), dtype=np.float64)
    if raw_scores.ndim != 2 or raw_scores.shape[1] != len(CLASSES):
        raise AssertionError(f"Unexpected raw score shape: {raw_scores.shape}")
    aligned = np.zeros((len(features), len(CLASSES)), dtype=np.float64)
    for column, class_index in enumerate(model.classes_):
        class_index = int(class_index)
        if class_index < 0 or class_index >= len(CLASSES):
            raise ValueError(f"Unexpected model class index: {class_index}")
        aligned[:, class_index] = raw_scores[:, column]
    return aligned


def make_logit_adjusted_objective(log_prior: np.ndarray, tau: float):
    """Return a weighted logit-adjusted multiclass CE objective for LightGBM."""
    if log_prior.shape != (len(CLASSES),) or not np.isfinite(log_prior).all():
        raise ValueError("log_prior must contain seven finite class priors")
    if np.any(log_prior <= 0):
        raise ValueError("log_prior must be strictly positive")
    adjustment = np.float64(tau) * np.log(log_prior)

    def objective(y_true, y_pred, weight=None):
        labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
        margins = np.asarray(y_pred, dtype=np.float64).reshape(len(labels), len(CLASSES))
        probabilities = softmax(margins + adjustment, axis=1)
        gradient = probabilities.copy()
        gradient[np.arange(len(labels)), labels] -= 1.0
        hessian = np.maximum(probabilities * (1.0 - probabilities), 1e-6)
        if weight is not None:
            sample_weight = np.asarray(weight, dtype=np.float64).reshape(-1, 1)
            gradient *= sample_weight
            hessian *= sample_weight
        # LightGBM's sklearn wrapper requires multiclass gradients and Hessians
        # to retain the same 2-D [n_samples, n_classes] shape as y_pred.
        return gradient, hessian

    return objective


def make_logit_adjusted_eval(log_prior: np.ndarray, tau: float):
    """Evaluate adjusted-softmax CE on raw LightGBM multiclass margins."""
    adjustment = np.float64(tau) * np.log(log_prior)

    def evaluate(y_true, y_pred, weight=None):
        labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
        margins = np.asarray(y_pred, dtype=np.float64).reshape(len(labels), len(CLASSES))
        probabilities = softmax(margins + adjustment, axis=1)
        losses = -np.log(probabilities[np.arange(len(labels)), labels] + 1e-15)
        if weight is not None:
            losses *= np.asarray(weight, dtype=np.float64).reshape(-1)
        return "logit_adjusted_multiclass_logloss", float(losses.mean()), False

    return evaluate


def load_stage0_validation_halves(
    train_ids: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Stage-0 half membership and return global V4 row positions."""
    v2 = pd.read_parquet(V2_TRAIN, columns=["shipment_id", "fold", "target_idx"])
    if len(v2) != len(train_ids) or v2["shipment_id"].duplicated().any():
        raise AssertionError("V2 IDs are invalid for Stage-0 half reconstruction")
    valid_positions = np.flatnonzero(v2["fold"].to_numpy() == 0)
    valid_ids = v2.iloc[valid_positions]["shipment_id"]
    valid_labels = v2.iloc[valid_positions]["target_idx"].to_numpy(dtype=np.int64)
    half1_positions, half2_positions = train_test_split(
        valid_positions,
        test_size=0.5,
        stratify=valid_labels,
        random_state=SEED,
    )
    id_to_v4_position = pd.Series(
        np.arange(len(train_ids), dtype=np.int64), index=pd.Index(train_ids)
    )
    half1_ids = v2.iloc[half1_positions]["shipment_id"]
    half2_ids = v2.iloc[half2_positions]["shipment_id"]
    half1 = id_to_v4_position.loc[half1_ids].to_numpy(dtype=np.int64)
    half2 = id_to_v4_position.loc[half2_ids].to_numpy(dtype=np.int64)
    if (
        len(half1) != 124_362
        or len(half2) != 124_362
        or len(np.union1d(half1, half2)) != 248_724
        or np.intersect1d(half1, half2).size
    ):
        raise AssertionError("Reconstructed Stage-0 halves are not a valid partition")
    log(
        f"Stage-0 half membership reconstructed by shipment_id: "
        f"Half-1={len(half1):,}, Half-2={len(half2):,}"
    )
    return half1, half2


def load_aligned_adversarial_weights(
    train_ids: pd.Series,
    v2_ids: pd.Series | None = None,
) -> np.ndarray:
    """Reconstruct weights in V4 sorted order by shipment_id, never position."""
    weights = np.load(ADV_WEIGHTS, allow_pickle=False)
    if v2_ids is None:
        v2_ids = pd.read_parquet(V2_TRAIN, columns=["shipment_id"])["shipment_id"]
    if len(weights) != len(v2_ids) or len(v2_ids) != len(train_ids):
        raise AssertionError("Adversarial weight/ID row counts differ")
    if v2_ids.isna().any() or v2_ids.duplicated().any():
        raise AssertionError("V2 shipment IDs must be non-null and unique")
    if train_ids.isna().any() or train_ids.duplicated().any():
        raise AssertionError("V4 shipment IDs must be non-null and unique")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise AssertionError("Adversarial weights must be finite and positive")
    if weights.min() < 0.3 - 1e-6 or weights.max() > 3.0 + 1e-6:
        raise AssertionError("Adversarial weights fall outside the specified [0.3, 3.0] clip")
    aligned_series = pd.Series(weights, index=pd.Index(v2_ids)).reindex(train_ids)
    if aligned_series.isna().any():
        raise AssertionError("V2/V4 shipment_id sets differ")
    aligned = aligned_series.to_numpy(dtype=np.float32)
    if not np.allclose(aligned.mean(), 1.0, atol=1e-5):
        raise AssertionError("Aligned adversarial weights are not normalized")
    log(
        f"Adversarial weights aligned by shipment_id: n={len(aligned):,}, "
        f"min={aligned.min():.6f}, max={aligned.max():.6f}, mean={aligned.mean():.6f}"
    )
    return aligned


def _macro_f1(labels: np.ndarray, log_probabilities: np.ndarray, theta=None) -> float:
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


def evaluate_fold0_probe(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    run_name: str,
    *,
    sample_weight: np.ndarray | None = None,
    use_logit_adj: bool = False,
    logit_adj_tau: float | None = None,
    train_customer_counts: pd.Series | None = None,
    half1_indices: np.ndarray | None = None,
    half2_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit one probe and return the exact Stage-0 five-number diagnostics."""
    started = time.time()
    if len(feature_columns) != len(set(feature_columns)):
        raise AssertionError(f"{run_name}: duplicate feature columns")
    invalid = [
        column
        for column in feature_columns
        if not _is_model_dtype(train_df[column].dtype)
    ]
    if invalid:
        raise TypeError(f"{run_name}: non-model feature dtypes: {invalid}")
    if use_logit_adj and logit_adj_tau is None:
        raise ValueError("Logit adjustment requires tau")
    if not use_logit_adj and logit_adj_tau is not None:
        raise ValueError("tau must be null for the standard objective")
    if sample_weight is not None and len(sample_weight) != len(train_df):
        raise AssertionError("sample_weight row count differs from train matrix")

    folds = train_df["fold"].to_numpy()
    labels = train_df["target_idx"].to_numpy(dtype=np.int64)
    outer_train_indices = np.flatnonzero(folds != 0)
    valid_indices = np.flatnonzero(folds == 0)
    if len(outer_train_indices) != 994_893 or len(valid_indices) != 248_724:
        raise AssertionError("Unexpected Fold-0 row counts")
    if not np.all(np.isin(labels, CLASS_INDICES)):
        raise AssertionError("target_idx contains values outside the seven classes")

    train_features = train_df.iloc[outer_train_indices].loc[:, feature_columns]
    valid_features = train_df.iloc[valid_indices].loc[:, feature_columns]
    train_labels = labels[outer_train_indices]
    valid_labels = labels[valid_indices]
    outer_weights = (
        None if sample_weight is None else sample_weight[outer_train_indices]
    )

    if half1_indices is None or half2_indices is None:
        raise ValueError("Stage-0 Half-1/Half-2 membership must be supplied")
    half1_global = np.asarray(half1_indices, dtype=np.int64)
    half2_global = np.asarray(half2_indices, dtype=np.int64)
    half1_indices = np.searchsorted(valid_indices, half1_global)
    half2_indices = np.searchsorted(valid_indices, half2_global)
    if (
        np.any(half1_indices >= len(valid_indices))
        or np.any(half2_indices >= len(valid_indices))
        or not np.array_equal(valid_indices[half1_indices], half1_global)
        or not np.array_equal(valid_indices[half2_indices], half2_global)
    ):
        raise AssertionError("Stage-0 half positions are not Fold-0 V4 rows")
    if (
        len(half1_indices) != 124_362
        or len(half2_indices) != 124_362
        or np.intersect1d(half1_indices, half2_indices).size
        or len(np.union1d(half1_indices, half2_indices)) != len(valid_labels)
    ):
        raise AssertionError("Half-1/Half-2 do not partition Fold 0")
    half1_features = valid_features.iloc[half1_indices]
    half1_labels = valid_labels[half1_indices]

    params = dict(BASELINE_PARAMS)
    class_prior = None
    if use_logit_adj:
        prior_counts = np.bincount(
            train_labels,
            weights=outer_weights,
            minlength=len(CLASSES),
        ).astype(np.float64)
        if np.any(prior_counts <= 0):
            raise AssertionError("Every class must have positive outer-train prior mass")
        class_prior = prior_counts / prior_counts.sum()
        params["objective"] = make_logit_adjusted_objective(
            class_prior, float(logit_adj_tau)
        )
        params["metric"] = "None"

    log(
        f"\n{run_name}: features={len(feature_columns):,} | "
        f"outer_train={len(train_labels):,} | fold0={len(valid_labels):,} | "
        f"adv_weights={sample_weight is not None} | logit_adj={use_logit_adj} | "
        f"tau={logit_adj_tau}"
    )
    model = lgb.LGBMClassifier(**params)
    fit_kwargs: dict[str, Any] = {
        "eval_set": [(half1_features, half1_labels)],
        "eval_metric": (
            make_logit_adjusted_eval(class_prior, float(logit_adj_tau))
            if use_logit_adj
            else "multi_logloss"
        ),
        "callbacks": [
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(0),
        ],
    }
    if outer_weights is not None:
        fit_kwargs["sample_weight"] = outer_weights
    model.fit(train_features, train_labels, **fit_kwargs)
    best_iteration = int(model.best_iteration_)

    if use_logit_adj:
        probabilities = softmax(_aligned_raw_scores(model, valid_features), axis=1)
    else:
        probabilities = _aligned_multiclass_probabilities(model, valid_features)
    if probabilities.shape != (len(valid_labels), len(CLASSES)):
        raise AssertionError("Prediction probability shape mismatch")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise AssertionError("Prediction probabilities contain invalid values")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError("Prediction probabilities do not sum to one")
    log(f"{run_name}: best_iteration={best_iteration}")

    del model, train_features, valid_features, half1_features
    gc.collect()

    half2_labels = valid_labels[half2_indices]
    half1_probabilities = probabilities[half1_indices]
    half2_probabilities = probabilities[half2_indices]
    theta, tuning_info = optimize_log_multipliers(
        half1_labels, half1_probabilities
    )
    half2_log_probabilities = np.log(half2_probabilities + 1e-7)
    raw_predictions = np.argmax(half2_probabilities, axis=1)
    tuned_predictions = np.argmax(half2_log_probabilities + theta, axis=1)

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

    valid_ship_month = train_df["ship_month"].to_numpy()[valid_indices]
    q4_mask = valid_ship_month[half2_indices] >= 10
    q4_f1 = float(
        f1_score(
            half2_labels[q4_mask],
            tuned_predictions[q4_mask],
            labels=CLASS_INDICES,
            average="macro",
            zero_division=0,
        )
    )

    if train_customer_counts is None:
        train_customer_counts = (
            train_df.iloc[outer_train_indices]["customer_id"]
            .astype("object")
            .value_counts(dropna=False)
        )
    valid_customer_ids = (
        train_df["customer_id"].astype("object").to_numpy()[valid_indices]
    )
    half2_customer_counts = (
        pd.Series(valid_customer_ids[half2_indices])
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
    class_support = np.bincount(half2_labels, minlength=len(CLASSES)).astype(np.int64)
    prediction_counts = np.bincount(
        tuned_predictions, minlength=len(CLASSES)
    ).astype(np.int64)
    summary = {
        "run_name": run_name,
        "evaluation_spec_version": EVALUATION_SPEC_VERSION,
        "feature_set_sha256": _feature_hash(feature_columns),
        "n_features": int(len(feature_columns)),
        "train_rows": int(len(train_labels)),
        "fold0_rows": int(len(valid_labels)),
        "best_iteration": best_iteration,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_scope": "Fold 0 validation Half-1 only",
        "early_stopping_metric": (
            "logit_adjusted_multiclass_logloss"
            if use_logit_adj
            else "multi_logloss"
        ),
        "early_stopping_rows": int(len(half1_indices)),
        "half1_rows": int(len(half1_indices)),
        "half2_rows": int(len(half2_indices)),
        "q4_half2_rows": int(q4_mask.sum()),
        "low_customer_half2_rows": int(low_customer_mask.sum()),
        "use_adv_weights": sample_weight is not None,
        "use_logit_adj": bool(use_logit_adj),
        "logit_adj_tau": None if logit_adj_tau is None else float(logit_adj_tau),
        "class_prior": None if class_prior is None else class_prior.tolist(),
        "class_prior_weighted": bool(use_logit_adj and sample_weight is not None),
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

    log(f"\n{run_name} | 5-number diagnostic block (Half-2)")
    log(f"  LogLoss       : {log_loss_value:.8f}")
    log(f"  Raw_F1        : {raw_f1:.8f}")
    log(f"  Tuned_F1      : {tuned_f1:.8f}")
    log(f"  Q4_Slice_F1   : {q4_f1:.8f}  (n={int(q4_mask.sum()):,})")
    log(
        f"  LowCust_F1    : {low_customer_f1:.8f}  "
        f"(n={int(low_customer_mask.sum()):,})"
    )
    log(f"  theta         : {np.round(theta, 6).tolist()}")
    log(f"{run_name}: elapsed={time.time() - started:.2f}s")
    return summary


def _standard_rank(summary: dict[str, Any]) -> tuple[float, float, float]:
    diagnostics = summary["diagnostics"]
    return (
        diagnostics["Tuned_F1"],
        -diagnostics["LogLoss"],
        diagnostics["Q4_Slice_F1"],
    )


def _print_comparison(runs: dict[str, dict[str, Any]]) -> None:
    log("\nFold-0 ablation comparison | Half-2 diagnostics")
    log(
        f"{'Run':<20} {'Features':>8} {'LogLoss':>11} {'Raw_F1':>11} "
        f"{'Tuned_F1':>11} {'Q4_Slice_F1':>12} {'LowCust_F1':>12}"
    )
    log("-" * 102)
    for run_name, summary in runs.items():
        diagnostics = summary["diagnostics"]
        log(
            f"{run_name:<20} {summary['n_features']:>8,} "
            f"{diagnostics['LogLoss']:>11.8f} {diagnostics['Raw_F1']:>11.8f} "
            f"{diagnostics['Tuned_F1']:>11.8f} {diagnostics['Q4_Slice_F1']:>12.8f} "
            f"{diagnostics['LowCust_F1']:>12.8f}"
        )


def _load_resume_runs(
    resume: bool,
    source_fingerprint: str,
) -> dict[str, dict[str, Any]]:
    if not resume or not RESULTS_JSON.is_file():
        return {}
    with RESULTS_JSON.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    implementation_hash = _sha256_file(Path(__file__))
    if payload.get("evaluation_spec_version") not in ("stage2-fold0-v2", "stage2-fold0-v3"):
        raise ValueError("Existing ablation results use a different evaluation spec")
    if payload.get("source_fingerprint") != source_fingerprint:
        raise ValueError("Existing ablation results were produced from different inputs")
    runs = payload.get("runs", {})
    if not isinstance(runs, dict):
        raise ValueError("Existing ablation results have invalid runs")
    log(f"Resume mode: loaded {len(runs)} completed probes from {RESULTS_JSON}")
    return runs


def _cached_run_matches(
    summary: dict[str, Any],
    feature_columns: list[str],
    *,
    use_adv_weights: bool,
    use_logit_adj: bool,
    logit_adj_tau: float | None,
) -> bool:
    return (
        summary.get("evaluation_spec_version") in ("stage2-fold0-v2", "stage2-fold0-v3")
        and summary.get("feature_set_sha256") == _feature_hash(feature_columns)
        and summary.get("use_adv_weights") is use_adv_weights
        and summary.get("use_logit_adj") is use_logit_adj
        and summary.get("logit_adj_tau") == logit_adj_tau
    )


def run_or_load_probe(
    runs: dict[str, dict[str, Any]],
    results_payload: dict[str, Any],
    run_name: str,
    feature_columns: list[str],
    train_df: pd.DataFrame,
    train_customer_counts: pd.Series,
    aligned_weights: np.ndarray | None,
    half1_indices: np.ndarray,
    half2_indices: np.ndarray,
    *,
    use_adv_weights: bool,
    use_logit_adj: bool,
    logit_adj_tau: float | None,
    resume: bool,
) -> dict[str, Any]:
    cached = runs.get(run_name)
    if resume and cached is not None:
        if not _cached_run_matches(
            cached,
            feature_columns,
            use_adv_weights=use_adv_weights,
            use_logit_adj=use_logit_adj,
            logit_adj_tau=logit_adj_tau,
        ):
            raise ValueError(f"Cached {run_name} does not match the requested configuration")
        log(f"{run_name}: reusing verified cached result")
        return cached

    summary = evaluate_fold0_probe(
        train_df,
        feature_columns,
        run_name,
        sample_weight=aligned_weights if use_adv_weights else None,
        use_logit_adj=use_logit_adj,
        logit_adj_tau=logit_adj_tau,
        train_customer_counts=train_customer_counts,
        half1_indices=half1_indices,
        half2_indices=half2_indices,
    )
    runs[run_name] = summary
    results_payload["runs"] = runs
    results_payload["last_completed_run"] = run_name
    _atomic_save_json(RESULTS_JSON, results_payload)
    _print_comparison(runs)
    return summary


def quick_adversarial_validation(
    feature_columns: list[str],
) -> dict[str, Any]:
    """Run the flash-plan domain AUC check without target-derived features."""
    started = time.time()
    gc.collect()
    excluded = [
        column
        for column in feature_columns
        if column.startswith(TARGET_DERIVED_PREFIXES)
    ]
    diagnostic_features = [
        column for column in feature_columns if column not in set(excluded)
    ]
    if not diagnostic_features:
        raise AssertionError("No non-target-derived features remain for adversarial validation")
    log(
        f"Adversarial diagnostic excludes {len(excluded)} target-derived columns "
        "to avoid artificial train/test TE separability"
    )

    train_ids = pd.read_parquet(TRAIN_PARQUET, columns=["shipment_id"])["shipment_id"]
    test_ids = pd.read_parquet(TEST_PARQUET, columns=["shipment_id"])["shipment_id"]
    if train_ids.duplicated().any() or test_ids.duplicated().any():
        raise AssertionError("Adversarial validation IDs must be unique")
    if set(train_ids) & set(test_ids):
        raise AssertionError("Train/test shipment IDs overlap")

    log(
        f"\nSelected-feature adversarial validation: {len(diagnostic_features)} features, "
        "3-fold StratifiedKFold, 200 trees..."
    )
    train_features = pd.read_parquet(TRAIN_PARQUET, columns=diagnostic_features)
    test_features = pd.read_parquet(TEST_PARQUET, columns=diagnostic_features)
    categorical_columns = [
        column
        for column in diagnostic_features
        if isinstance(train_features[column].dtype, pd.CategoricalDtype)
    ]
    for column in categorical_columns:
        if not isinstance(test_features[column].dtype, pd.CategoricalDtype):
            raise TypeError(f"Test categorical dtype missing for {column}")
        if not train_features[column].cat.categories.equals(
            test_features[column].cat.categories
        ):
            raise AssertionError(f"Train/test category vocabularies differ for {column}")
    features = pd.concat([train_features, test_features], ignore_index=True)
    del train_features, test_features
    gc.collect()
    domain_labels = np.concatenate(
        [
            np.zeros(len(train_ids), dtype=np.int8),
            np.ones(len(test_ids), dtype=np.int8),
        ]
    )
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof_probability = np.zeros(len(features), dtype=np.float32)
    fold_aucs = []
    for fold, (fit_indices, valid_indices) in enumerate(
        splitter.split(features, domain_labels), start=1
    ):
        fold_started = time.time()
        model = lgb.LGBMClassifier(**ADVERSARIAL_PARAMS)
        model.fit(features.iloc[fit_indices], domain_labels[fit_indices])
        oof_probability[valid_indices] = model.predict_proba(
            features.iloc[valid_indices]
        )[:, 1]
        fold_auc = float(roc_auc_score(domain_labels[valid_indices], oof_probability[valid_indices]))
        fold_aucs.append(fold_auc)
        log(
            f"Adversarial fold {fold}/3: AUC={fold_auc:.6f} | "
            f"elapsed={time.time() - fold_started:.2f}s"
        )
        del model
        gc.collect()
    global_auc = float(roc_auc_score(domain_labels, oof_probability))
    summary = {
        "n_train": int(len(train_ids)),
        "n_test": int(len(test_ids)),
        "n_features": int(len(diagnostic_features)),
        "n_excluded_target_derived_features": int(len(excluded)),
        "excluded_feature_prefixes": list(TARGET_DERIVED_PREFIXES),
        "n_categorical_features": int(len(categorical_columns)),
        "cv": "3-fold StratifiedKFold",
        "seed": SEED,
        "params": ADVERSARIAL_PARAMS,
        "global_roc_auc": global_auc,
        "fold_roc_aucs": fold_aucs,
        "note": "Diagnostic only; Stage 2 defines no adversarial-AUC acceptance threshold.",
        "elapsed_seconds": float(time.time() - started),
    }
    log(f"Selected-feature adversarial ROC-AUC: {global_auc:.6f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed probes only when their feature/config hashes match.",
    )
    parser.add_argument(
        "--skip-adversarial-check",
        action="store_true",
        help="Skip the additional flash-plan AUC diagnostic after selection.",
    )
    args = parser.parse_args()

    started = time.time()
    np.random.seed(SEED)
    for path in (
        BASE_TRAIN,
        BASE_TEST,
        TRAIN_PARQUET,
        TEST_PARQUET,
        V2_TRAIN,
        ADV_WEIGHTS,
        STAGE1_OOF,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_fingerprint = _source_fingerprint()
    implementation_hash = _sha256_file(Path(__file__))

    log("Loading train_features_v4.parquet...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    if len(train_df) != 1_243_617:
        raise AssertionError("Unexpected V4 train row count")
    if not train_df["shipment_id"].is_monotonic_increasing:
        raise AssertionError("V4 train rows must be sorted by shipment_id")
    if train_df["shipment_id"].duplicated().any():
        raise AssertionError("V4 train shipment_id must be unique")
    assert_customer_aggregation_whitelist(train_df)
    if not np.all(
        train_df["target_idx"].to_numpy()
        == train_df["status_penanganan"].map(
            {label: index for index, label in enumerate(CLASSES)}
        ).to_numpy()
    ):
        raise AssertionError("target_idx does not match status_penanganan")

    feature_plan = build_feature_blocks(list(train_df.columns))
    safe_te = build_fold0_safe_target_encodings(train_df, source_fingerprint)
    train_df = replace_target_derived_features(train_df, safe_te)
    del safe_te
    gc.collect()
    assert_customer_aggregation_whitelist(train_df)
    ablations = feature_plan["ablations"]
    for run_name, feature_columns in ablations.items():
        log(f"{run_name}: {len(feature_columns)} features")

    required_columns = list(
        dict.fromkeys(
            [
                "shipment_id",
                "status_penanganan",
                "target_idx",
                "fold",
                "customer_id",
                *[
                    column
                    for feature_columns in ablations.values()
                    for column in feature_columns
                ],
            ]
        )
    )
    train_df = train_df.loc[:, required_columns]
    gc.collect()
    half1_indices, half2_indices = load_stage0_validation_halves(
        train_df["shipment_id"]
    )
    v2_ids = pd.read_parquet(V2_TRAIN, columns=["shipment_id"])["shipment_id"]
    outer_train_mask = train_df["fold"].to_numpy() != 0
    train_customer_counts = (
        train_df.loc[outer_train_mask, "customer_id"]
        .astype("object")
        .value_counts(dropna=False)
    )
    aligned_weights = load_aligned_adversarial_weights(
        train_df["shipment_id"], v2_ids=v2_ids
    )

    runs = _load_resume_runs(args.resume, source_fingerprint)
    results_payload: dict[str, Any] = {
        "stage": "Stage 2 Fold-0 Ablation Gate",
        "evaluation_spec_version": EVALUATION_SPEC_VERSION,
        "implementation_sha256": implementation_hash,
        "source_fingerprint": source_fingerprint,
        "seed": SEED,
        "classes": CLASSES,
        "clean_base_f0": CLEAN_BASE_F0,
        "source_files": {
            "base_train": str(BASE_TRAIN),
            "train": str(TRAIN_PARQUET),
            "test": str(TEST_PARQUET),
            "adversarial_weights": str(ADV_WEIGHTS),
            "weight_id_source": str(V2_TRAIN),
        },
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "protocol": {
            "outer_train": "fold != 0",
            "validation": "fold == 0",
            "half_split": (
                "Stage-0 V2 membership reproduced by shipment_id; "
                "stratified 50/50, random_state=42"
            ),
            "early_stopping": (
                "Half-1 only, 40 rounds; multi_logloss for standard objective, "
                "adjusted-softmax log-loss for custom objective"
            ),
            "target_encoding": (
                "Fold-0-safe inner OOF; every target-derived fit split excludes Fold 0"
            ),
            "multiplier_tuning": "Half-1 only; normal anchored; [-0.8, 0.8]",
            "diagnostics": "Half-2 only",
            "q4_definition": "ship_month >= 10",
            "low_customer_definition": "customer count <= 1 in fold != 0 rows",
        },
        "feature_blocks": {
            name: len(columns) for name, columns in feature_plan["blocks"].items()
        },
        "feature_set_sha256": {
            name: _feature_hash(columns) for name, columns in ablations.items()
        },
        "runs": runs,
    }

    for run_name in ("Abl-1", "Abl-2", "Abl-3", "Abl-4"):
        run_or_load_probe(
            runs,
            results_payload,
            run_name,
            ablations[run_name],
            train_df,
            train_customer_counts,
            aligned_weights,
            half1_indices,
            half2_indices,
            use_adv_weights=False,
            use_logit_adj=False,
            logit_adj_tau=None,
            resume=args.resume,
        )

    standard_names = ["Abl-1", "Abl-2", "Abl-3", "Abl-4"]
    best_standard_name = max(standard_names, key=lambda name: _standard_rank(runs[name]))
    best_standard = runs[best_standard_name]
    best_standard_features = ablations[best_standard_name]
    log(
        f"Best standard probe: {best_standard_name} | "
        f"Tuned_F1={best_standard['diagnostics']['Tuned_F1']:.8f}"
    )

    run_or_load_probe(
        runs,
        results_payload,
        "Abl-5",
        best_standard_features,
        train_df,
        train_customer_counts,
        aligned_weights,
        half1_indices,
        half2_indices,
        use_adv_weights=True,
        use_logit_adj=False,
        logit_adj_tau=None,
        resume=args.resume,
    )
    adversarial_summary = runs["Abl-5"]
    adversarial_keep = (
        adversarial_summary["diagnostics"]["Q4_Slice_F1"]
        > best_standard["diagnostics"]["Q4_Slice_F1"]
        and adversarial_summary["diagnostics"]["Tuned_F1"]
        >= best_standard["diagnostics"]["Tuned_F1"] - ABL5_MAX_TUNED_DROP
    )
    if adversarial_keep:
        selected_before_logit_name = "Abl-5"
        selected_before_logit = adversarial_summary
        selected_features = best_standard_features
        use_adv_weights = True
    else:
        selected_before_logit_name = best_standard_name
        selected_before_logit = best_standard
        selected_features = best_standard_features
        use_adv_weights = False
    log(
        f"Abl-5 keep gate: {'PASS' if adversarial_keep else 'FAIL'} | "
        f"selected={selected_before_logit_name}"
    )

    custom_runs: dict[str, dict[str, Any]] = {}
    for tau in (0.3, 0.5):
        run_name = f"Abl-6_tau_{tau:.1f}"
        custom_runs[run_name] = run_or_load_probe(
            runs,
            results_payload,
            run_name,
            selected_features,
            train_df,
            train_customer_counts,
            aligned_weights,
            half1_indices,
            half2_indices,
            use_adv_weights=use_adv_weights,
            use_logit_adj=True,
            logit_adj_tau=tau,
            resume=args.resume,
        )

    passing_custom = [
        (name, summary)
        for name, summary in custom_runs.items()
        if summary["diagnostics"]["Tuned_F1"]
        >= selected_before_logit["diagnostics"]["Tuned_F1"] + ABL6_MIN_TUNED_GAIN
    ]
    if passing_custom:
        winner_name, winner = max(
            passing_custom, key=lambda item: _standard_rank(item[1])
        )
        use_logit_adj = True
        logit_adj_tau = float(winner["logit_adj_tau"])
    else:
        winner_name = selected_before_logit_name
        winner = selected_before_logit
        use_logit_adj = False
        logit_adj_tau = None
    log(
        f"Abl-6 keep gate: {'PASS' if passing_custom else 'FAIL'} | "
        f"winner={winner_name}"
    )

    winner_gate = winner["diagnostics"]["Tuned_F1"] > CLEAN_BASE_F0
    selected_payload = {
        "stage": "Stage 2 selected V4 feature set",
        "seed": SEED,
        "feature_columns": selected_features,
        "features": selected_features,
        "n_features": len(selected_features),
        "feature_set_sha256": _feature_hash(selected_features),
        "use_adv_weights": bool(use_adv_weights),
        "use_logit_adj": bool(use_logit_adj),
        "logit_adj_tau": logit_adj_tau,
        "selected_run": winner_name,
        "best_standard_run": best_standard_name,
        "abl5_keep": bool(adversarial_keep),
        "abl6_keep": bool(passing_custom),
        "clean_base_f0": CLEAN_BASE_F0,
        "winner_tuned_f1": winner["diagnostics"]["Tuned_F1"],
        "winner_gate_pass": bool(winner_gate),
        "diagnostics": winner["diagnostics"],
        "target_encoding_policy": (
            "Stage 3 must rebuild target-derived features with inner OOF inside "
            "each outer training fold; do not reuse precomputed global OOF TE."
        ),
        "selection_rules": {
            "best_standard": "Highest Tuned_F1 among Abl-1..4; tie-break LogLoss then Q4.",
            "abl5": "Keep only if Q4 strictly improves and Tuned_F1 drops by at most 0.001.",
            "abl6": "Keep only if Tuned_F1 improves by at least 0.001 over the selected standard/weighted probe.",
        },
        "evaluation_spec_version": EVALUATION_SPEC_VERSION,
        "implementation_sha256": implementation_hash,
        "source_fingerprint": source_fingerprint,
    }
    results_payload["selection"] = {
        "best_standard_run": best_standard_name,
        "abl5_keep": bool(adversarial_keep),
        "selected_before_logit_run": selected_before_logit_name,
        "abl6_keep": bool(passing_custom),
        "winner_run": winner_name,
        "winner_tuned_f1": winner["diagnostics"]["Tuned_F1"],
        "clean_base_f0": CLEAN_BASE_F0,
        "winner_gate_pass": bool(winner_gate),
        "selected_feature_count": len(selected_features),
        "selected_feature_set_sha256": _feature_hash(selected_features),
        "use_adv_weights": bool(use_adv_weights),
        "use_logit_adj": bool(use_logit_adj),
        "logit_adj_tau": logit_adj_tau,
    }
    _print_comparison(runs)
    log(
        f"\nSelected: {winner_name} | features={len(selected_features)} | "
        f"use_adv_weights={use_adv_weights} | use_logit_adj={use_logit_adj} | "
        f"tau={logit_adj_tau}"
    )
    log(
        f"Winner Tuned_F1={winner['diagnostics']['Tuned_F1']:.12f} | "
        f"CLEAN_BASE_F0={CLEAN_BASE_F0:.12f} | gate={'PASS' if winner_gate else 'FAIL'}"
    )

    if not winner_gate:
        results_payload["finished"] = True
        results_payload["total_elapsed_seconds"] = float(time.time() - started)
        _atomic_save_json(RESULTS_JSON, results_payload)
        SELECTED_JSON.unlink(missing_ok=True)
        raise RuntimeError(
            "Stage 2 hard gate failed: winning Tuned_F1 did not exceed CLEAN_BASE_F0; "
            "no Stage-3 selected-feature artifact was published"
        )

    del train_df
    gc.collect()
    if not args.skip_adversarial_check:
        adversarial_validation = quick_adversarial_validation(selected_features)
        results_payload["adversarial_validation"] = adversarial_validation
        selected_payload["adversarial_validation"] = adversarial_validation
    results_payload["finished"] = True
    results_payload["total_elapsed_seconds"] = float(time.time() - started)
    _atomic_save_json(RESULTS_JSON, results_payload)
    _atomic_save_json(SELECTED_JSON, selected_payload)
    log(f"Saved {SELECTED_JSON}")
    log(f"Stage 2 ablation gate passed in {time.time() - started:.2f}s")


if __name__ == "__main__":
    main()
