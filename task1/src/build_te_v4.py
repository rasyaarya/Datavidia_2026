"""Build Stage-1 LightGBM probabilities and V4 target-encoding tables."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.linalg import cg
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_BASE = PROCESSED_DIR / "base_train_v4.parquet"
TEST_BASE = PROCESSED_DIR / "base_test_v4.parquet"
TRAIN_TE = PROCESSED_DIR / "te_train_v4.parquet"
TEST_TE = PROCESSED_DIR / "te_test_v4.parquet"
OOF_PATH = PROCESSED_DIR / "oof_stage1_noid.npy"
TEST_PROBA_PATH = PROCESSED_DIR / "test_stage1_noid.npy"
METRICS_PATH = PROCESSED_DIR / "stage1_te_metrics.json"
CHECKPOINT_DIR = PROCESSED_DIR / "checkpoints_stage1"
CHECKPOINT_METRICS_PATH = CHECKPOINT_DIR / "fold_metrics.json"

SEED = 42
N_FOLDS = 5
N_CLASSES = 7
CLASS_ORDER = [
    "gagal_antar_awal",
    "klaim_hilang",
    "konfirmasi_alamat",
    "normal",
    "retur_pengirim",
    "rusak_perjalanan",
    "tertunda_operasional",
]
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASS_ORDER)}
ENTITY_COLUMNS = ["customer_id", "courier_id", "hub_id", "package_id"]
ENTITY_PENALTIES = np.array([3.0, 10.0, 20.0, 30.0], dtype=np.float64)
STAGE1_DROP = [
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
LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "learning_rate": 0.06,
    "num_leaves": 63,
    "min_child_samples": 60,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "n_estimators": 900,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


@dataclass(frozen=True)
class Grouping:
    key_columns: tuple[str, ...]
    uniques: pd.MultiIndex
    train_codes: np.ndarray
    test_codes: np.ndarray

    @property
    def n_groups(self) -> int:
        return len(self.uniques)


def log(message: str) -> None:
    print(message, flush=True)


def save_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def load_checkpoint(path: Path, shape: tuple[int, ...]) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        log(f"  Ignoring unreadable checkpoint: {path.name}")
        return None
    if values.shape != shape:
        log(f"  Ignoring checkpoint with unexpected shape: {path.name} {values.shape}")
        return None
    return values


def load_bases() -> tuple[pd.DataFrame, pd.DataFrame]:
    for path in (TRAIN_BASE, TEST_BASE):
        if not path.exists():
            raise FileNotFoundError(f"Missing required base table: {path}")

    train = pd.read_parquet(TRAIN_BASE)
    test = pd.read_parquet(TEST_BASE)
    if len(train) != 1_243_617 or len(test) != 362_245:
        raise AssertionError(f"Unexpected row counts: train={len(train):,}, test={len(test):,}")
    for split, frame in (("train", train), ("test", test)):
        if not frame["shipment_id"].is_monotonic_increasing or frame["shipment_id"].duplicated().any():
            raise AssertionError(f"{split}: shipment_id must be unique and sorted")
    if sorted(train["fold"].unique().tolist()) != list(range(N_FOLDS)):
        raise AssertionError("Train must contain exactly folds 0..4")
    if test["fold"].nunique() != 1 or int(test["fold"].iloc[0]) != -1:
        raise AssertionError("Test fold marker must be -1")
    return train, test


def encode_target(train: pd.DataFrame) -> np.ndarray:
    unknown = sorted(set(train["status_penanganan"].unique()) - set(CLASS_ORDER))
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}")
    encoded = train["status_penanganan"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    one_hot = np.eye(N_CLASSES, dtype=np.float32)[encoded]
    return one_hot


def train_stage1(
    train: pd.DataFrame, test: pd.DataFrame, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    missing = sorted(set(STAGE1_DROP) - set(train.columns) - {"target_idx"})
    if missing:
        raise AssertionError(f"Stage-1 exclusion columns not found in base: {missing}")

    feature_columns = [col for col in train.columns if col not in STAGE1_DROP]
    if "package_id" not in feature_columns:
        raise AssertionError("package_id must remain a Stage-1 feature")
    if any(col in feature_columns for col in ENTITY_COLUMNS if col != "package_id"):
        raise AssertionError("Entity ID leaked into Stage-1 features")

    x_train = train[feature_columns]
    x_test = test[feature_columns]
    categorical_features = [
        col for col in feature_columns if isinstance(x_train[col].dtype, pd.CategoricalDtype)
    ]
    log(f"Stage-1 features: {len(feature_columns)} total, {len(categorical_features)} categorical")

    folds = train["fold"].to_numpy(dtype=np.int8)
    oof = np.zeros((len(train), N_CLASSES), dtype=np.float32)
    test_proba = np.zeros((len(test), N_CLASSES), dtype=np.float64)
    fold_metrics: dict[str, dict] = {}

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    fold_metrics: dict[str, dict] = {}
    if CHECKPOINT_METRICS_PATH.exists():
        try:
            fold_metrics = json.loads(CHECKPOINT_METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fold_metrics = {}
            log("  Ignoring unreadable fold checkpoint metrics")

    for fold in range(N_FOLDS):
        fold_start = time.time()
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)
        checkpoint_path = CHECKPOINT_DIR / f"fold_{fold}.npz"
        test_checkpoint_path = CHECKPOINT_DIR / f"test_fold_{fold}.npy"
        checkpoint_oof: np.ndarray | None = None
        checkpoint_test: np.ndarray | None = None

        if checkpoint_path.exists() and test_checkpoint_path.exists():
            try:
                with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
                    saved_indices = checkpoint["valid_indices"]
                    saved_probabilities = checkpoint["probabilities"]
                saved_test = np.load(test_checkpoint_path, allow_pickle=False)
                if (
                    np.array_equal(saved_indices, va_idx)
                    and saved_probabilities.shape == (len(va_idx), N_CLASSES)
                    and saved_probabilities.dtype == np.float32
                    and saved_test.shape == (len(test), N_CLASSES)
                    and saved_test.dtype == np.float32
                    and np.isfinite(saved_probabilities).all()
                    and np.isfinite(saved_test).all()
                ):
                    checkpoint_oof = saved_probabilities
                    checkpoint_test = saved_test
                else:
                    log(f"  Ignoring inconsistent checkpoint for fold {fold}")
            except (OSError, ValueError, KeyError):
                log(f"  Ignoring unreadable checkpoint for fold {fold}")

        if checkpoint_oof is None:
            model = lgb.LGBMClassifier(**LGBM_PARAMS)
            model.fit(
                x_train.iloc[tr_idx],
                target[tr_idx].argmax(axis=1),
                categorical_feature=categorical_features,
            )
            if model.classes_.tolist() != list(range(N_CLASSES)):
                raise AssertionError(f"Unexpected class order: {model.classes_}")
            checkpoint_oof = model.predict_proba(x_train.iloc[va_idx]).astype(np.float32)
            checkpoint_test = model.predict_proba(x_test).astype(np.float32)
            temporary = checkpoint_path.with_suffix(".tmp.npz")
            np.savez(temporary, valid_indices=va_idx, probabilities=checkpoint_oof)
            temporary.replace(checkpoint_path)
            save_array(test_checkpoint_path, checkpoint_test)
            del model
            gc.collect()
        else:
            log(f"  Fold {fold}: restored checkpoint")

        oof[va_idx] = checkpoint_oof
        test_proba += checkpoint_test.astype(np.float64) / N_FOLDS
        y_true = target[va_idx].argmax(axis=1)
        y_pred = checkpoint_oof.argmax(axis=1)
        fold_metrics[str(fold)] = {
            "rows_train": int(len(tr_idx)),
            "rows_valid": int(len(va_idx)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "elapsed_seconds": fold_metrics.get(str(fold), {}).get(
                "elapsed_seconds", round(time.time() - fold_start, 2)
            ),
        }
        CHECKPOINT_METRICS_PATH.write_text(
            json.dumps(fold_metrics, indent=2), encoding="utf-8"
        )
        log(
            f"  Fold {fold}: Macro F1={fold_metrics[str(fold)]['macro_f1']:.6f}, "
            f"elapsed={fold_metrics[str(fold)]['elapsed_seconds']:.1f}s"
        )

    test_proba = test_proba.astype(np.float32)
    row_sums = oof.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise AssertionError("OOF probabilities do not sum to one")
    if not np.allclose(test_proba.sum(axis=1), 1.0, atol=1e-5):
        raise AssertionError("Test probabilities do not sum to one")

    save_array(OOF_PATH, oof)
    save_array(TEST_PROBA_PATH, test_proba)
    baseline_f1 = float(f1_score(target.argmax(axis=1), oof.argmax(axis=1), average="macro"))
    metrics = {
        "features": len(feature_columns),
        "categorical_features": len(categorical_features),
        "baseline_oof_macro_f1": baseline_f1,
        "folds": fold_metrics,
    }
    log(f"Stage-1 OOF Macro F1: {baseline_f1:.6f}")
    del x_train, x_test
    gc.collect()
    return oof, test_proba, target - oof, metrics


@dataclass
class SparseDesign:
    matrix: sparse.csr_matrix
    test_matrix: sparse.csr_matrix
    offsets: list[int]
    sizes: list[int]

    @property
    def n_parameters(self) -> int:
        return self.matrix.shape[1]


def build_sparse_design(train: pd.DataFrame, test: pd.DataFrame) -> SparseDesign:
    n_train = len(train)
    n_test = len(test)
    train_row_blocks = [np.arange(n_train, dtype=np.int32) for _ in ENTITY_COLUMNS]
    test_row_blocks = [np.arange(n_test, dtype=np.int32) for _ in ENTITY_COLUMNS]
    train_col_blocks: list[np.ndarray] = []
    test_col_blocks: list[np.ndarray] = []
    offsets: list[int] = []
    sizes: list[int] = []
    offset = 0

    for column in ENTITY_COLUMNS:
        combined = pd.concat(
            [train[column].astype("string"), test[column].astype("string")],
            ignore_index=True,
        )
        if combined.isna().any():
            raise ValueError(f"Entity column contains null IDs: {column}")
        vocabulary = pd.Index(combined.unique())
        mapping = pd.Series(np.arange(len(vocabulary), dtype=np.int32), index=vocabulary)
        codes = mapping.loc[combined].to_numpy(dtype=np.int32)
        train_col_blocks.append(offset + codes[:n_train])
        test_col_blocks.append(offset + codes[n_train:])
        offsets.append(offset)
        sizes.append(len(vocabulary))
        offset += len(vocabulary)

    def make_matrix(n_rows: int, row_blocks: list[np.ndarray], col_blocks: list[np.ndarray]) -> sparse.csr_matrix:
        rows = np.concatenate(row_blocks)
        cols = np.concatenate(col_blocks)
        values = np.ones(len(rows), dtype=np.float64)
        matrix = sparse.coo_matrix(
            (values, (rows, cols)), shape=(n_rows, offset), dtype=np.float64
        ).tocsr()
        if matrix.nnz != len(ENTITY_COLUMNS) * n_rows:
            raise AssertionError("Z must contain exactly four entries per row")
        return matrix

    matrix = make_matrix(n_train, train_row_blocks, train_col_blocks)
    test_matrix = make_matrix(n_test, test_row_blocks, test_col_blocks)
    log(
        f"Sparse Z train: {matrix.shape}, nnz={matrix.nnz:,}; "
        f"test: {test_matrix.shape}, nnz={test_matrix.nnz:,}"
    )
    return SparseDesign(
        matrix=matrix,
        test_matrix=test_matrix,
        offsets=offsets,
        sizes=sizes,
    )


def solve_ridge_system(
    gram: sparse.csr_matrix,
    rhs: np.ndarray,
    penalties: np.ndarray,
) -> np.ndarray:
    a = gram + sparse.diags(penalties, format="csr")
    preconditioner = sparse.diags(1.0 / a.diagonal(), format="csr")

    def solve_class(class_idx: int) -> np.ndarray:
        solution, info = cg(
            a,
            rhs[:, class_idx],
            rtol=1e-5,
            maxiter=150,
            M=preconditioner,
        )
        if info != 0:
            raise RuntimeError(f"CG did not converge for class {class_idx}: info={info}")
        return solution

    with ThreadPoolExecutor(max_workers=N_CLASSES, thread_name_prefix="ridge-cg") as executor:
        columns = list(executor.map(solve_class, range(N_CLASSES)))
    return np.column_stack(columns)


def normalize_probabilities(values: np.ndarray) -> np.ndarray:
    values = np.clip(values.astype(np.float32, copy=False), 1e-5, 1.0)
    values /= values.sum(axis=1, keepdims=True)
    return values


def entity_effects(
    theta: np.ndarray,
    design: SparseDesign,
    matrix: sparse.csr_matrix | None = None,
) -> tuple[np.ndarray, ...]:
    if matrix is None:
        matrix = design.matrix
    parts = []
    for idx in range(len(ENTITY_COLUMNS)):
        start = design.offsets[idx]
        stop = start + design.sizes[idx]
        block = matrix[:, start:stop]
        parts.append(np.asarray(block @ theta[start:stop]))
    combined = np.column_stack(parts).reshape(
        matrix.shape[0], len(ENTITY_COLUMNS), N_CLASSES
    )
    return (
        combined[:, 0, :],
        combined[:, 1, :],
        combined[:, 2, :],
        combined.sum(axis=1),
    )


def ridge_residual_te(
    train: pd.DataFrame,
    test: pd.DataFrame,
    oof: np.ndarray,
    test_proba: np.ndarray,
    residual: np.ndarray,
    target: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log("Building joint sparse ridge residual TE...")
    design = build_sparse_design(train, test)
    penalties = np.concatenate(
        [np.full(size, penalty, dtype=np.float64) for size, penalty in zip(design.sizes, ENTITY_PENALTIES)]
    )
    if len(penalties) != design.n_parameters:
        raise AssertionError("Penalty vector dimension mismatch")

    folds = train["fold"].to_numpy(dtype=np.int8)
    n_train = len(train)
    effects = {
        "cust": np.zeros((n_train, N_CLASSES), dtype=np.float32),
        "cour": np.zeros((n_train, N_CLASSES), dtype=np.float32),
        "hub": np.zeros((n_train, N_CLASSES), dtype=np.float32),
        "sum": np.zeros((n_train, N_CLASSES), dtype=np.float32),
    }

    for fold in range(N_FOLDS):
        fold_start = time.time()
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)
        z_tr = design.matrix[tr_idx]
        z_va = design.matrix[va_idx]
        gram = (z_tr.T @ z_tr).tocsr()
        rhs = np.asarray(z_tr.T @ residual[tr_idx], dtype=np.float64)
        theta = solve_ridge_system(gram, rhs, penalties)
        cust, cour, hub, total = entity_effects(theta, design)
        effects["cust"][va_idx] = cust[va_idx]
        effects["cour"][va_idx] = cour[va_idx]
        effects["hub"][va_idx] = hub[va_idx]
        effects["sum"][va_idx] = total[va_idx]
        log(f"  Ridge fold {fold}: {time.time() - fold_start:.1f}s")
        del z_tr, z_va, gram, rhs, theta, cust, cour, hub, total
        gc.collect()

    log("Fitting ridge on 100% train for test inference...")
    gram = (design.matrix.T @ design.matrix).tocsr()
    rhs = np.asarray(design.matrix.T @ residual, dtype=np.float64)
    theta = solve_ridge_system(gram, rhs, penalties)
    cust_test, cour_test, hub_test, sum_test = entity_effects(
        theta, design, design.test_matrix
    )
    del gram, rhs
    gc.collect()

    customer_theta = theta[
        design.offsets[0] : design.offsets[0] + design.sizes[0]
    ]
    customer_l2_train = np.linalg.norm(effects["cust"], axis=1).astype(np.float32)
    customer_l2_test = np.linalg.norm(cust_test, axis=1).astype(np.float32)
    corrected_train = normalize_probabilities(oof + effects["sum"])
    corrected_test = normalize_probabilities(test_proba + sum_test)

    baseline_f1 = float(f1_score(target.argmax(axis=1), oof.argmax(axis=1), average="macro"))
    corrected_f1 = float(
        f1_score(target.argmax(axis=1), corrected_train.argmax(axis=1), average="macro")
    )
    improvement = corrected_f1 - baseline_f1
    metrics = {
        "baseline_oof_macro_f1": baseline_f1,
        "residual_te_oof_macro_f1": corrected_f1,
        "macro_f1_improvement": improvement,
        "gate_threshold": 0.03,
        "gate_passed": bool(improvement >= 0.03),
        "penalties": {
            column: float(penalty)
            for column, penalty in zip(ENTITY_COLUMNS, ENTITY_PENALTIES)
        },
        "vocabulary_sizes": dict(zip(ENTITY_COLUMNS, design.sizes)),
        "cg": {"rtol": 1e-5, "maxiter": 150, "workers": N_CLASSES, "preconditioner": "jacobi"},
    }
    log(
        f"Residual TE OOF Macro F1: {corrected_f1:.6f} "
        f"(improvement {improvement:+.6f})"
    )

    def make_frame(
        ids: pd.Series,
        effect_dict: dict[str, np.ndarray],
        corrected: np.ndarray,
        customer_l2: np.ndarray,
    ) -> pd.DataFrame:
        frame = pd.DataFrame({"shipment_id": ids.to_numpy()})
        for short_name in ("cust", "cour", "hub", "sum"):
            for class_idx in range(N_CLASSES):
                frame[f"res_te_{short_name}_{class_idx}"] = effect_dict[short_name][:, class_idx]
        for class_idx in range(N_CLASSES):
            frame[f"res_stage1_plus_te_{class_idx}"] = corrected[:, class_idx]
        frame["res_te_cust_l2"] = customer_l2
        return frame

    train_te = make_frame(
        train["shipment_id"],
        effects,
        corrected_train,
        customer_l2_train,
    )
    test_te = make_frame(
        test["shipment_id"],
        {"cust": cust_test, "cour": cour_test, "hub": hub_test, "sum": sum_test},
        corrected_test,
        customer_l2_test,
    )
    del theta, customer_theta, design
    gc.collect()
    return train_te, test_te, metrics


def build_groupings(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Grouping]:
    configurations = {
        "segment": ("cust_segment", "cust_addr_qual"),
        "hub_type": ("hub_type",),
        "hub": ("hub_id",),
        "customer": ("customer_id",),
        "courier": ("courier_id",),
        "package": ("package_id",),
        "kota_asal": ("kota_asal",),
        "kota_tujuan": ("kota_tujuan",),
    }
    groupings: dict[str, Grouping] = {}
    for name, columns in configurations.items():
        missing = sorted(set(columns) - set(train.columns))
        if missing:
            raise AssertionError(f"TE-C grouping {name} missing columns: {missing}")
        combined = pd.concat([train[list(columns)], test[list(columns)]], ignore_index=True)
        keys = pd.MultiIndex.from_frame(combined)
        codes, uniques = pd.factorize(keys, sort=False)
        if (codes < 0).any():
            raise ValueError(f"Null keys found in TE-C grouping {name}")
        groupings[name] = Grouping(
            key_columns=columns,
            uniques=uniques,
            train_codes=codes[: len(train)].astype(np.int32, copy=False),
            test_codes=codes[len(train) :].astype(np.int32, copy=False),
        )
    return groupings


def grouped_stats(
    target: np.ndarray,
    fit_idx: np.ndarray,
    fit_codes: np.ndarray,
    eval_codes: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group_sums = np.zeros((n_groups, N_CLASSES), dtype=np.float64)
    np.add.at(group_sums, fit_codes[fit_idx], target[fit_idx])
    counts = np.bincount(fit_codes[fit_idx], minlength=n_groups).astype(np.float64)
    return group_sums[eval_codes], counts[eval_codes], group_sums


def apply_smoothing(
    group_sums: np.ndarray,
    counts: np.ndarray,
    prior: np.ndarray,
    smoothing: float,
) -> np.ndarray:
    return ((group_sums + smoothing * prior) / (counts[:, None] + smoothing)).astype(np.float32)


def entropy(probabilities: np.ndarray) -> np.ndarray:
    return (-(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)).astype(np.float32)


def add_probability_block(frame: pd.DataFrame, prefix: str, values: np.ndarray) -> None:
    for class_idx in range(N_CLASSES):
        frame[f"{prefix}_{class_idx}"] = values[:, class_idx]


def hierarchical_te_for_rows(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: np.ndarray,
    groupings: dict[str, Grouping],
    fit_idx: np.ndarray,
    eval_frame: pd.DataFrame,
    eval_codes: dict[str, np.ndarray],
) -> pd.DataFrame:
    global_prior = target[fit_idx].mean(axis=0).astype(np.float64)

    segment_sums, segment_counts, _ = grouped_stats(
        target, fit_idx, groupings["segment"].train_codes, eval_codes["segment"],
        groupings["segment"].n_groups,
    )
    segment_prior = apply_smoothing(segment_sums, segment_counts, global_prior, 50.0)

    hub_type_sums, hub_type_counts, _ = grouped_stats(
        target, fit_idx, groupings["hub_type"].train_codes, eval_codes["hub_type"],
        groupings["hub_type"].n_groups,
    )
    hub_type_prior = apply_smoothing(hub_type_sums, hub_type_counts, global_prior, 50.0)

    hub_sums, hub_counts, _ = grouped_stats(
        target, fit_idx, groupings["hub"].train_codes, eval_codes["hub"],
        groupings["hub"].n_groups,
    )
    hub_prior = apply_smoothing(hub_sums, hub_counts, hub_type_prior.astype(np.float64), 20.0)

    customer_sums, customer_counts, _ = grouped_stats(
        target, fit_idx, groupings["customer"].train_codes, eval_codes["customer"],
        groupings["customer"].n_groups,
    )
    customer_m2 = apply_smoothing(
        customer_sums, customer_counts, segment_prior.astype(np.float64), 2.0
    )
    customer_m10 = apply_smoothing(
        customer_sums, customer_counts, segment_prior.astype(np.float64), 10.0
    )

    courier_sums, courier_counts, _ = grouped_stats(
        target, fit_idx, groupings["courier"].train_codes, eval_codes["courier"],
        groupings["courier"].n_groups,
    )
    courier = apply_smoothing(
        courier_sums, courier_counts, hub_prior.astype(np.float64), 10.0
    )

    package_sums, package_counts, _ = grouped_stats(
        target, fit_idx, groupings["package"].train_codes, eval_codes["package"],
        groupings["package"].n_groups,
    )
    package = apply_smoothing(package_sums, package_counts, global_prior, 50.0)

    kota_asal_sums, kota_asal_counts, _ = grouped_stats(
        target, fit_idx, groupings["kota_asal"].train_codes, eval_codes["kota_asal"],
        groupings["kota_asal"].n_groups,
    )
    kota_asal = apply_smoothing(kota_asal_sums, kota_asal_counts, global_prior, 50.0)

    kota_tujuan_sums, kota_tujuan_counts, _ = grouped_stats(
        target, fit_idx, groupings["kota_tujuan"].train_codes, eval_codes["kota_tujuan"],
        groupings["kota_tujuan"].n_groups,
    )
    kota_tujuan = apply_smoothing(kota_tujuan_sums, kota_tujuan_counts, global_prior, 50.0)

    frame = pd.DataFrame({"shipment_id": eval_frame["shipment_id"].to_numpy()})
    add_probability_block(frame, "hcbm_cust_m2", customer_m2)
    frame["hcbm_cust_m2_entropy"] = entropy(customer_m2)
    frame["hcbm_cust_m2_max"] = customer_m2.max(axis=1)
    frame["hcbm_cust_m2_var_sum"] = (
        customer_m2 * (1.0 - customer_m2) / (customer_counts[:, None] + 2.0 + 1.0)
    ).sum(axis=1).astype(np.float32)
    add_probability_block(frame, "hcbm_cust_m10", customer_m10)
    frame["hcbm_cust_has_hist"] = (customer_counts > 0).astype(np.int8)

    add_probability_block(frame, "hcbm_cour", courier)
    frame["hcbm_cour_entropy"] = entropy(courier)
    frame["hcbm_cour_var_sum"] = (
        courier * (1.0 - courier) / (courier_counts[:, None] + 10.0 + 1.0)
    ).sum(axis=1).astype(np.float32)

    add_probability_block(frame, "hcbm_hub", hub_prior)
    frame["hcbm_hub_entropy"] = entropy(hub_prior)
    add_probability_block(frame, "hcbm_package", package)
    add_probability_block(frame, "hcbm_kota_asal", kota_asal)
    add_probability_block(frame, "hcbm_kota_tujuan", kota_tujuan)

    composite = (
        np.log(customer_m2 + 1e-6)
        + np.log(courier + 1e-6)
        + np.log(hub_prior + 1e-6)
        - 2.0 * np.log(global_prior[None, :] + 1e-6)
    ).astype(np.float32)
    add_probability_block(frame, "hcbm_composite_logodds", composite)
    return frame


def hierarchical_te(
    train: pd.DataFrame, test: pd.DataFrame, target: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Building strictly OOF hierarchical CBM TE...")
    groupings = build_groupings(train, test)
    folds = train["fold"].to_numpy(dtype=np.int8)
    train_blocks: list[pd.DataFrame] = []

    for fold in range(N_FOLDS):
        fold_start = time.time()
        fit_idx = np.flatnonzero(folds != fold)
        eval_idx = np.flatnonzero(folds == fold)
        eval_codes = {
            name: grouping.train_codes[eval_idx]
            for name, grouping in groupings.items()
        }
        block = hierarchical_te_for_rows(
            train, test, target, groupings, fit_idx, train.iloc[eval_idx], eval_codes
        )
        train_blocks.append(block)
        log(f"  CBM fold {fold}: {time.time() - fold_start:.1f}s")

    train_te = pd.concat(train_blocks, ignore_index=True).sort_values("shipment_id").reset_index(drop=True)
    eval_codes_test = {name: grouping.test_codes for name, grouping in groupings.items()}
    test_te = hierarchical_te_for_rows(
        train, test, target, groupings, np.arange(len(train)), test, eval_codes_test
    )
    return train_te, test_te


def verify_outputs(
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_te: pd.DataFrame,
    test_te: pd.DataFrame,
    metrics: dict,
) -> None:
    for split, base, te in (("train", train, train_te), ("test", test, test_te)):
        if len(te) != len(base):
            raise AssertionError(f"{split}: TE row count mismatch")
        if not np.array_equal(te["shipment_id"].to_numpy(), base["shipment_id"].to_numpy()):
            raise AssertionError(f"{split}: TE shipment order mismatch")
        if te.isna().any().any():
            raise AssertionError(f"{split}: TE output contains null values")
        expected_stage1 = [f"res_stage1_plus_te_{idx}" for idx in range(N_CLASSES)]
        probabilities = te[expected_stage1].to_numpy()
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise AssertionError(f"{split}: corrected probabilities do not sum to one")
        if probabilities.min() < 0.0 or probabilities.max() > 1.0 + 1e-8:
            raise AssertionError(f"{split}: corrected probabilities outside bounds")

    for shape, path in [((len(train), N_CLASSES), OOF_PATH), ((len(test), N_CLASSES), TEST_PROBA_PATH)]:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != shape or array.dtype != np.float32:
            raise AssertionError(f"{path.name}: expected {shape} float32, got {array.shape} {array.dtype}")

    train_columns = set(train_te.columns)
    test_columns = set(test_te.columns)
    if train_columns != test_columns:
        raise AssertionError(f"TE schema mismatch: train-only={train_columns-test_columns}, test-only={test_columns-train_columns}")
    ridge_metrics = metrics["residual_te"]
    if not ridge_metrics["gate_passed"]:
        raise AssertionError(
            f"F1 gate failed: improvement={ridge_metrics['macro_f1_improvement']:.6f} < 0.03"
        )
    log(f"Verified TE outputs: train={train_te.shape}, test={test_te.shape}")


def main() -> None:
    start_time = time.time()
    np.random.seed(SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log("=== Building V4 Stage-1 and Target Encoding ===")

    train, test = load_bases()
    target = encode_target(train)
    oof, test_proba, residual, stage1_metrics = train_stage1(train, test, target)
    train_te_b, test_te_b, ridge_metrics = ridge_residual_te(
        train, test, oof, test_proba, residual, target
    )
    del residual, oof, test_proba
    gc.collect()

    train_te_c, test_te_c = hierarchical_te(train, test, target)
    train_te = train_te_b.merge(train_te_c, on="shipment_id", how="left", validate="one_to_one", sort=False)
    test_te = test_te_b.merge(test_te_c, on="shipment_id", how="left", validate="one_to_one", sort=False)

    metrics = {**stage1_metrics, "residual_te": ridge_metrics}
    metrics["artifacts"] = {
        "oof_shape": [len(train), N_CLASSES],
        "test_proba_shape": [len(test), N_CLASSES],
        "te_columns": len(train_te.columns),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    for split, frame, path in (("train", train_te, TRAIN_TE), ("test", test_te, TEST_TE)):
        log(f"Saving {path.name}: {frame.shape}...")
        frame.to_parquet(path, index=False, compression="snappy")

    verify_outputs(train, test, train_te, test_te, metrics)
    log(f"=== V4 Stage-1 complete in {time.time() - start_time:.2f}s ===")


if __name__ == "__main__":
    main()
