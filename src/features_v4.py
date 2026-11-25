"""Build the deterministic V4 feature matrices for Datavidia Stage 2.

Label-free behavioral aggregations, pair interactions, and bipartite SVD use
train+test jointly. Target encodings are precomputed OOF artefacts and are
merged strictly by shipment_id. No model is trained in this script.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_BASE = PROCESSED_DIR / "base_train_v4.parquet"
TEST_BASE = PROCESSED_DIR / "base_test_v4.parquet"
TRAIN_TE = PROCESSED_DIR / "te_train_v4.parquet"
TEST_TE = PROCESSED_DIR / "te_test_v4.parquet"
V2_TRAIN = PROCESSED_DIR / "train_features.parquet"
V2_TEST = PROCESSED_DIR / "test_features.parquet"
TRAIN_OUT = PROCESSED_DIR / "train_features_v4.parquet"
TEST_OUT = PROCESSED_DIR / "test_features_v4.parquet"

SEED = 42
EXPECTED_TRAIN_ROWS = 1_243_617
EXPECTED_TEST_ROWS = 362_245
CLASS_ORDER = [
    "gagal_antar_awal",
    "klaim_hilang",
    "konfirmasi_alamat",
    "normal",
    "retur_pengirim",
    "rusak_perjalanan",
    "tertunda_operasional",
]
CLASS_TO_IDX = {label: index for index, label in enumerate(CLASS_ORDER)}

CUST_WHITELIST = [
    "is_cod",
    "inv_base_days",
    "jumlah_catatan",
    "sc_cnt_upaya",
    "flag_alamat_baru",
]
COURIER_COLUMNS = [
    "sc_avg_qual",
    "sc_min_qual",
    "sc_rate_manual",
    "sc_cnt_upaya",
    "sc_sum_gap",
    "sc_avg_gap",
    "rt_sum_durasi",
    "rt_avg_speed",
    "rt_n_seg",
    "distance_km",
    "declared_value",
    "inv_has_klaim",
    "inv_base_days",
    "jumlah_catatan",
]
HUB_COLUMNS = [
    "sc_avg_gap",
    "sc_sum_gap",
    "sc_avg_qual",
    "sc_rate_manual",
    "rt_sum_durasi",
    "rt_avg_speed",
    "inv_base_days",
    "inv_has_klaim",
    "declared_value",
    "order_to_ship_hours",
]
STANDARD_TE_ENTITIES = [
    "customer_id",
    "courier_id",
    "hub_id",
    "package_id",
    "kota_asal",
    "kota_tujuan",
]
STANDARD_TE_COLUMNS = [
    f"te_{entity}_{suffix}"
    for entity in STANDARD_TE_ENTITIES
    for suffix in [*(str(index) for index in range(7)), "entropy", "max_prob"]
]
KEY_COLUMNS = ["customer_id", "courier_id", "hub_id", "package_id", "goods_category"]
# Raw base fields may contain missing values. Derived features may remain
# missing only where one of these source values is missing.
SOURCE_NULLABLE_COLUMNS = ("rt_sum_durasi", "rt_avg_speed")
FATAL_NAN_PREFIXES = (
    "customer_id_",
    "courier_id_",
    "hub_id_",
    "cust_hub_",
    "hub_package_",
    "hub_goods_",
    "courier_goods_",
    "svd_ch_",
    "svd_cp_",
    "te_",
    "hcbm_",
    "res_",
)
FATAL_NAN_COLUMNS = (
    "shipment_id",
    "status_penanganan",
    "target_idx",
    "fold",
    *KEY_COLUMNS,
)


def log(message: str) -> None:
    print(message, flush=True)


def _validate_ids(frame: pd.DataFrame, name: str, expected_rows: int) -> None:
    if len(frame) != expected_rows:
        raise AssertionError(f"{name}: expected {expected_rows:,} rows, got {len(frame):,}")
    if frame["shipment_id"].isna().any() or frame["shipment_id"].duplicated().any():
        raise AssertionError(f"{name}: shipment_id must be non-null and unique")


def _merge_exact_by_shipment_id(
    left: pd.DataFrame, right: pd.DataFrame, source_name: str
) -> pd.DataFrame:
    _validate_ids(left, "left", len(left))
    _validate_ids(right, source_name, len(right))
    overlap = (set(left.columns) & set(right.columns)) - {"shipment_id"}
    if overlap:
        raise ValueError(f"{source_name}: overlapping columns {sorted(overlap)}")
    if len(left) != len(right):
        raise AssertionError(f"{source_name}: row count differs from base table")
    left_ids = pd.Index(left["shipment_id"])
    right_ids = pd.Index(right["shipment_id"])
    if not right_ids.isin(left_ids).all():
        raise AssertionError(f"{source_name}: shipment_id sets differ")

    merged = left.merge(
        right,
        on="shipment_id",
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise AssertionError(f"{source_name}: unmatched shipment_id rows")
    merged.drop(columns="_merge", inplace=True)
    return merged


def _load_standard_te(path: Path, name: str) -> pd.DataFrame:
    schema_columns = set(pq.read_schema(path).names)
    missing = sorted(set(STANDARD_TE_COLUMNS) - schema_columns)
    if missing:
        raise ValueError(f"{name}: missing standard TE columns {missing}")
    frame = pd.read_parquet(path, columns=["shipment_id", *STANDARD_TE_COLUMNS])
    values = frame[STANDARD_TE_COLUMNS].to_numpy(dtype=np.float32, na_value=np.nan)
    if not np.isfinite(values).all():
        raise AssertionError(f"{name}: standard TE contains NaN or inf")
    return frame


def load_inputs() -> pd.DataFrame:
    for path in (TRAIN_BASE, TEST_BASE, TRAIN_TE, TEST_TE, V2_TRAIN, V2_TEST):
        if not path.is_file():
            raise FileNotFoundError(path)

    log("Loading base, standard TE, and V4 TE tables...")
    train = pd.read_parquet(TRAIN_BASE)
    test = pd.read_parquet(TEST_BASE)
    _validate_ids(train, "base train", EXPECTED_TRAIN_ROWS)
    _validate_ids(test, "base test", EXPECTED_TEST_ROWS)

    unknown = sorted(set(train["status_penanganan"].unique()) - set(CLASS_ORDER))
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}")

    standard_train = _load_standard_te(V2_TRAIN, "V2 train")
    standard_test = _load_standard_te(V2_TEST, "V2 test")
    train = _merge_exact_by_shipment_id(train, standard_train, "V2 standard train TE")
    test = _merge_exact_by_shipment_id(test, standard_test, "V2 standard test TE")
    del standard_train, standard_test
    gc.collect()

    advanced_train = pd.read_parquet(TRAIN_TE)
    advanced_test = pd.read_parquet(TEST_TE)
    train = _merge_exact_by_shipment_id(train, advanced_train, "V4 train TE")
    test = _merge_exact_by_shipment_id(test, advanced_test, "V4 test TE")
    advanced_columns = [column for column in advanced_train.columns if column != "shipment_id"]
    values = train[advanced_columns].to_numpy(dtype=np.float32, na_value=np.nan)
    if not np.isfinite(values).all():
        raise AssertionError("V4 train TE contains NaN or inf")
    del values, advanced_train, advanced_test
    gc.collect()

    if list(train.columns) != [*test.columns, "target_idx"]:
        # target_idx is appended last only when the source schemas otherwise match.
        expected_test = [column for column in train.columns if column != "target_idx"]
        if list(test.columns) != expected_test:
            raise AssertionError("Train/test schemas differ beyond target_idx")

    train["_split"] = np.int8(0)
    test["_split"] = np.int8(1)
    combined = pd.concat([train, test], ignore_index=True)
    del train, test
    gc.collect()
    log(f"Combined input: {combined.shape[0]:,} rows x {combined.shape[1]:,} columns")
    return combined


def _factorize_keys(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    codes: dict[str, np.ndarray] = {}
    for column in KEY_COLUMNS:
        if frame[column].isna().any():
            raise AssertionError(f"{column}: key contains null values")
        values, uniques = pd.factorize(frame[column], sort=False)
        if len(uniques) == 0 or values.min() < 0:
            raise AssertionError(f"{column}: failed to factorize keys")
        codes[column] = values.astype(np.int32, copy=False)
        log(f"  {column}: {len(uniques):,} unique values")
    return codes


def _numeric_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(
        dtype=np.float32, na_value=np.nan
    )


def assert_customer_aggregation_whitelist(frame: pd.DataFrame) -> None:
    for column in frame.columns:
        if not column.startswith("customer_id_"):
            continue
        base = column
        for prefix in (
            "customer_id_mean_",
            "customer_id_diff_",
            "customer_id_std_",
            "customer_id_z_",
        ):
            base = base.replace(prefix, "")
        if base not in CUST_WHITELIST and base != "count":
            raise AssertionError(f"POISON LEAKAGE DETECTED on {column}!")


def _assign_columns(
    frame: pd.DataFrame, outputs: dict[str, np.ndarray]
) -> list[str]:
    if not outputs:
        return []
    names = list(outputs)
    frame[names] = pd.DataFrame(outputs, index=frame.index)
    return names


def add_customer_aggregations(
    frame: pd.DataFrame, customer_codes: np.ndarray
) -> list[str]:
    outputs: dict[str, np.ndarray] = {}
    grouped = frame.groupby(customer_codes, sort=False)
    for column in CUST_WHITELIST:
        values = _numeric_values(frame, column)
        mean = grouped[column].transform("mean").to_numpy(dtype=np.float32)
        std = grouped[column].transform("std", ddof=0).to_numpy(dtype=np.float32)
        diff = values - mean
        z_score = diff / (std + np.float32(1e-3))
        for prefix, output in (
            ("mean", mean),
            ("std", std),
            ("diff", diff),
            ("z", z_score),
        ):
            outputs[f"customer_id_{prefix}_{column}"] = output.astype(
                np.float32, copy=False
            )
    created = _assign_columns(frame, outputs)
    assert_customer_aggregation_whitelist(frame)
    expected = {
        f"customer_id_{prefix}_{column}"
        for column in CUST_WHITELIST
        for prefix in ("mean", "std", "diff", "z")
    }
    if set(created) != expected:
        raise AssertionError("Customer aggregation block is incomplete")
    log(f"Customer whitelist: {len(created)} columns; ZERO blacklist aggregations")
    return created


def add_entity_aggregations(
    frame: pd.DataFrame,
    key: str,
    key_codes: np.ndarray,
    columns: list[str],
    *,
    include_ratio: bool,
) -> list[str]:
    outputs: dict[str, np.ndarray] = {}
    grouped = frame.groupby(key_codes, sort=False)
    means = grouped[columns].transform("mean")
    outputs[f"{key}_count"] = np.bincount(key_codes)[key_codes].astype(
        np.int32, copy=False
    )

    for column in columns:
        values = _numeric_values(frame, column)
        mean = means[column].to_numpy(dtype=np.float32, na_value=np.nan)
        diff = values - mean
        # Compute the entity standard deviation for the z-score while keeping
        # only one column of intermediate state at a time.
        std = grouped[column].transform("std", ddof=0).to_numpy(
            dtype=np.float32, na_value=np.nan
        )
        z_score = diff / (std + np.float32(1e-3))
        column_outputs = [("mean", mean), ("diff", diff), ("z", z_score)]
        if include_ratio:
            column_outputs.append(("ratio", values / (mean + np.float32(1e-3))))
        for prefix, output in column_outputs:
            outputs[f"{key}_{prefix}_{column}"] = output.astype(
                np.float32, copy=False
            )
    created = _assign_columns(frame, outputs)
    del means, outputs
    gc.collect()
    log(f"{key}: {len(created)} aggregation columns")
    return created


def _pair_codes(frame: pd.DataFrame, columns: tuple[str, str]) -> np.ndarray:
    pair_index = pd.MultiIndex.from_frame(frame[list(columns)])
    codes, uniques = pd.factorize(pair_index, sort=False)
    if len(uniques) == 0 or codes.min() < 0:
        raise AssertionError(f"Failed to factorize pair {columns}")
    return codes.astype(np.int32, copy=False)


def _pair_count(
    outputs: dict[str, np.ndarray], codes: np.ndarray, name: str
) -> np.ndarray:
    counts = np.bincount(codes)[codes].astype(np.int32, copy=False)
    outputs[name] = counts
    return counts


def _pair_mean_diff(
    frame: pd.DataFrame,
    outputs: dict[str, np.ndarray],
    codes: np.ndarray,
    column: str,
    prefix: str,
) -> list[str]:
    grouped = frame.groupby(codes, sort=False)
    mean = grouped[column].transform("mean").to_numpy(dtype=np.float32, na_value=np.nan)
    diff = _numeric_values(frame, column) - mean
    mean_name = f"{prefix}_mean_{column}"
    diff_name = f"{prefix}_diff_{column}"
    outputs[mean_name] = mean
    outputs[diff_name] = diff.astype(np.float32, copy=False)
    return [mean_name, diff_name]


def add_pair_interactions(
    frame: pd.DataFrame, codes: dict[str, np.ndarray]
) -> list[str]:
    outputs: dict[str, np.ndarray] = {}

    customer_hub_codes = _pair_codes(frame, ("customer_id", "hub_id"))
    customer_hub_count = _pair_count(
        outputs, customer_hub_codes, "cust_hub_pair_cnt"
    )
    customer_total = np.bincount(codes["customer_id"])[codes["customer_id"]]
    outputs["cust_hub_share"] = (
        customer_hub_count.astype(np.float32)
        / (customer_total.astype(np.float32) + np.float32(1e-5))
    ).astype(np.float32)

    hub_package_codes = _pair_codes(frame, ("hub_id", "package_id"))
    _pair_count(outputs, hub_package_codes, "hub_package_pair_cnt")
    for column in ("rt_sum_durasi", "sc_sum_gap", "inv_base_days"):
        _pair_mean_diff(frame, outputs, hub_package_codes, column, "hub_package")

    hub_goods_codes = _pair_codes(frame, ("hub_id", "goods_category"))
    _pair_count(outputs, hub_goods_codes, "hub_goods_pair_cnt")
    for column in ("sc_avg_qual", "inv_has_klaim"):
        _pair_mean_diff(frame, outputs, hub_goods_codes, column, "hub_goods")

    courier_goods_codes = _pair_codes(frame, ("courier_id", "goods_category"))
    _pair_count(outputs, courier_goods_codes, "courier_goods_pair_cnt")
    courier_goods_grouped = frame.groupby(courier_goods_codes, sort=False)
    for column in ("sc_avg_qual", "sc_cnt_upaya"):
        outputs[f"courier_goods_mean_{column}"] = courier_goods_grouped[
            column
        ].transform("mean").to_numpy(dtype=np.float32, na_value=np.nan)

    created = _assign_columns(frame, outputs)
    log(f"Entity pair interactions: {len(created)} columns")
    return created


def _log1p_count_matrix(
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    n_rows: int,
    n_columns: int,
) -> sparse.csr_matrix:
    matrix = sparse.coo_matrix(
        (
            np.ones(len(row_codes), dtype=np.float32),
            (row_codes, column_codes),
        ),
        shape=(n_rows, n_columns),
        dtype=np.float32,
    ).tocsr()
    matrix.sum_duplicates()
    matrix.data = np.log1p(matrix.data)
    matrix.sort_indices()
    return matrix


def _rowwise_cosine(
    left: np.ndarray,
    right: np.ndarray,
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    chunk_size: int = 250_000,
) -> np.ndarray:
    output = np.empty(len(row_codes), dtype=np.float32)
    left_norm = np.linalg.norm(left, axis=1).astype(np.float32)
    right_norm = np.linalg.norm(right, axis=1).astype(np.float32)
    for start in range(0, len(row_codes), chunk_size):
        stop = min(start + chunk_size, len(row_codes))
        left_rows = left[row_codes[start:stop]]
        right_rows = right[column_codes[start:stop]]
        numerator = np.einsum("ij,ij->i", left_rows, right_rows, optimize=True)
        denominator = (
            left_norm[row_codes[start:stop]] * right_norm[column_codes[start:stop]]
            + np.float32(1e-8)
        )
        output[start:stop] = numerator / denominator
    return output


def add_bipartite_svd(
    frame: pd.DataFrame, codes: dict[str, np.ndarray]
) -> list[str]:
    outputs: dict[str, np.ndarray] = {}
    configurations = [
        ("customer_id", "hub_id", "ch", 16),
        ("courier_id", "package_id", "cp", 8),
    ]
    for row_key, column_key, prefix, n_components in configurations:
        started = time.time()
        row_codes = codes[row_key]
        column_codes = codes[column_key]
        n_rows = int(row_codes.max()) + 1
        n_columns = int(column_codes.max()) + 1
        matrix = _log1p_count_matrix(
            row_codes, column_codes, n_rows, n_columns
        )
        svd = TruncatedSVD(
            n_components=n_components,
            n_iter=5,
            random_state=SEED,
            algorithm="randomized",
        )
        left = svd.fit_transform(matrix).astype(np.float32, copy=False)
        right = svd.components_.T.astype(np.float32, copy=False)
        left_rows = left[row_codes]
        for component in range(n_components):
            outputs[f"svd_{prefix}_{component}"] = left_rows[:, component]
        outputs[f"svd_{prefix}_affinity"] = _rowwise_cosine(
            left, right, row_codes, column_codes
        )
        log(
            f"Bipartite SVD {row_key} x {column_key}: shape={matrix.shape}, "
            f"nnz={matrix.nnz:,}, components={n_components}, "
            f"explained_variance={float(svd.explained_variance_ratio_.sum()):.6f}, "
            f"elapsed={time.time() - started:.2f}s"
        )
        del matrix, svd, left, right, left_rows
        gc.collect()
    return _assign_columns(frame, outputs)


def optimize_dtypes(frame: pd.DataFrame) -> None:
    for column in frame.columns:
        dtype = frame[column].dtype
        if pd.api.types.is_float_dtype(dtype) and dtype != np.float32:
            frame[column] = frame[column].astype(np.float32)
        elif (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        ) and column not in {"shipment_id", "status_penanganan"}:
            frame[column] = frame[column].astype("category")


def verify_matrix(frame: pd.DataFrame, name: str) -> None:
    assert_customer_aggregation_whitelist(frame)
    if not frame["shipment_id"].is_monotonic_increasing:
        raise AssertionError(f"{name}: rows are not sorted by shipment_id")
    if frame["shipment_id"].duplicated().any():
        raise AssertionError(f"{name}: duplicate shipment_id")

    for column in KEY_COLUMNS:
        if frame[column].isna().any():
            raise AssertionError(f"{name}: null key in {column}")

    numeric_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
        and not pd.api.types.is_bool_dtype(frame[column].dtype)
    ]
    for column in numeric_columns:
        values = frame[column].to_numpy(dtype=np.float32, na_value=np.nan)
        if np.isinf(values).any():
            raise AssertionError(f"{name}: inf values in {column}")

    fatal_nan_columns = [
        column
        for column in frame.columns
        if column in FATAL_NAN_COLUMNS or column.startswith(FATAL_NAN_PREFIXES)
    ]
    nullable_suffixes = tuple(f"_{column}" for column in SOURCE_NULLABLE_COLUMNS)
    for column in fatal_nan_columns:
        null_mask = frame[column].isna().to_numpy()
        if not null_mask.any():
            continue
        if column.endswith(nullable_suffixes):
            source_column = next(
                source
                for source in SOURCE_NULLABLE_COLUMNS
                if column.endswith(f"_{source}")
            )
            source_null_mask = frame[source_column].isna().to_numpy()
            if np.any(null_mask & ~source_null_mask):
                raise AssertionError(f"{name}: fatal NaN values in {column}")
        else:
            raise AssertionError(f"{name}: fatal NaN values in {column}")
    log(
        f"{name}: verified sorted unique IDs, ZERO inf, "
        "ZERO fatal NaN; raw and source-derived NaNs preserved"
    )


def _atomic_save_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp.parquet")
    frame.to_parquet(temporary, index=False, compression="snappy")
    temporary.replace(path)


def _verify_saved_parquet(path: Path, expected_rows: int) -> None:
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise AssertionError(f"{path.name}: saved row count mismatch")
    ids = pd.read_parquet(path, columns=["shipment_id"])["shipment_id"]
    if len(ids) != expected_rows or ids.duplicated().any():
        raise AssertionError(f"{path.name}: saved IDs are not unique")
    if not ids.is_monotonic_increasing:
        raise AssertionError(f"{path.name}: saved IDs are not sorted")


def main() -> None:
    started = time.time()
    np.random.seed(SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    combined = load_inputs()
    codes = _factorize_keys(combined)

    customer_columns = add_customer_aggregations(combined, codes["customer_id"])
    courier_columns = add_entity_aggregations(
        combined,
        "courier_id",
        codes["courier_id"],
        COURIER_COLUMNS,
        include_ratio=False,
    )
    hub_columns = add_entity_aggregations(
        combined,
        "hub_id",
        codes["hub_id"],
        HUB_COLUMNS,
        include_ratio=True,
    )
    pair_columns = add_pair_interactions(combined, codes)
    svd_columns = add_bipartite_svd(combined, codes)

    optimize_dtypes(combined)
    combined.sort_values("shipment_id", kind="mergesort", inplace=True)
    split = combined.pop("_split").to_numpy()
    train_indices = np.flatnonzero(split == 0)
    test_indices = np.flatnonzero(split == 1)
    train = combined.iloc[train_indices].copy()
    test = combined.iloc[test_indices].copy()
    train["target_idx"] = (
        train["status_penanganan"].map(CLASS_TO_IDX).astype(np.int8)
    )
    del combined, split, train_indices, test_indices, codes
    gc.collect()

    verify_matrix(train, "train_features_v4")
    verify_matrix(test, "test_features_v4")
    if len(train) != EXPECTED_TRAIN_ROWS or len(test) != EXPECTED_TEST_ROWS:
        raise AssertionError("Unexpected output row counts")
    if list(test.columns) != [column for column in train.columns if column != "target_idx"]:
        raise AssertionError("Output schemas differ beyond target_idx")

    log(
        f"Feature blocks: base+TE={train.shape[1] - len(customer_columns) - len(courier_columns) - len(hub_columns) - len(pair_columns) - len(svd_columns)}, "
        f"customer={len(customer_columns)}, courier={len(courier_columns)}, "
        f"hub={len(hub_columns)}, pairs={len(pair_columns)}, svd={len(svd_columns)}"
    )
    log(f"Saving train={train.shape} and test={test.shape}...")
    _atomic_save_parquet(train, TRAIN_OUT)
    _atomic_save_parquet(test, TEST_OUT)
    _verify_saved_parquet(TRAIN_OUT, EXPECTED_TRAIN_ROWS)
    _verify_saved_parquet(TEST_OUT, EXPECTED_TEST_ROWS)

    log(f"Saved {TRAIN_OUT} ({TRAIN_OUT.stat().st_size / 2**20:.1f} MiB)")
    log(f"Saved {TEST_OUT} ({TEST_OUT.stat().st_size / 2**20:.1f} MiB)")
    log(
        f"Stage 2 feature build finished in {time.time() - started:.2f}s "
        f"({(time.time() - started) / 60:.2f} min)"
    )


if __name__ == "__main__":
    main()
