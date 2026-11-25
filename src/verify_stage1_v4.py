"""Independent disk-level verification for V4 Stage-1 artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TRAIN_BASE = PROCESSED / "base_train_v4.parquet"
TEST_BASE = PROCESSED / "base_test_v4.parquet"
TRAIN_TE = PROCESSED / "te_train_v4.parquet"
TEST_TE = PROCESSED / "te_test_v4.parquet"
OOF_PATH = PROCESSED / "oof_stage1_noid.npy"
TEST_PROBA_PATH = PROCESSED / "test_stage1_noid.npy"
METRICS_PATH = PROCESSED / "stage1_te_metrics.json"
SAMPLE_SUBMISSION = ROOT / "data" / "raw" / "sample_submission.csv"
REPORT_PATH = PROCESSED / "stage1_verification_report.json"

EXPECTED_TRAIN_ROWS = 1_243_617
EXPECTED_TEST_ROWS = 362_245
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
NOISE_COLUMNS = [
    "skor_prioritas_kirim",
    "indeks_rute_sekunder",
    "faktor_muatan_internal",
    "varian_cuaca_rute",
    "indeks_waktu_proses",
    "skor_kualitas_cek",
]
REQUIRED_BASE_COLUMNS = [
    "cust_notif",
    "cust_sub_bill",
    "prm_start_m",
    "prm_end_m",
    "prm_is_valid_month",
    "is_weekend",
    "is_fragile",
    "sc_n_device_types",
    "sc_cnt_dev_scanner",
    "sc_cnt_dev_pda",
    "sc_cnt_dev_gate",
    "sc_cnt_dev_manual",
    "sc_rate_dev_scanner",
    "sc_rate_dev_pda",
    "sc_rate_dev_gate",
    "sc_rate_dev_manual",
    "sc_first_event",
    "sc_last_event",
    "rt_s1_speed",
    "rt_s2_speed",
    "rt_s3_speed",
    "rt_s1_cost_per_km",
    "rt_s2_cost_per_km",
    "rt_s3_cost_per_km",
    "rt_last_seg_durasi",
    "rt_last_seg_speed",
    "inv_base_to_pkg_cost",
    "inv_days_diff",
    "damage_vs_fail_index",
    "lost_vs_return_when_claim",
    "cust_address_risk",
    "courier_risk_index",
    "hub_congestion_index",
    "hub_load_per_auto",
]
TE_B_COLUMNS = (
    [f"res_te_{entity}_{idx}" for entity in ("cust", "cour", "hub", "sum") for idx in range(7)]
    + [f"res_stage1_plus_te_{idx}" for idx in range(7)]
    + ["res_te_cust_l2"]
)
TE_C_COLUMNS = (
    [f"hcbm_cust_m2_{idx}" for idx in range(7)]
    + ["hcbm_cust_m2_entropy", "hcbm_cust_m2_max", "hcbm_cust_m2_var_sum", "hcbm_cust_m10_0"]
    + [f"hcbm_cust_m10_{idx}" for idx in range(1, 7)]
    + ["hcbm_cust_has_hist"]
    + [f"hcbm_cour_{idx}" for idx in range(7)]
    + ["hcbm_cour_entropy", "hcbm_cour_var_sum"]
    + [f"hcbm_hub_{idx}" for idx in range(7)]
    + ["hcbm_hub_entropy"]
    + [f"hcbm_{entity}_{idx}" for entity in ("package", "kota_asal", "kota_tujuan") for idx in range(7)]
    + [f"hcbm_composite_logodds_{idx}" for idx in range(7)]
)

DOMAIN_FORMULAS = {
    "damage_vs_fail_index": (pl.col("rt_avg_speed") / (pl.col("sc_avg_qual") + 0.1))
    * (1.0 + pl.col("is_fragile")),
    "lost_vs_return_when_claim": pl.col("inv_klaim_amt") / (pl.col("declared_value") + 1.0),
    "cust_address_risk": pl.col("flag_alamat_baru") * (10.0 - pl.col("cust_addr_qual")),
    "courier_risk_index": (100.0 - pl.col("cour_score")) * (1.0 + pl.col("cour_hazard")),
    "hub_congestion_index": pl.col("hub_dens") / (pl.col("hub_cap") + 0.1),
    "hub_load_per_auto": pl.col("hub_cap") / (pl.col("hub_auto") + 1.0),
    "inv_base_to_pkg_cost": pl.col("inv_base_amt") / (pl.col("pkg_biaya_dasar") + 1.0),
    "inv_days_diff": pl.col("inv_base_days") - pl.col("pkg_est_hari"),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def parquet_metadata(path: Path) -> tuple[int, list[str]]:
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty file: {path}")
    parquet = pq.ParquetFile(path)
    return parquet.metadata.num_rows, parquet.schema_arrow.names


def read_ids(path: Path) -> np.ndarray:
    return pl.read_parquet(path, columns=["shipment_id"])["shipment_id"].to_numpy()


def check_parquet(path: Path, expected_rows: int, required: list[str], forbidden: list[str]) -> list[str]:
    rows, columns = parquet_metadata(path)
    require(rows == expected_rows, f"{path.name}: expected {expected_rows} rows, got {rows}")
    missing = sorted(set(required) - set(columns))
    leaked = sorted(set(forbidden) & set(columns))
    require(not missing, f"{path.name}: missing columns {missing}")
    require(not leaked, f"{path.name}: leaked columns {leaked}")
    ids = read_ids(path)
    require(np.array_equal(ids, np.sort(ids)), f"{path.name}: shipment_id is not sorted")
    require(len(np.unique(ids)) == rows, f"{path.name}: shipment_id is not unique")
    return columns


def check_probability_array(path: Path, shape: tuple[int, int]) -> np.ndarray:
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty file: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    require(values.shape == shape, f"{path.name}: expected shape {shape}, got {values.shape}")
    require(values.dtype == np.float32, f"{path.name}: expected float32, got {values.dtype}")
    require(bool(np.isfinite(values).all()), f"{path.name}: contains NaN or infinite values")
    require(float(values.min()) >= -1e-8 and float(values.max()) <= 1.0 + 1e-8, f"{path.name}: probabilities outside [0, 1]")
    require(bool(np.allclose(values.sum(axis=1), 1.0, atol=1e-5)), f"{path.name}: rows do not sum to one")
    return values


def check_te(path: Path, expected_rows: int) -> tuple[list[str], np.ndarray]:
    columns = check_parquet(
        path,
        expected_rows,
        ["shipment_id"] + TE_B_COLUMNS + TE_C_COLUMNS,
        NOISE_COLUMNS,
    )
    numeric_columns = [name for name in columns if name != "shipment_id"]
    null_counts = pl.scan_parquet(path).select(pl.all().null_count()).collect().to_numpy()
    finite_flags = pl.scan_parquet(path).select(pl.col(numeric_columns).is_finite().all()).collect().to_numpy()
    require(not bool(null_counts.any()), f"{path.name}: null values found")
    require(bool(finite_flags.all()), f"{path.name}: non-finite values found")
    probabilities = pl.read_parquet(
        path, columns=[f"res_stage1_plus_te_{idx}" for idx in range(N_CLASSES)]
    ).to_numpy()
    require(bool(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)), f"{path.name}: corrected probabilities do not sum to one")
    return columns, probabilities


def check_domain_formulas(path: Path) -> dict[str, float]:
    selected = []
    for name, expression in DOMAIN_FORMULAS.items():
        selected.extend(
            [
                pl.col(name).cast(pl.Float32).alias(f"{name}__actual"),
                expression.cast(pl.Float32).alias(f"{name}__expected"),
            ]
        )
    frame = pl.scan_parquet(path).select(selected).collect()
    max_differences: dict[str, float] = {}
    for name in DOMAIN_FORMULAS:
        actual = frame[f"{name}__actual"].to_numpy()
        expected = frame[f"{name}__expected"].to_numpy()
        actual_nan, expected_nan = np.isnan(actual), np.isnan(expected)
        require(bool(np.array_equal(actual_nan, expected_nan)), f"{path.name}: null mask mismatch for {name}")
        actual_pos, expected_pos = np.isposinf(actual), np.isposinf(expected)
        actual_neg, expected_neg = np.isneginf(actual), np.isneginf(expected)
        require(bool(np.array_equal(actual_pos, expected_pos)), f"{path.name}: +inf mask mismatch for {name}")
        require(bool(np.array_equal(actual_neg, expected_neg)), f"{path.name}: -inf mask mismatch for {name}")
        finite = np.isfinite(actual)
        require(bool(np.allclose(actual[finite], expected[finite], rtol=2e-6, atol=1e-6)), f"{path.name}: formula mismatch for {name}")
        max_differences[name] = float(np.max(np.abs(actual[finite] - expected[finite]))) if finite.any() else 0.0
    return max_differences


def main() -> None:
    forbidden_base = NOISE_COLUMNS + [
        name for name in TE_B_COLUMNS + TE_C_COLUMNS if name not in REQUIRED_BASE_COLUMNS
    ]
    train_columns = check_parquet(TRAIN_BASE, EXPECTED_TRAIN_ROWS, REQUIRED_BASE_COLUMNS, forbidden_base)
    test_columns = check_parquet(TEST_BASE, EXPECTED_TEST_ROWS, REQUIRED_BASE_COLUMNS, forbidden_base)
    require(set(train_columns) == set(test_columns), "Base train/test schema mismatch")
    require(not any(name.startswith(("te_", "hcbm_", "res_te_", "res_stage1_plus_te_")) for name in train_columns), "Base contains target-encoding columns")

    train_ids = read_ids(TRAIN_BASE)
    test_ids = read_ids(TEST_BASE)
    sample_ids = pl.read_csv(SAMPLE_SUBMISSION, columns=["shipment_id"])["shipment_id"].to_numpy()
    require(bool(np.array_equal(np.sort(test_ids), np.sort(sample_ids))), "Test shipment_id set differs from sample_submission.csv")
    sample_order_matches = bool(np.array_equal(test_ids, sample_ids))
    require(bool(np.array_equal(read_ids(TRAIN_TE), train_ids)), "TE train shipment_id order mismatch")
    require(bool(np.array_equal(read_ids(TEST_TE), test_ids)), "TE test shipment_id order mismatch")

    train_folds = pl.read_parquet(TRAIN_BASE, columns=["fold"])["fold"]
    require(set(train_folds.unique().to_list()) == set(range(5)), "Training folds are not exactly 0..4")
    require(not bool(train_folds.null_count()), "Training fold contains nulls")
    test_folds = pl.read_parquet(TEST_BASE, columns=["fold"])["fold"]
    require(set(test_folds.unique().to_list()) == {-1}, "Test fold must be -1")

    train_te_columns, corrected_train = check_te(TRAIN_TE, EXPECTED_TRAIN_ROWS)
    test_te_columns, corrected_test = check_te(TEST_TE, EXPECTED_TEST_ROWS)
    require(set(train_te_columns) == set(test_te_columns), "TE train/test schema mismatch")
    require(bool(np.allclose(corrected_test.sum(axis=1), 1.0, atol=1e-5)), "Test corrected probabilities do not sum to one")

    oof = check_probability_array(OOF_PATH, (EXPECTED_TRAIN_ROWS, N_CLASSES))
    test_proba = check_probability_array(TEST_PROBA_PATH, (EXPECTED_TEST_ROWS, N_CLASSES))
    labels = pl.read_parquet(TRAIN_BASE, columns=["status_penanganan"])["status_penanganan"]
    require(set(labels.unique().to_list()) == set(CLASS_ORDER), "Unexpected target labels")
    target = labels.replace_strict(CLASS_ORDER, list(range(N_CLASSES)), return_dtype=pl.Int8).to_numpy()
    baseline_f1 = float(f1_score(target, oof.argmax(axis=1), average="macro"))
    corrected_f1 = float(f1_score(target, corrected_train.argmax(axis=1), average="macro"))
    improvement = corrected_f1 - baseline_f1
    require(improvement >= 0.03, f"F1 gate failed: {improvement:.6f} < 0.03")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ridge_metrics = metrics["residual_te"]
    require(abs(ridge_metrics["baseline_oof_macro_f1"] - baseline_f1) < 1e-12, "Metrics baseline F1 does not match disk recomputation")
    require(abs(ridge_metrics["residual_te_oof_macro_f1"] - corrected_f1) < 1e-12, "Metrics corrected F1 does not match disk recomputation")
    require(bool(ridge_metrics["gate_passed"]), "Saved metrics report gate failure")

    train_formula_diffs = check_domain_formulas(TRAIN_BASE)
    test_formula_diffs = check_domain_formulas(TEST_BASE)
    report = {
        "status": "passed",
        "seed": 42,
        "class_order": CLASS_ORDER,
        "rows": {"train": EXPECTED_TRAIN_ROWS, "test": EXPECTED_TEST_ROWS},
        "test_ids_match_sample_submission_set": True,
        "test_ids_match_sample_submission_order": sample_order_matches,
        "base_columns": len(train_columns),
        "te_columns": len(train_te_columns),
        "oof_shape": list(oof.shape),
        "test_proba_shape": list(test_proba.shape),
        "baseline_oof_macro_f1": baseline_f1,
        "residual_te_oof_macro_f1": corrected_f1,
        "macro_f1_improvement": improvement,
        "gate_threshold": 0.03,
        "gate_passed": improvement >= 0.03,
        "formula_max_abs_diff": {"train": train_formula_diffs, "test": test_formula_diffs},
        "artifact_sizes_bytes": {
            path.name: path.stat().st_size
            for path in (TRAIN_BASE, TEST_BASE, TRAIN_TE, TEST_TE, OOF_PATH, TEST_PROBA_PATH)
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
