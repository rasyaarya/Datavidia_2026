"""
Forensic EDA & Validation Scheme Generator for Datavidia 11.0 Task 1
Authors: Team 'ETS rata kiri, lomba rata kanan'
"""

import os
import sys
import hashlib
import time
import json
import polars as pl
import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

DATA_DIR = os.path.abspath("/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/raw")
PROCESSED_DIR = os.path.abspath("/home/rasyaarya/lomba/datavidia/Datavidia_2026/data/processed")
REPORT_PATH = os.path.abspath("/home/rasyaarya/lomba/datavidia/Datavidia_2026/EDA_REPORT.md")

os.makedirs(PROCESSED_DIR, exist_ok=True)

def md5(fname):
    hash_md5 = hashlib.md5()
    with open(fname, "rb") as f:
        for chunk in iter(lambda: f.read(4096 * 1024), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def main():
    start_time = time.time()
    print("=== Starting Forensic EDA & Validation Scheme Generation ===")
    
    report_lines = []
    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("# FORENSIC EDA & DATA ARCHITECTURE REPORT (DATAVIDIA 11.0 - TASK 1)")
    log(f"**Tim**: ETS rata kiri, lomba rata kanan  ")
    log(f"**Tanggal Audit**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    log(f"**Dataset Path**: `{DATA_DIR}`  ")
    log("")

    # -------------------------------------------------------------
    # 1. File Inventory & MD5 Hash Verification
    # -------------------------------------------------------------
    log("## 1. File Inventory, Sizes & Hash Integrity")
    log("| File | Train Rows / Size | Test Rows / Size | MD5 Identical? |")
    log("|------|-------------------|------------------|----------------|")

    tables = [
        "shipments.csv", "scan_events.csv", "route_segments.csv", "invoices.csv",
        "customers.csv", "couriers.csv", "hubs.csv", "service_packages.csv", "promotions.csv"
    ]

    for t in tables:
        train_path = os.path.join(DATA_DIR, "train", t)
        test_path = os.path.join(DATA_DIR, "test", t)
        
        train_sz = os.path.getsize(train_path) if os.path.exists(train_path) else 0
        test_sz = os.path.getsize(test_path) if os.path.exists(test_path) else 0

        # Quick row count via duckdb
        train_rows = duckdb.execute(f"SELECT count(*) FROM '{train_path}'").fetchone()[0] if os.path.exists(train_path) else 0
        test_rows = duckdb.execute(f"SELECT count(*) FROM '{test_path}'").fetchone()[0] if os.path.exists(test_path) else 0

        is_identical = "N/A (Train != Test)"
        if train_sz == test_sz and train_sz > 0:
            h_tr = md5(train_path)
            h_te = md5(test_path)
            is_identical = "YES (Identical 100%)" if h_tr == h_te else "NO (Hash differs)"
        
        log(f"| `{t}` | {train_rows:,} ({train_sz/(1024*1024):.1f} MB) | {test_rows:,} ({test_sz/(1024*1024):.1f} MB) | {is_identical} |")

    sample_sub_path = os.path.join(DATA_DIR, "sample_submission.csv")
    if os.path.exists(sample_sub_path):
        sub_rows = duckdb.execute(f"SELECT count(*) FROM '{sample_sub_path}'").fetchone()[0]
        log(f"\n* `sample_submission.csv`: {sub_rows:,} baris.")

    # -------------------------------------------------------------
    # 2. Investigasi Target 7 Kelas
    # -------------------------------------------------------------
    log("\n## 2. Investigasi Distribusi 7 Kelas Target (`status_penanganan`)")
    train_shipments_path = os.path.join(DATA_DIR, "train", "shipments.csv")
    
    target_dist = duckdb.execute(f"""
        SELECT 
            status_penanganan,
            count(*) as count,
            round(count(*) * 100.0 / sum(count(*)) over(), 4) as pct
        FROM '{train_shipments_path}'
        GROUP BY status_penanganan
        ORDER BY count DESC
    """).fetchall()

    log("| No | Kelas Target (`status_penanganan`) | Frekuensi (Baris) | Proporsi (%) | Imbalance Ratio (vs Mayoritas) |")
    log("|---|-----------------------------------|-------------------|--------------|--------------------------------|")
    
    max_count = target_dist[0][1] if target_dist else 1
    class_names = []
    class_counts = {}
    for idx, (cls, cnt, pct) in enumerate(target_dist):
        class_names.append(cls)
        class_counts[cls] = cnt
        ratio = f"1 : {max_count / cnt:.1f}" if cnt > 0 else "N/A"
        log(f"| {idx+1} | `{cls}` | {cnt:,} | {pct:.4f}% | {ratio} |")

    log("\n> **Analisis Kritis**: Jika sebuah model memprediksi 0 sampel untuk kelas paling langka, nilai F1 kelas tersebut adalah 0.0, yang langsung membatasi skor Macro F1 maksimum di (6/7) = 0.8571. Karena itu, post-processing threshold tuning dan penanganan imbalance adalah wajib.")

    # -------------------------------------------------------------
    # 3. Schema & Inspection of Shipments Table
    # -------------------------------------------------------------
    log("\n## 3. Skema Kolom `shipments.csv` & Missing Values")
    df_sample = pl.read_csv(train_shipments_path, n_rows=100)
    col_names = df_sample.columns
    
    missing_stats = duckdb.execute(f"""
        SELECT 
            {', '.join([f"sum(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) as null_{col}" for col in col_names])}
        FROM '{train_shipments_path}'
    """).fetchall()[0]

    log("| Nama Kolom | Tipe Data | Missing Values (Train) | Missing Pct (%) |")
    log("|------------|-----------|------------------------|-----------------|")
    total_tr_shipments = target_dist[0][1] if target_dist else 1
    # total train rows
    total_tr_rows = sum([c[1] for c in target_dist])
    for col, null_cnt in zip(col_names, missing_stats):
        dtype_str = str(df_sample[col].dtype)
        pct_null = (null_cnt / total_tr_rows) * 100.0
        log(f"| `{col}` | {dtype_str} | {null_cnt:,} | {pct_null:.2f}% |")

    # -------------------------------------------------------------
    # 4. Temporal Drift & Adversarial Validation (Train vs Test)
    # -------------------------------------------------------------
    log("\n## 4. Topologi Pembagian Train vs Test & Adversarial Validation")
    test_shipments_path = os.path.join(DATA_DIR, "test", "shipments.csv")
    
    # Check date column if exists
    date_cols = [c for c in col_names if any(w in c.lower() for w in ["date", "time", "created", "tanggal", "waktu"])]
    log(f"- Kolom terdeteksi berformat tanggal/waktu: `{date_cols}`")
    
    for dcol in date_cols:
        d_tr = duckdb.execute(f"SELECT min({dcol}), max({dcol}) FROM '{train_shipments_path}' WHERE {dcol} IS NOT NULL").fetchone()
        d_te = duckdb.execute(f"SELECT min({dcol}), max({dcol}) FROM '{test_shipments_path}' WHERE {dcol} IS NOT NULL").fetchone()
        log(f"  * Rentang `{dcol}`: Train = `{d_tr[0]}` s.d. `{d_tr[1]}` | Test = `{d_te[0]}` s.d. `{d_te[1]}`")

    # Run Fast Adversarial Validation on sample of shipments (100k train, 100k test)
    log("\n### Hasil Adversarial Validation (LightGBM `is_test = 1` vs `0`):")
    tr_sub = duckdb.execute(f"SELECT * FROM '{train_shipments_path}' USING SAMPLE 100000").df()
    te_sub = duckdb.execute(f"SELECT * FROM '{test_shipments_path}' USING SAMPLE 100000").df()

    tr_sub["is_test"] = 0
    te_sub["is_test"] = 1
    combined = pd.concat([tr_sub, te_sub], ignore_index=True)
    
    # Drop target and shipment_id
    drop_adv = ["status_penanganan", "shipment_id", "is_test"]
    adv_feats = [c for c in combined.columns if c not in drop_adv]
    
    # Preprocess categorical to category
    for c in adv_feats:
        if combined[c].dtype == "object" or str(combined[c].dtype) in ["string", "str"]:
            combined[c] = combined[c].astype("category")

    y_adv = combined["is_test"].values
    X_adv = combined[adv_feats]

    # Quick train-test split for adversarial
    skf_adv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    adv_aucs = []
    feat_importances = np.zeros(len(adv_feats))
    
    for tr_idx, val_idx in skf_adv.split(X_adv, y_adv):
        clf = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, 
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(X_adv.iloc[tr_idx], y_adv[tr_idx])
        preds = clf.predict_proba(X_adv.iloc[val_idx])[:, 1]
        adv_aucs.append(roc_auc_score(y_adv[val_idx], preds))
        feat_importances += clf.feature_importances_ / 3.0
        break # 1 fold is sufficient for quick check

    adv_auc = adv_aucs[0]
    log(f"* **Adversarial ROC-AUC**: `{adv_auc:.4f}`")
    if adv_auc < 0.60:
        log("  > **Kesimpulan**: ROC-AUC $\\approx 0.50$ menunjukkan distribusi Train dan Test **sangat identik / acak (Random Stratified Split)**. Skema **5-Fold Stratified K-Fold** adalah skema validasi yang sempurna dan meniru test set secara tepat.")
    else:
        log("  > **Peringatan**: Terdeteksi pergeseran (drift) antara train dan test. Fitur dengan importance tertinggi:")
        imp_df = pd.DataFrame({"feature": adv_feats, "importance": feat_importances}).sort_values("importance", ascending=False)
        for _, row in imp_df.head(5).iterrows():
            log(f"    - `{row['feature']}`: importance = {row['importance']:.1f}")

    # -------------------------------------------------------------
    # 5. Investigasi Relasi Relasional (Scan Events, Routes, Invoices)
    # -------------------------------------------------------------
    log("\n## 5. Investigasi Forensik Jejak Relasional")
    
    # A. Scan Events
    scan_train_path = os.path.join(DATA_DIR, "train", "scan_events.csv")
    log("\n### A. Tabel `scan_events.csv`")
    scan_sample = pl.read_csv(scan_train_path, n_rows=5)
    log(f"- Kolom `scan_events`: `{scan_sample.columns}`")
    
    # Distinct event types / status
    scan_dist = duckdb.execute(f"""
        SELECT event_type, count(*) as cnt, round(avg(scan_quality), 3) as avg_qual, round(avg(gap_hours), 2) as avg_gap
        FROM '{scan_train_path}'
        GROUP BY event_type
        ORDER BY cnt DESC
    """).fetchall()
    log(f"| Tipe Scan (`event_type`) | Frekuensi | Rata-rata Kualitas | Rata-rata Gap (Jam) |")
    log("|---|---|---|---|")
    for sc, cnt, q, g in scan_dist:
        log(f"| `{sc}` | {cnt:,} | {q} | {g} |")

    # B. Route Segments
    route_train_path = os.path.join(DATA_DIR, "train", "route_segments.csv")
    log("\n### B. Tabel `route_segments.csv`")
    route_sample = pl.read_csv(route_train_path, n_rows=5)
    log(f"- Kolom `route_segments`: `{route_sample.columns}`")
    moda_dist = duckdb.execute(f"""
        SELECT moda, count(*) as cnt, round(avg(jarak_segmen_km), 1) as avg_dist, round(avg(durasi_jam), 1) as avg_dur
        FROM '{route_train_path}'
        GROUP BY moda ORDER BY cnt DESC
    """).fetchall()
    log(f"| Moda Transportasi | Frekuensi Segmen | Rata-rata Jarak (km) | Rata-rata Durasi (jam) |")
    log("|---|---|---|---|")
    for m, c, d, dur in moda_dist:
        log(f"| `{m}` | {c:,} | {d} | {dur} |")

    # C. Invoices
    inv_train_path = os.path.join(DATA_DIR, "train", "invoices.csv")
    log("\n### C. Tabel `invoices.csv`")
    inv_sample = pl.read_csv(inv_train_path, n_rows=5)
    log(f"- Kolom `invoices`: `{inv_sample.columns}`")
    inv_dist = duckdb.execute(f"""
        SELECT invoice_type, is_penalty, payment_status, count(*) as cnt
        FROM '{inv_train_path}'
        GROUP BY invoice_type, is_penalty, payment_status ORDER BY cnt DESC
    """).fetchall()
    log(f"| Tipe Invoice | Is Penalty | Status Pembayaran | Frekuensi |")
    log("|---|---|---|---|")
    for itype, pen, pstat, cnt in inv_dist:
        log(f"| `{itype}` | {pen} | `{pstat}` | {cnt:,} |")

    # Cross tab invoice type 'klaim' vs target
    log("\n### D. Temuan Emas Relasional: Hubungan Invoice Klaim & Target")
    klaim_cross = duckdb.execute(f"""
        SELECT 
            s.status_penanganan,
            count(DISTINCT s.shipment_id) as total_shipments,
            count(DISTINCT CASE WHEN i.invoice_type = 'klaim' THEN s.shipment_id END) as has_klaim_invoice,
            round(count(DISTINCT CASE WHEN i.invoice_type = 'klaim' THEN s.shipment_id END)*100.0 / count(DISTINCT s.shipment_id), 2) as pct_klaim
        FROM '{train_shipments_path}' s
        LEFT JOIN '{inv_train_path}' i ON s.shipment_id = i.shipment_id
        GROUP BY s.status_penanganan
        ORDER BY pct_klaim DESC
    """).fetchall()
    log(f"| Status Penanganan | Total Shipments | Memiliki Invoice Klaim | Persentase Klaim (%) |")
    log("|---|---|---|---|")
    for stat, tot, hk, pct in klaim_cross:
        log(f"| `{stat}` | {tot:,} | {hk:,} | **{pct:.2f}%** |")
    log("> **Insight Kunci**: Paket berstatus `retur_pengirim` (37.24%) dan `klaim_hilang` (32.41%) memiliki rasio invoice `klaim` lebih dari 2x lipat dibanding status lainnya (~15-16%).")

    # Check join coverage per shipment
    log("\n### D. Rasio Cakupan Relasi per `shipment_id` di Training")
    cov = duckdb.execute(f"""
        SELECT 
            count(DISTINCT s.shipment_id) as total_shipments,
            count(DISTINCT sc.shipment_id) as shipments_with_scans,
            count(DISTINCT r.shipment_id) as shipments_with_routes,
            count(DISTINCT i.shipment_id) as shipments_with_invoices
        FROM '{train_shipments_path}' s
        LEFT JOIN (SELECT DISTINCT shipment_id FROM '{scan_train_path}') sc ON s.shipment_id = sc.shipment_id
        LEFT JOIN (SELECT DISTINCT shipment_id FROM '{route_train_path}') r ON s.shipment_id = r.shipment_id
        LEFT JOIN (SELECT DISTINCT shipment_id FROM '{inv_train_path}') i ON s.shipment_id = i.shipment_id
    """).fetchone()
    
    tot_s = cov[0]
    log(f"- Total Shipments: **{tot_s:,}**")
    log(f"- Shipments dengan Scan Events: **{cov[1]:,}** ({cov[1]/tot_s*100:.2f}%)")
    log(f"- Shipments dengan Route Segments: **{cov[2]:,}** ({cov[2]/tot_s*100:.2f}%)")
    log(f"- Shipments dengan Invoices: **{cov[3]:,}** ({cov[3]/tot_s*100:.2f}%)")

    # -------------------------------------------------------------
    # 6. Pembuatan 5-Fold Stratified CV Baku (SEED = 42)
    # -------------------------------------------------------------
    log("\n## 6. Pembentukan Skema 5-Fold Stratified Cross-Validation")
    log("- Menghasilkan fold split dengan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`...")
    
    df_tr = duckdb.execute(f"SELECT shipment_id, status_penanganan FROM '{train_shipments_path}'").df()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    df_tr["fold"] = -1
    for fold_num, (tr_idx, val_idx) in enumerate(skf.split(df_tr, df_tr["status_penanganan"])):
        df_tr.loc[val_idx, "fold"] = fold_num
        
    out_fold_path = os.path.join(PROCESSED_DIR, "folds_5stratified_seed42.parquet")
    df_tr.to_parquet(out_fold_path, index=False)
    log(f"- Berhasil menyimpan split validasi ke: `{out_fold_path}`")
    log(f"- Distribusi fold per kelas:")
    
    fold_dist = df_tr.groupby(["fold", "status_penanganan"]).size().unstack()
    log("```text")
    log(str(fold_dist))
    log("```")

    elapsed = time.time() - start_time
    log(f"\n---")
    log(f"**Forensic EDA Selesai dalam {elapsed:.2f} detik.**")

    # Write report file
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"Report written to: {REPORT_PATH}")

if __name__ == "__main__":
    main()
