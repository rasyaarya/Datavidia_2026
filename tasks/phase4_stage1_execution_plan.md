# Stage 1 Base V4 dan Advanced Target Encoding: Implementation Plan

**Goal:** Membangun base table V4 deterministik serta tiga blok TE OOF, lalu membuktikan gate Macro F1 residual TE minimal +0,03.

**Architecture:** DuckDB membangun pivot relasional train/test yang diurutkan berdasarkan `shipment_id`. LightGBM 5-fold menghasilkan probabilitas Stage-1 tanpa ID entitas. Residual dipetakan melalui sparse ridge CG paralel dan hierarchical Dirichlet-Multinomial yang seluruhnya dihitung OOF untuk train dan dari 100% train untuk test.

**Tech Stack:** Python, DuckDB, pandas, NumPy, SciPy, scikit-learn, LightGBM, PyArrow.

**Spec:** `tasks/phase4_stage1_spec.md`

## Global Constraints

- Venv: `/home/rasyaarya/.venvs/ml/bin/python`; working directory `Datavidia_2026`.
- `SEED = 42`; gunung fold existing `folds_5stratified_seed42.parquet`.
- Output hanya di `data/processed/`; jangan mengubah artefak baseline atau submission.
- Train = 1.243.617 baris; test = 362.245 baris; keduanya strictly sorted oleh `shipment_id`.
- Enam kolom Gaussian noise tidak boleh masuk base table.
- Train TE strictly OOF; test TE hanya dari 100% train. Tidak ada test pseudo-labeling.
- Ridge memakai vektor penalty diagonal tetap per entitas: customer=3, courier=10, hub=20, package=30. Ini bukan empat kandidat lambda.
- CG wajib memakai `scipy.sparse.linalg.cg(A, rhs, rtol=1e-5, maxiter=150)` dengan tujuh rhs diselesaikan melalui `ThreadPoolExecutor`.
- CG memakai preconditioner Jacobi `M = diag(1 / diag(A))`. Matriks, rhs, `rtol`, dan `maxiter` tetap sesuai spesifikasi; preconditioner hanya mempercepat konvergensi.
- Gate: Macro F1 `res_stage1_plus_te` >= Macro F1 `oof_stage1_noid` + 0,03.

## Assumptions

- “Seluruh kolom V2/V3” berarti seluruh fitur relasional dan derived non-target sampai contextual ratios. Kolom `te_*`, within-split customer aggregates, dan entity behavioral aggregates V3 tidak disalin karena termasuk target-derived atau dibangun ulang pada Stage 2.
- `is_fragile` pada formula spesifikasi dipetakan dari `shipments.fragility_flag`.
- Skema resmi tidak memiliki `shipment_date` maupun `order_date`. Karena itu `ship_month`, `ship_dow`, `ship_hour`, dan `order_to_ship_hours` yang sudah tersedia dipertahankan; `ship_day` tidak dapat dihitung tanpa mengarang data.
- Nama TE city/package yang tidak dirinci memakai `hcbm_package_*`, `hcbm_kota_asal_*`, dan `hcbm_kota_tujuan_*`.
- Formula domain interaction yang tertulis di spesifikasi Stage 1 mengoverride formula V3 untuk nama kolom yang sama. Formula V3 lain dipertahankan.

## Review Focus

- Duplikasi atau kehilangan baris akibat join: verifikasi count, uniqueness, dan urutan `shipment_id`.
- Kebocoran target dari fitur base: tolak kolom `te_*`, target, status, fold, serta ID entitas dari fitur Stage-1.
- Urutan probabilitas kelas: gunakan urutan immutable yang sama dengan V3 dan verifikasi `predict_proba` tujuh kolom.
- Salah perataan OOF/test: verifikasi shape, finite values, row sums, dan kecocokan `shipment_id` saat merge.
- Sistem sparse ridge tidak konvergen atau salah perataan efek entitas: simpan info CG, verifikasi residual sistem, normalisasi probabilitas, dan gate F1 aktual.

---

### Task 1: Base table V4

**Files:**
- Create: `src/build_base_v4.py`
- Produce: `data/processed/base_train_v4.parquet`, `data/processed/base_test_v4.parquet`

- [x] Bangun SQL train/test dengan pivot scan, route, invoice, master joins, derived features, dan `ORDER BY s_base.shipment_id`.
- [x] Verifikasi count tepat, ID unik dan sorted, noise columns absent, kolom wajib hadir, serta tidak ada target encoding/entity aggregation V3.

### Task 2: Stage-1 LightGBM dan residual

**Files:**
- Create: `src/build_te_v4.py`
- Produce: `data/processed/oof_stage1_noid.npy`, `data/processed/test_stage1_noid.npy`

- [x] Latih lima fold dengan parameter spesifikasi, tanpa early stopping tambahan yang mengubah `n_estimators=900`.
- [x] Verifikasi shape, finite values, row sums, Macro F1, dan residual float32 `Y_onehot - P_oof`.

### Task 3: Sparse Ridge residual TE

**Files:**
- Modify: `src/build_te_v4.py`
- Produce: kolom `res_*` pada TE tables

- [x] Bangun vocabulary train+test, CSR `Z`, dan ridge penalties 3/10/20/30.
- [x] Untuk lima fold dan full-train, susun `A`, solve tujuh kelas paralel dengan `ThreadPoolExecutor`, ekstrak efek customer/courier/hub/package, dan normalisasi `res_stage1_plus_te`.
- [x] Hitung dan simpan Macro F1 baseline serta residual TE; gagal dengan jelas jika kenaikan < 0,03.

### Task 4: Hierarchical CBM TE

**Files:**
- Modify: `src/build_te_v4.py`
- Produce: `data/processed/te_train_v4.parquet`, `data/processed/te_test_v4.parquet`

- [x] Hitung priors dan posteriors strictly OOF dengan smoothing 50/20/2/10 sesuai spesifikasi.
- [x] Tambahkan entropy, variance, history flag, composite log-odds, lalu gabungkan dengan blok residual dan `shipment_id`.

### Task 5: End-to-end verification

**Files:**
- Verify: seluruh enam artefak wajib dan skema TE

- [x] Jalankan kedua skrip dengan venv yang ditentukan.
- [x] Verifikasi ulang dari disk: count, sorting, shapes, dtypes, finite values, probability sums, no leakage columns, OOF feature coverage, F1 gate, dan konsistensi train/test schema.

## Execution Status

- Base builder selesai: train 1.243.617 baris, test 362.245 baris, 215 kolom per split; ID unik dan sorted.
- Smoke test lolos: 207 fitur Stage-1, 32 kategorikal; ridge CG paralel, efek entitas per kelas, efek test, dan hierarchical CBM diuji pada data sintetis.
- Pipeline TE penuh dijalankan pada 24 Nov 2026. Percobaan pertama berhenti oleh timeout 60 menit setelah fold 0–2 selesai, tanpa error model.
- Checkpoint per fold ditambahkan ke `src/build_te_v4.py`; uji sintetis memastikan fold tersimpan dapat dipulihkan dan hasil OOF/test identik.
- Pipeline TE penuh dijalankan ulang dengan batas waktu empat jam. Gate F1 dan verifikasi disk belum dinyatakan lulus sebelum proses selesai.
- Stage-1 OOF selesai: Macro F1 0,490081. CG tanpa preconditioner gagal konvergen pada 20/42 sistem uji; preconditioner Jacobi membuat 42/42 konvergen di bawah `rtol=1e-5` tanpa mengubah batas 150 iterasi. Regresi test `tests/test_ridge_solver.py` lulus.
- Verifikasi metrik sempat gagal karena `gate_passed` dibaca dari root metrics, padahal berada di `metrics["residual_te"]`. Akar masalah diperbaiki dan regresi test `tests/test_verify_outputs.py` lulus.
- Pipeline TE penuh selesai dalam 42,13 detik dari checkpoint. Macro F1 baseline 0,490081; residual TE 0,526683; kenaikan +0,036602, sehingga gate +0,03 lulus.
- Verifikasi independen `src/verify_stage1_v4.py` lulus untuk enam artefak wajib, 215 kolom base, 100 kolom TE, ID unik/sorted, finite values, probability sums, formula domain, dan konsistensi train/test. Laporan tersimpan di `data/processed/stage1_verification_report.json`.
- `sample_submission.csv` memakai urutan ID yang berbeda dari urutan sorted pada base test, tetapi kumpulan ID-nya identik. Saat submission dibuat nanti, prediksi wajib direindex ke urutan `sample_submission.csv`; base test tetap sorted sesuai spesifikasi.
