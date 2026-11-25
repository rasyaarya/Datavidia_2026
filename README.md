# Datavidia 11.0 (Arkavidia) — Task 1: Shipment Status Classification

> **Tim**: `ETS rata kiri, lomba rata kanan`  
> **Kompetisi**: Arkavidia 11.0 / Datavidia 11.0 — Data Science Competition  
> **Metrik Evaluasi**: Unweighted Macro F1-Score (7 Kelas)  
> **Skor Terbaik Saat Ini**: 
> - **5-Fold Out-of-Fold (OOF) Macro F1**: `0.61473`
> - **Public Leaderboard (Kaggle)**: `0.59397` (Submisi #2)

---

## 📌 Ringkasan Proyek
Repositori ini berisi seluruh pipeline pemrosesan data, eksplorasi forensik, rekayasa fitur relasional, pemodelan ansambel (LightGBM & XGBoost), serta optimasi threshold keputusan khusus metrik Macro F1 untuk memprediksi nasib akhir pengiriman paket logistik (`status_penanganan`).

### 7 Kelas Target:
1. `normal` (38.08%)
2. `konfirmasi_alamat` (21.94%)
3. `tertunda_operasional` (14.92%)
4. `gagal_antar_awal` (10.00%)
5. `retur_pengirim` (7.06%)
6. `rusak_perjalanan` (4.98%)
7. `klaim_hilang` (3.03%)

---

## 📂 Struktur Repositori

```text
Datavidia_2026/
├── notebooks/
│   └── ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb  # Notebook utama kompetisi (reproducible & self-contained)
├── src/
│   ├── eda_forensic.py          # Script eksplorasi forensik & audit Gaussian distractor noise
│   ├── features.py              # Pipeline 6 blok fitur relasional (V2 Grand Ensemble)
│   ├── features_v3.py           # Pipeline fitur relasional lanjutan & audit LOO
│   ├── train_lgbm.py            # Training 5-Fold Stratified LightGBM
│   ├── train_xgboost.py         # Training 5-Fold Stratified XGBoost
│   ├── optimize_ensemble.py     # Optimasi bobot blend probabilitas & Nested OOF Multipliers
│   └── build_full_notebook.py   # Generator notebook resmi kompetisi
├── submissions/
│   ├── sub_01_20261124_grand_ensemble/
│   ├── sub_02_20261124_grand_ensemble_lgbm_xgb/            # Submisi terbaik (LB: 0.59397)
│   ├── sub_03_20261124_dgp_exact_v3/
│   └── sub_04_20261124_orthogonal_blend_v2_v3/
├── tasks/                       # Spesifikasi arsitektur per fase
├── EDA_REPORT.md                # Laporan detail Data Generation Process (DGP)
├── EXPERIMENTS.md              # Ledger & log komparasi seluruh eksperimen
├── PLAN.md                     # Grand master plan solusi
└── README.md
```

---

## 🚀 Panduan Eksekusi Notebook

Notebook utama [notebooks/ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb](notebooks/ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb) dilengkapi saklar `TRAIN_MODE`:
- **`TRAIN_MODE = False` (Default)**: Mode inferensi offline cepat (< 1 menit) yang memuat bobot model terlatih dari `./models/` dan menghasilkan file prediksi dengan verifikasi MD5 checksum byte-exact (`93005d252c365781951f7778fd1fefa8`).
- **`TRAIN_MODE = True`**: Menjalankan seluruh proses pelatihan end-to-end 5-Fold dari data mentah.

---

## ⚙️ Lingkungan Komputasi
- **Python**: 3.12 (Virtualenv: `/home/rasyaarya/.venvs/ml`)
- **Pustaka Utama**: `duckdb 2.0.1`, `polars 2.1.0`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `scikit-learn 1.9.1`
- **Seeding**: `SEED = 42` deterministik di seluruh tahapan.
