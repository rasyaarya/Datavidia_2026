# Datavidia 11.0 (Arkavidia) — Multi-Task Competition Repository

> **Tim**: `ETS rata kiri, lomba rata kanan`  
> **Kompetisi**: Arkavidia 11.0 / Datavidia 11.0 — Data Science Competition  
> **Repository Architecture**: Multi-Task Modular Structure  

---

## 📂 Struktur Repositori

Repositori ini dirancang secara modular untuk menampung seluruh tahapan dan task lomba Datavidia 11.0:

```text
Datavidia_2026/
├── task1/                                 # Task 1: Logistics Delivery Status Classification (Kaggle Comp 1)
│   ├── src/                               # Script pipeline pemrosesan data, fitur, training, & stacking
│   ├── notebooks/                         # Notebook mandiri kompetisi (reproducible offline inference)
│   ├── task1_final.ipynb                  # Notebook final Task 1
│   ├── hasil/                             # Folder hasil prediksi final Task 1
│   ├── tasks/                             # Spesifikasi arsitektur per fase eksperimen
│   ├── tests/                             # Unit tests & verifikasi integritas data
│   ├── logs/                              # Log eksekusi pelatihan & optimasi
│   ├── data -> /mnt/windows/datavidia_data# Symlink dataset Kaggle Task 1
│   ├── models -> ...                      # Symlink penyimpanan bobot model Task 1
│   ├── submissions -> ...                 # Symlink paket submission Task 1
│   ├── AGENTS.md                          # Aturan & protokol eksekusi Task 1
│   ├── EXPERIMENTS.md                     # Ledger lengkap seluruh eksperimen & perbandingan metrik
│   ├── PLAN.md                            # Rencana arsitektur & eksekusi Task 1
│   ├── EDA_REPORT.md                      # Laporan eksplorasi forensik & analisis DGP
│   └── README.md                          # Dokumentasi spesifik Task 1
│
├── task2/                                 # Task 2: Kaggle Comp 2 (Akan dibuat saat task 2 dirilis)
│
├── README.md                              # Dokumentasi repositori utama
└── .gitignore                             # Global multi-task gitignore
```

---

## 📌 Ringkasan Task

### [Task 1: Klasifikasi Status Pengiriman Paket Logistik](task1/README.md)
* **Target**: Mengklasifikasikan 7 status akhir pengiriman logistik (`status_penanganan`).
* **Metrik Evaluasi**: Unweighted Macro F1-Score.
* **Solusi Utama**: 
  - *LightGBM V6 Hilal-Fusion* (Unlabeled LOO, Empirical Bayes Shrinkage, Route Latents, Invoice Claims).
  - *Pure Clean Grand Stack (sub_07)*: 4 model diversitas (LightGBM V5 + LightGBM ExtraTrees + XGBoost Hist + LightGBM V6).
  - *Skor CV Terbaik*: **`0.62482`** (Macro F1) | *LogLoss*: **`0.79075`**.
  - *Public LB*: **`0.597`**.

### Task 2: (Akan Datang)
* Ruang kerja siap pakai di folder `task2/` saat instruksi dan dataset babak berikutnya dirilis.

---

## ⚙️ Lingkungan Komputasi & Dependensi
* **Python**: 3.12 (Virtualenv: `/home/rasyaarya/.venvs/ml`)
* **Pustaka Utama**: `polars`, `duckdb`, `pyarrow`, `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `scipy`
* **Deterministik**: Seluruh tahapan dipatok ketat pada `SEED = 42`.
