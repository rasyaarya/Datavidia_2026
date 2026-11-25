# Task 1: Logistics Delivery Status Classification (Datavidia 11.0)

> **Kompetisi**: Arkavidia / Datavidia 11.0 (Babak Penyisihan)  
> **Target Metric**: Unweighted Macro F1-Score (7 Kelas)  
> **Target Kolom**: `status_penanganan` (`normal`, `konfirmasi_alamat`, `tertunda_operasional`, `gagal_antar_awal`, `retur_pengirim`, `rusak_perjalanan`, `klaim_hilang`)  

---

## 📂 Struktur Task 1

* `src/`: Seluruh skrip pipeline data, ekstraksi fitur V5/V6, pelatihan 5-fold model, stacking, dan pemaketan submission.
  - `build_base_v5.py`, `features_v5.py`: Pipeline fitur V5 bersih (466 fitur).
  - `build_v6_hilal_fusion.py`: Pipeline fitur V6 Hilal-Fusion (109 fitur laten: Unlabeled LOO, Empirical Bayes, Route Physics, Claims).
  - `train_lgbm_v5.py`, `train_lgbm_v5_et.py`: Pelatihan LightGBM standar & ExtraTrees.
  - `train_xgboost_v5.py`: Pelatihan XGBoost depth-wise hist.
  - `train_lgbm_v6.py`: Pelatihan LightGBM V6 Hilal-Fusion (Rekor CV: `0.62482`).
  - `stack_and_optimize_v5.py`: Pure Clean Stacking 4-model & kalibrasi threshold Powell.
  - `package_sub_07.py`: Packager mandiri dengan verifikasi byte-exact MD5 100%.
* `notebooks/`: Notebook mandiri kompetisi (`ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`).
* `task1_final.ipynb`: Notebook final pengumpulan task 1.
* `hasil/task1_final/`: Output prediksi akhir submission.
* `EXPERIMENTS.md`: Ledger lengkap hasil investigasi dari PROBE-01 hingga EXP-07.
* `PLAN.md`: Rencana arsitektur dan eksekusi bertahap.
* `EDA_REPORT.md`: Analisis forensik awal dan deteksi Gaussian distractor noise.
* `logs/`: Rekaman log eksekusi proses training dan optimasi.
