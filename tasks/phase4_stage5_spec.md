# SPESIFIKASI EKSEKUSI: STAGE 5 (ISOLATED SUBMISSION PACKAGING & REPRODUCIBILITY AUDIT)

**Target Executor**: OpenCode Worker CLI  
**Environment**: `/home/rasyaarya/.venvs/ml/bin/python`  
**Working Directory**: `/home/rasyaarya/lomba/datavidia/Datavidia_2026`  

---

## 1. Tujuan Stage 5
1. Memaketkan seluruh hasil ke folder terisolasi:
   `Datavidia_2026/submissions/sub_05_20261125_v4_grand_stack/`
2. Membuat notebook mandiri `ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb` dengan switch `TRAIN_MODE = False` (default).
3. Melakukan eksekusi notebook offline inference untuk membuktikan **100.00% MD5 byte-exact match** dengan `submission.csv`.
4. Menyimpan bukti audit lengkap di `verification_report.json`.
5. **ATURAN MUTLAK**: DILARANG menjalankan `kaggle competitions submit`. Laporkan hasil dan BERHENTI.

---

## 2. Struktur Folder Paket Submission
```text
submissions/sub_05_20261125_v4_grand_stack/
├─ ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb
├─ submission.csv
├─ models/
│  ├─ lgbm_v4_fold_{0..4}.txt
│  ├─ lgbm_v4_div_fold_{0..4}.txt
│  ├─ xgb_v4_fold_{0..4}.json
│  ├─ cat_v4_fold_{0..4}.cbm
│  ├─ (opsional) mlp_v4_fold_{0..4}.pkl
│  └─ ensemble_config.json
└─ verification_report.json
```

---

## 3. Rincian Teknis `src/package_sub_05.py`
1. Re-align `submission.csv` dengan urutan `sample_submission.csv`:
   - Load `sample_submission.csv` (`data/raw/sample_submission.csv`).
   - Merge prediksi test berdasarkan `shipment_id`:
     `sub_df = sample_sub[['shipment_id']].merge(test_preds_df, on='shipment_id', how='left')`
   - Pastikan panjang 362,245 baris, 0 NaN, semua label valid 7 kelas.
2. Buat `ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`:
   - Berisi narasi metodologi lengkap, data loading, feature engineering logic, model architectures, dan mode inferensi offline.
   - Saat `TRAIN_MODE = False`:
     - Memuat model dari `./models/`
     - Menghitung prediksi pada test features
     - Menerapkan temperatur dan optimal multipliers
     - Menyimpan `submission_reproduced.csv`
     - Menguji `assert md5("submission_reproduced.csv") == md5("submission.csv")`.
3. Jalankan notebook via script Python (atau `nbconvert`) untuk memvalidasi eksekusi tanpa error.
4. Hitung metrik komparasi:
   - Distribusi kelas: `Train_GT%` vs `OOF_Tuned%` vs `Sub05_Test%` vs `Sub02_Test%`.
   - Tingkat kesamaan label (agreement rate) dengan `sub_02`:
     `agreement = (sub_05['status_penanganan'] == sub_02['status_penanganan']).mean()`
     Verifikasi berada di rentang wajar (84% – 93%).
5. Simpan `verification_report.json`.
