# ATURAN & PROTOKOL AGENT (DATAVIDIA 11.0 - TASK 1)

## 1. Pembagian Peran & Mode Eksekusi (Direct Antigravity Execution)
* **Antigravity (Sole Direct Architect & Executor)**:
  * Memegang kendali penuh strategi riset, data pipeline relasional (9 tabel), skema validasi (CV), desain fitur, audit data leakage, dan keputusan alokasi token submission.
  * Menulis dan memperbarui `PLAN.md`, `AGENTS.md`, dan `EXPERIMENTS.md`.
  * **EKSEKUSI LANGSUNG**: Menulis kode skrip di `src/`, mengeksekusi langsung di lingkungan `/home/rasyaarya/.venvs/ml` (16 CPU threads, 19 GB RAM), memonitor pelatihan, mengaudit artefak di setiap Go/No-Go gate, dan memaketkan hasil submission ke folder terisolasi `submissions/sub_<id>_<tag>/` tanpa delegasi OpenCode CLI.
* **OpenCode CLI (Standby / Inactive)**:
  * Berstatus standby/tidak digunakan untuk eksekusi selanjutnya guna memaksimalkan kecepatan dan menghilangkan latensi delegasi.
* **Human Operator (User)**:
  * Pemegang keputusan akhir (Human-in-the-Loop): menyetujui eksekusi rencana, mengunggah `submission.csv` ke Kaggle, dan mengonfirmasi nama tim resmi untuk penamaan file `<NamaTim>_Task1_Notebook.ipynb`.


---

## 2. Batasan Keras & Kepatuhan Aturan Resmi (Zero Tolerance)
Pelanggaran terhadap aturan ini berakibat **DISKUALIFIKASI**:

1. **NO AUTOML & NO LLM PREDICTION**: Dilarang keras menggunakan AutoGluon, LightAutoML, FLAML, H2O, TPOT, maupun LLM/GenAI untuk menghasilkan prediksi. Semua model (LightGBM, CatBoost, XGBoost, MLP/Tabular NN) wajib dikonfigurasi dan dilatih secara transparan.
2. **NO EXTERNAL DATA**: Dilarang menggunakan data eksternal di luar 9 tabel resmi kompetisi.
3. **NO TEST-SET PSEUDO LABELING**: Dilarang menggunakan prediksi pada `test/` sebagai label pelatihan tambahan.
4. **DETERMINISTIC REPRODUCIBILITY & SEEDING (ATURAN GUIDEBOOK #7)**:
   * Seluruh proses (split CV, feature sampling, training GBDT, optimasi threshold) wajib mematok `SEED = 42`.
   * Guidebook Babak Penyisihan Poin 7: *"Apabila terdapat dan terdeteksi perbedaan signifikan antara skor prediksi notebook dan skor Kaggle maka tim terkait dapat didiskualifikasi."*
   * Oleh karena itu, file `submission.csv` yang diunggah ke Kaggle **WAJIB 100% identik (byte-for-byte / exact label match)** dengan keluaran inferensi dari notebook `<NamaTim>_Task1_Notebook.ipynb`.
5. **ZERO DATA LEAKAGE**:
   * Segala bentuk target encoding, historical failure/claim rate per hub/kurir/pelanggan, imputasi statistik, dan optimasi threshold Macro F1 **wajib dihitung secara Out-of-Fold (OOF)** hanya dari split training fold.

---

## 3. Protokol Paket Submission & Reproducible Notebook (Folder Terisolasi)
Setiap kandidat submission **WAJIB** ditempatkan di dalam folder baru yang terisolasi di bawah `submissions/` dengan struktur baku berikut:

```text
Datavidia_2026/
└─ submissions/
   └─ sub_01_YYYYMMDD_<deskripsi_singkat>/
      ├─ <NamaTim>_Task1_Notebook.ipynb   # Notebook mandiri: penjelasan + kode training + mode offline inference
      ├─ submission.csv                   # File CSV siap unggah ke Kaggle
      ├─ models/                          # Bobot model terlatih (.txt, .cbm, .json, .pkl) + thresholds.json
      └─ verification_report.json         # Bukti audit: OOF Macro F1, per-class F1, distribusi prediksi, checksum match
```

### Syarat Wajib Sebelum Menggunakan Token Submission:
1. **OTORISASI EKSPLISIT USER & DISIPLIN WAKTU RESET KAGGLE (`00:00 UTC` = `07:00 WIB`) — ZERO TOLERANCE**:
   * **DILARANG SUBMIT OTOMATIS TANPA PERINTAH USER**: Agent **TIDAK BOLEH** melakukan `kaggle competitions submit` secara otomatis atas inisiatif sendiri. Eksekusi submit ke Kaggle **HANYA** boleh dilakukan jika User sudah memberikan perintah/persetujuan eksplisit untuk men-submit.
   * **Jam Reset Harian**: Kuota submission harian Kaggle (maksimal **3 token/hari**) di-reset tepat pada pukul **`00:00:00 UTC` (`07:00:00 WIB`)**. Token hari berjalan yang tidak dipakai sebelum `07:00:00 WIB` akan **HANGUS** dan tidak terakumulasi.
   * **Hard Cutoff Buffer (`06:30 WIB`) & Protokol Fallback (HANYA JIKA SUDAH DISURUH USER UNTUK OTOMASI SUBMIT)**: Apabila User **sudah memerintahkan** eksekusi/otomasi submit sebelum jam reset, maka seluruh proses unggah **WAJIB tereksekusi paling lambat pukul `06:30 WIB`** (H-30 menit sebelum reset). Sebelum memulai training model baru mendekati jam reset, Agent wajib menghitung estimasi durasi *worst-case* (5-fold XGBoost/CatBoost CPU dapat memakan waktu $>120$ menit). Jika User sudah menyuruh submit sebelum jam `07:00 WIB` dan pada pukul `06:30 WIB` model tambahan belum selesai, Agent dilarang menunggu melewati `07:00 WIB` dan wajib langsung memaketkan/men-submit model terbaik yang sudah siap. Namun jika User **belum** menyuruh submit, Agent cukup menyiapkan paket folder submission sampai siap dan **menunggu perintah User**.
2. **Offline Inference Ready**: Notebook harus memiliki saklar `TRAIN_MODE = False` (default saat diserahkan ke panitia) yang langsung memuat bobot dari `./models/` dan menghasilkan `submission.csv` tanpa melatih ulang dari awal (sesuai aturan Kaggle Datavidia), namun tetap menyertakan seluruh kode pemrosesan data, pembuatan fitur, dan pelatihan model secara lengkap dan jelas.
3. **Exact Reproduction Check**: Skrip verifikasi harus memastikan output inferensi notebook menghasilkan prediksi yang 100% sama dengan `submission.csv`.
4. **Sanity Check Format & Distribusi**:
   * Jumlah baris sama persis dengan `sample_submission.csv` (~345k baris), urutan `shipment_id` identik, `0` nilai NaN/null.
   * Seluruh prediksi berada dalam 7 kelas valid (`normal`, `konfirmasi_alamat`, `tertunda_operasional`, `gagal_antar_awal`, `retur_pengirim`, `rusak_perjalanan`, `klaim_hilang`).
   * Proporsi prediksi tiap kelas (khususnya `rusak_perjalanan` dan `klaim_hilang`) terkalibrasi dengan distribusi OOF terbaik.

---

## 4. Manajemen Disk, Memori & Lingkungan Eksekusi
* **Partisi Penyimpanan**:
  * Partisi root (`/`) hanya tersisa **4.3 GB** (JANGAN simpan dataset mentah atau file parquet besar di `/`).
  * Seluruh unduhan Kaggle (~1.47 GB CSV) dan intermediate parquet disimpan di `/mnt/windows/datavidia_data/` (92 GB tersedia) dan di-symlink ke `Datavidia_2026/data`.
* **Lingkungan Python**:
  * Gunakan `/home/rasyaarya/.venvs/ml/bin/python` (16 CPU threads, 19 GB RAM).
  * Instal paket komputasi cepat di venv tersebut: `polars`, `duckdb`, `pyarrow`, `lightgbm`, `catboost`, `xgboost`, `optuna`.
* **Git Safety**:
  * Jangan pernah melakukan `git push` tanpa perintah eksplisit dari User.
  * Pastikan `.gitignore` selalu memblokir `data/`, `*.csv`, `*.parquet`, dan file bobot model berukuran besar.
