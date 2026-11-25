# TUGAS EKSEKUSI: FASE 0 & FASE 1 (DATAVIDIA 11.0 - TASK 1)

**Nama Tim Resmi**: `ETS rata kiri, lomba rata kanan`  
**Nama File Notebook Resmi**: `ETS_rata_kiri_lomba_rata_kanan_Task1_Notebook.ipynb`  
**Python Environment**: `/home/rasyaarya/.venvs/ml/bin/python` (16 CPU threads, 19 GB RAM)  
**Partisi Data**: `/mnt/windows/datavidia_data` (Symlink ke `data/`)

---

## 1. Instruksi Kerja untuk OpenCode Worker

Anda bertindak sebagai **Worker Eksekutor**. Jalankan langkah-langkah teknis berikut secara deterministik dan buat file/skrip yang diminta.

### Langkah 1: Setup Direktori & Symlink Penyimpanan Aman (Hemat Disk `/`)
1. Buat folder di partisi besar Windows:
   ```bash
   mkdir -p /mnt/windows/datavidia_data/raw
   mkdir -p /mnt/windows/datavidia_data/processed
   mkdir -p /mnt/windows/datavidia_data/pip_cache
   ```
2. Di dalam direktori `/home/rasyaarya/lomba/datavidia/Datavidia_2026`:
   - Buat struktur folder proyek: `src/`, `notebooks/`, `submissions/`, `models/`, `tasks/`.
   - Buat symlink:
     ```bash
     ln -sf /mnt/windows/datavidia_data /home/rasyaarya/lomba/datavidia/Datavidia_2026/data
     ```
3. Cek sisa ruang disk di partisi root: `df -h /` (Pastikan sisa disk tetap $\ge 3.5$ GB).

### Langkah 2: Instalasi Paket Komputasi Kinerja Tinggi
Gunakan pip venv dengan cache diarahkan ke `/mnt/windows`:
```bash
/home/rasyaarya/.venvs/ml/bin/pip install --cache-dir /mnt/windows/datavidia_data/pip_cache \
  polars duckdb pyarrow lightgbm catboost xgboost optuna scipy
```

### Langkah 3: Unduh & Ekstrak Dataset Kompetisi
1. Unduh dataset menggunakan Kaggle CLI ke folder raw di `/mnt/windows`:
   ```bash
   /home/rasyaarya/.venvs/ml/bin/kaggle competitions download -c task-1-datavidia-11-0 -p /mnt/windows/datavidia_data/raw
   ```
2. Ekstrak file zip hasil unduhan:
   ```bash
   unzip -q -o /mnt/windows/datavidia_data/raw/task-1-datavidia-11-0.zip -d /mnt/windows/datavidia_data/raw/
   ```
3. Verifikasi struktur direktori:
   Pastikan terdapat:
   - `data/raw/train/`: `shipments.csv`, `scan_events.csv`, `route_segments.csv`, `invoices.csv`, `customers.csv`, `couriers.csv`, `hubs.csv`, `service_packages.csv`, `promotions.csv`.
   - `data/raw/test/`: 9 file CSV serupa.
   - `data/raw/sample_submission.csv`.

### Langkah 4: Tulis dan Eksekusi Skrip Forensic EDA (`src/eda_forensic.py`)
Tulis skrip Python modular menggunakan **Polars / DuckDB** di `src/eda_forensic.py` yang melakukan **5 Investigasi Forensik**:
1. **Investigasi 1: Skema, MD5 Hash & Adversarial Validation**:
   - Hitung jumlah baris & kolom ke-19 file CSV.
   - Bandingkan MD5 hash 5 tabel dimensi (`customers`, `couriers`, `hubs`, `service_packages`, `promotions`) antara `train/` dan `test/` untuk memastikan apakah benar-benar identik 100%.
   - Analisis rentang waktu pada `shipments.csv` (apakah split train vs test berbasis waktu atau acak?).
   - Hitung persentase overlap `customer_id`, `courier_id`, `origin_hub_id`, `dest_hub_id` antara `train` dan `test`.
   - Jalankan **Adversarial Validation cepat**: Latih LightGBM (100 trees, 5-fold) untuk memprediksi `is_test` (1 jika test, 0 jika train) pada fitur numerik/kategorikal `shipments.csv`. Laporkan ROC-AUC dan fitur paling prediktif penyebab drift (jika ada).
2. **Investigasi 2: Distribusi 7 Kelas Target**:
   - Hitung frekuensi absolut dan persentase setiap kelas pada `status_penanganan` di `train/shipments.csv`.
3. **Investigasi 3: Informative Missingness & Kardinalitas**:
   - Hitung korelasi pola `NULL` pada kolom-kolom penting terhadap 7 kelas target (misal: apakah ketiadaan scan/arrival time berkorelasi kuat dengan `klaim_hilang` atau `tertunda_operasional`?).
4. **Investigasi 4: Forensik Jejak `scan_events.csv` & `route_segments.csv`**:
   - Agregasi `scan_events`: Ambil kategori unik tipe scan, status scan, dan buat tabel kontingensi (crosstab) antara `last_scan_type` terhadap 7 kelas target.
   - Hitung rata-rata jumlah scan dan durasi scan per kelas target.
   - Agregasi `route_segments`: Hitung statistik jumlah segmen rute, moda transportasi, dan rasio segmen yang terselesaikan per kelas target.
5. **Investigasi 5: Forensik Finansial & Entitas (`invoices.csv`)**:
   - Cek pola nilai tagihan, biaya asuransi, potongan promo, dan status invoice per kelas target.

### Langkah 5: Buat Skema 5-Fold Stratified CV Baku (`SEED = 42`)
Di dalam `src/eda_forensic.py`, buat split 5-Fold Stratified K-Fold pada `train/shipments.csv`:
```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Simpan tabel: shipment_id, status_penanganan, fold (0 s.d. 4)
# Simpan ke data/processed/folds_5stratified_seed42.parquet
```

### Langkah 6: Dokumentasikan Laporan ke `EDA_REPORT.md`
Tulis seluruh temuan numerik, tabel distribusi, metrik Adversarial AUC, dan kesimpulan ke dalam:
`/home/rasyaarya/lomba/datavidia/Datavidia_2026/EDA_REPORT.md`.

---

## 2. Kriteria Keberhasilan (Acceptance Criteria)
1. `df -h /` membuktikan partisi root tetap aman ($> 3.5$ GB tersedia).
2. File `data/processed/folds_5stratified_seed42.parquet` terbentuk dengan jumlah baris sama persis dengan `train/shipments.csv` (~1.26 juta baris).
3. File `EDA_REPORT.md` terisi lengkap dengan angka faktual konkret dari dataset nyata.
4. Tidak ada perubahan git yang di-push ke remote.
