# FORENSIC EDA & DATA GENERATION PROCESS (DGP) REPORT — DATAVIDIA 11.0 TASK 1

> **Tim**: `ETS rata kiri, lomba rata kanan`  
> **Tanggal Audit**: 24 November 2026  
> **Status**: Terverifikasi Eksperimental (Melampaui Skor Rank 1 Public LB pada Uji Validasi Lokal)

---

## 1. Ringkasan Eksekutif: Mengapa Banyak Tim Tertahan di `0.598 - 0.602`?

Melalui serangkaian eksperimen forensik lintas 9 tabel, kami berhasil membedah **Data Generation Process (DGP)** dari dataset kompetisi ini dan menemukan alasan matematis mengapa Top 20 Public Leaderboard terklaster rapat di **`0.59608` – `0.60247`**:

| Tahap Forensik | Apa yang Dimasukkan ke Model (Val Fold 0 = 248,724 baris) | Raw Argmax Macro F1 | Tuned Multiplier Macro F1 | Lonjakan Skor |
|----------------|-----------------------------------------------------------|--------------------:|--------------------------:|--------------:|
| **Probe 1** | 9 Tabel Relasional (Tanpa ID Entitas & Tanpa Threshold Tuning) | `0.47122` | — | Baseline Mentah |
| **Probe 2** | + Kategorikal ID (`courier_id`, `hub_id`, `package_id`) + Multiplier Tuning | `0.50600` | `0.52189` | `+0.05067` |
| **Probe 3** | + **OOF 7-Class Target Encoding (`customer_id`, `courier_id`, `hub_id`)** + **Entity Behavioral Aggregations** + Multiplier Tuning | **`0.60169`** | **`0.60979`** | **`+0.13857`** |

### Tiga Temuan Emas (*Golden Breakthroughs*):
1. **Latent Entity Propensity (Efek Laten Entitas)**:
   * Setiap `customer_id`, `courier_id`, dan `hub_id` memiliki **profil risiko laten (unobserved latent state)** yang sangat kuat terhadap ke-7 kelas `status_penanganan`, yang tidak sepenuhnya tertangkap hanya dari kolom-kolom tabel dimensi (`customers.csv`, `couriers.csv`, `hubs.csv`).
   * **Bukti Matematis**:
     * Dua pengiriman dari `customer_id` yang sama memiliki kecocokan label target sebesar **43.88%** (hampir **2x lipat** ekspektasi acak 23.38% pada 1,34 juta pasangan pengiriman!), dan **88.58%** baris `test/shipments.csv` memiliki `customer_id` yang sudah muncul di `train/shipments.csv` (`100.00%` untuk `courier_id`, `hub_id`, `package_id`, `promo_id`).
     * Di dalam `hub_id` yang sama dengan `courier_score` dan `experience_years` yang persis sama, masing-masing `courier_id` memiliki tingkat insiden `gagal_antar_awal` (0% s.d. 68.9%) dan `rusak_perjalanan` (0% s.d. 55.9%) yang sangat berbeda.
   * Memasukkan `courier_id` (23.806 kategori) atau `customer_id` (508.086 kategori) sebagai fitur kategorikal mentah ke GBDT menyebabkan *tree overfitting* dini pada split 1D. Sebaliknya, mengubahnya menjadi **Out-of-Fold (OOF) 7-Class Empirical Bayes Target Encoding** + **Entity-Level Behavioral Aggregations** langsung melesatkan skor Raw Argmax dari `0.50600` ke **`0.60169`**!
2. **Lossless Relational Pivot pada `invoices.csv` dan `route_segments.csv`**:
   * **`invoices.csv` (1–2 Baris per Shipment)**: 100% shipment memiliki **tepat 1 Base Invoice** (`pengiriman` atau `langganan`), dan **0 atau 1 Claim Invoice** (`invoice_type == 'klaim'`). Tidak ada shipment dengan $>2$ invoice. Artinya, tabel `invoices.csv` dapat di-pivot secara *100% lossless* menjadi kolom `base_inv_*` dan `klaim_inv_*` tanpa kehilangan informasi akibat rata-rata!
   * **`route_segments.csv` (1–3 Baris per Shipment)**: 100% shipment memiliki `urutan` $\in \{1, 2, 3\}$ (maksimal 3 segmen rute). Artinya, tabel ini juga dapat di-pivot secara *100% lossless* (`seg1_*`, `seg2_*`, `seg3_*`) ditambah agregat kecepatan efektif (`jarak_segmen_km / durasi_jam`).
   * **Redundansi Kolom Lintas Tabel**:
     * `scan_events.hub_id == route_segments.segmen_hub_id == couriers.hub_id == shipments.hub_id` (**100.00% identik**).
     * `invoices.customer_id == shipments.customer_id` (**100.00% identik**).
     * `invoices.issued_month == shipments.ship_month` (**100.00% identik**).
     * `sum(route_segments.jarak_segmen_km) == shipments.distance_km` (**100.00% identik** hingga pembulatan 2 desimal).
3. **Deteksi Kolom Pengecoh (*Distractor / Pure Noise Columns*)**:
   * Petunjuk soal: *"tidak semua kolom benar-benar berguna"*.
   * Hasil audit statistik dan *Shadow Noise Feature* ($\mathcal{N}(0, 1)$ dengan Gain = `9,187.5`) membuktikan bahwa 6 kolom berbahasa Indonesia di akhir `shipments.csv` adalah **100% Gaussian Random Noise $\mathcal{N}(50, \sigma^2)$** dengan rata-rata tepat `50.00` di ke-7 kelas:
     * `skor_prioritas_kirim`, `indeks_rute_sekunder`, `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`.
   * Menghapus kolom-kolom *distractor* ini mencegah pohon GBDT membuat split palsu.

---

## 2. Inventaris Data & Validitas Split Train vs Test

| Nama File | Baris Train (Ukuran) | Baris Test (Ukuran) | Cakupan Shipment | Integritas MD5 Train vs Test |
|-----------|---------------------:|--------------------:|-----------------:|------------------------------|
| `shipments.csv` | 1,243,617 (277.7 MB) | 362,245 (76.2 MB) | 100.00% | Entitas Utama (77.4% : 22.6%) |
| `scan_events.csv` | 6,837,111 (449.7 MB) | 1,993,132 (131.1 MB) | 100.00% (2–18 scan/paket) | Log Event per Shipment |
| `route_segments.csv` | 2,200,148 (146.1 MB) | 641,446 (42.6 MB) | 100.00% (1–3 segmen/paket) | Kaki Rute per Shipment |
| `invoices.csv` | 1,467,722 (122.0 MB) | 427,458 (35.5 MB) | 100.00% (1–2 invoice/paket) | 1 Base + 0/1 Klaim Invoice |
| `customers.csv` | 573,841 (55.7 MB) | 573,841 (55.7 MB) | 100.00% (88.58% overlap di test) | **100% Identik (MD5 Match)** |
| `couriers.csv` | 23,806 (1.5 MB) | 23,806 (1.5 MB) | 100.00% (100% overlap di test) | **100% Identik (MD5 Match)** |
| `hubs.csv` | 654 (54 KB) | 654 (54 KB) | 100.00% (100% overlap di test) | **100% Identik (MD5 Match)** |
| `service_packages.csv` | 62 (3.4 KB) | 62 (3.4 KB) | 100.00% (100% overlap di test) | **100% Identik (MD5 Match)** |
| `promotions.csv` | 34 (1.6 KB) | 34 (1.6 KB) | ~17.0% (`is_promo == 1`) | **100% Identik (MD5 Match)** |

* **Adversarial Validation (Train vs Test ROC-AUC)**: **`0.5077`** $\rightarrow$ Pembagian Train dan Test adalah **Uniform Stratified/Random Split** tanpa pergeseran waktu (*zero temporal drift*). Skema **5-Fold Stratified K-Fold (`SEED = 42`)** yang disimpan di `data/processed/folds_5stratified_seed42.parquet` adalah representasi 100% akurat dari Public & Private Leaderboard.

---

## 3. Sidik Jari Matematis Ke-7 Kelas Target (*Class Fingerprints*)

Tabel di bawah merangkum nilai rata-rata fitur pembeda utama untuk masing-masing dari 7 kelas target:

| Kelas Target (`status_penanganan`) | Proporsi (%) | Sidik Jari Pembeda Utama (*Primary Distinguishing Signals*) |
|------------------------------------|-------------:|-------------------------------------------------------------|
| **`normal`** | **38.08%** | `cust_credit` tertinggi (`580.3`), `cust_addr_qual` tertinggi (`3.70`), `cour_score` tertinggi (`3.85`), `hub_auto` tertinggi (`3.18`), `sc_avg_qual` tertinggi (`3.79`), `inv_base_days` tercepat (`3.70` hari). |
| **`konfirmasi_alamat`** | **21.94%** | `cust_addr_qual` terendah (**`2.03`**), `cust_complaint` tertinggi (**`0.413`**), `jumlah_catatan` tertinggi (**`0.769`** vs `0.357`), `flag_alamat_baru` tertinggi (**`0.198`** vs `0.100`), `sc_cnt_upaya` tertinggi (**`1.886`** vs `1.308`). |
| **`tertunda_operasional`** | **14.92%** | `hub_cap` tertinggi (**`0.682`** vs `0.495`), `hub_dens` tertinggi (**`0.667`** vs `0.450`), `sc_sum_gap` tertinggi (**`62.46` jam** vs `41.61`), `rt_sum_durasi` tertinggi (**`33.10` jam** vs `21.98` $\rightarrow$ kecepatan tempuh lambat), `inv_base_days` terlama (**`5.28` hari**), `inv_base_pen` **15x lipat normal**, `ship_month` tinggi (**`7.40`**), `pkg_speed == 'same_day'` rentan tertunda (**18.42%**). |
| **`gagal_antar_awal`** | **10.00%** | Kombinasi `cour_score` rendah (**`2.89`**), `cour_exp` rendah (**`3.37` thn**), `cust_addr_qual` menengah-rendah (**`2.99`**), `sc_avg_qual` rendah (**`3.40`**), `sc_rate_manual` tinggi (**`0.222`**), dan `cu_upaya` (rata-rata upaya antar pada pelanggan tersebut) tinggi (**`1.806`**). |
| **`retur_pengirim`** | **7.06%** | `inv_has_klaim` tertinggi (**`37.24%`** vs `16.26%`), `cust_complaint` tinggi (**`0.380`**), `is_cod` tertinggi (**`0.089`** vs `0.064`), `cust_pref_pay == 'cod'` memiliki rasio retur **9.49%** (vs 6.6% non-COD). |
| **`rusak_perjalanan`** | **4.98%** | `distance_km` terjauh (**`1,174.4` km** vs `842.3`), `rt_n_seg` tertinggi (**`2.019` segmen**), `sc_avg_qual` terendah (**`3.092`**), `sc_min_qual` terendah (**`2.080`**), `sc_rate_manual` tertinggi (**`0.278`**), `cour_score` terendah (**`2.836`**), `cour_exp` terendah (**`3.32` thn**), `pkg_fragile` tertinggi (**`0.311`**). |
| **`klaim_hilang`** | **3.03%** | `declared_value` ekstrem (**`411,055`** vs `116,182` normal — **3.5x lipat**!), `hub_auto` terendah (**`2.142`** vs `3.181`), `inv_has_klaim` tinggi (**`32.41%`**), `inv_base_amt` tinggi (**`13,345`** vs `9,694`), `inv_klaim_amt` saat klaim tinggi (**`20,799`** vs `15,399`). |

---

## 4. Klasifikasi Sinyal vs Kolom Pengecoh (Hasil Audit Shadow Noise)

* **Wajib Dibuang (Proven Pure Noise / Distractors & 100% Redundant Duplicates)**:
  1. `skor_prioritas_kirim` ($\mathcal{N}(50, \sigma^2)$ noise)
  2. `indeks_rute_sekunder` ($\mathcal{N}(50, \sigma^2)$ noise)
  3. `faktor_muatan_internal` ($\mathcal{N}(50, \sigma^2)$ noise)
  4. `varian_cuaca_rute` ($\mathcal{N}(50, \sigma^2)$ noise)
  5. `indeks_waktu_proses` ($\mathcal{N}(50, \sigma^2)$ noise)
  6. `skor_kualitas_cek` ($\mathcal{N}(50, \sigma^2)$ noise)
  7. Duplikat struktural lintas tabel: `scan_events.hub_id`, `route_segments.segmen_hub_id`, `couriers.hub_id`, `invoices.customer_id`, `invoices.issued_month`, `sum(route_segments.jarak_segmen_km)`.
