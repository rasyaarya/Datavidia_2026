# Rencana Eksperimen — Datavidia 11.0 Task 1 (`status_penanganan`)

Dibuat 23 Nov 2026. Baseline = base model di `datavidia-1.ipynb`:
LightGBM 3-fold, 189 fitur, **CV OOF macro-F1 0.508 (0.510 dengan pengali kelas)**, **LB ≈ 0.40**.

## Ringkasan

1. Selisih 0.11 antara CV dan LB **tidak bisa dijelaskan oleh data maupun pipeline**. Train dan test terdistribusi sama,
   pipeline konsisten, dan model "melihat" test persis seperti train. Kalau label test mengikuti pola train, skor test
   seharusnya ≈ 0.51. Jadi langkah pertama adalah **memverifikasi skornya** (Fase 0), bukan langsung mengganti model.
2. Model memberi **11% gain ke dua kolom noise murni** (`kota_asal`, `kota_tujuan`), dan masih ada ±25 kolom lain tanpa
   sinyal. Membuang 8 kolom noise yang paling jelas sudah terbukti menaikkan macro-F1 **+0.008** di harness (§1a), jadi
   ini perbaikan pertama yang pasti. Efeknya ke CV dan LB sama besar, jadi ini bukan penyebab gap.
3. Sinyal nyata terkonsentrasi di ±20 kolom (lihat §2). Di luar +0.008 dari pembersihan, perkiraan saya (belum
   diukur) feature engineering + tuning + ensemble hanya menambah sekitar **+0.005 s.d. +0.02** macro-F1. Data ini tampak
   sintetis dengan noise label besar, dan model sudah menangkap sinyal utamanya. Lompatan besar hanya mungkin kalau
   penyebab gap LB ketemu.

---

## 1. Diagnosis yang sudah dijalankan

| Cek | Hasil | Kesimpulan |
|---|---|---|
| Format `submission.csv` | 362.245 baris, urutan ID = `sample_submission`, 7 label valid | bukan penyebab |
| Tabel dimensi `train/` vs `test/` | md5 identik (customers, couriers, hubs, packages, promotions) | bukan penyebab |
| Drift kolom mentah `shipments` | KS < 0.004 untuk semua kolom; `ship_month` KS 0.03 (test sedikit lebih banyak bulan 10–12) | split acak (iid) |
| Overlap entitas | 88.6% baris test punya `customer_id` yang ada di train; courier/hub/package/promo 100% | split acak, bukan per grup |
| Ukuran tabel anak per pengiriman | byte/pengiriman train ≈ test (scan 379 vs 380, rute 123 vs 123, invoice 103 vs 103) | tabel anak test tidak terpotong |
| Adversarial validation (189 fitur pipeline) | AUC **0.52** | train & test hampir tak bisa dibedakan |
| Struktur korelasi 23 fitur sinyal | identik train vs test (z maks ≈ 3 dari 253 pasangan) | tidak ada "fitur jebakan" yang terdeteksi |
| Distribusi prediksi OOF vs test | max-prob rata-rata 0.591 vs 0.584; rata-rata prob tiap kelas hampir sama | model melihat test seperti train |
| Estimasi F1 test bila label mengikuti probabilitas model | OOF 0.514 (aktual 0.510, jadi model terkalibrasi) → test **0.509** | 0.40 tidak bisa dijelaskan dari sisi fitur |
| Urutan baris file train/test | acak (tidak berkorelasi dengan bulan/kelas) | subset public LB kemungkinan acak |
| Metrik alternatif pada OOF | kappa 0.497, QWK 0.492, MCC 0.497, balanced acc 0.514, weighted F1 0.615 | tidak ada metrik umum yang memberi 0.40 |
| Holdout acak vs holdout per-customer | 0.4997 vs 0.4943 (selisih 0.005, lihat §1a) | efek hafalan customer kecil, bukan penyebab gap |

**Kebetulan yang perlu dicek:** kalau F1 kelas `normal` dihitung 0 (misalnya karena label `normal` tidak cocok
dengan kunci jawaban), macro-F1 OOF menjadi **0.402**, hampir persis skor LB. Ini belum tentu penyebabnya, tetapi
bisa diuji dengan satu probe (E0.4).

### 1a. Holdout acak vs per-customer (sampel 35% customer)

Sampel 435.080 pengiriman dari 177.564 customer, holdout 1/3, LightGBM `lr=0.1`, `num_leaves=63`, early stopping 50,
parameter lain sama dengan baseline.

| Run | Macro-F1 holdout | Iterasi |
|---|---|---|
| A. holdout acak, semua 189 fitur | 0.4997 | 121 |
| B. holdout per-customer, semua fitur | 0.4943 | 121 |
| C. holdout acak, tanpa 8 kolom noise | **0.5074** | 138 |
| D. holdout per-customer, tanpa 8 kolom noise | **0.5022** | 166 |

- A − B = 0.005: model memang sedikit memanfaatkan identitas customer, tetapi jauh dari 0.11. **H2 gugur sebagai
  penyebab gap.** Skema group tetap dipakai sebagai pembanding agar fitur baru tidak menambah hafalan.
- C − A = +0.0077 dan D − B = +0.0079 (perbandingan berpasangan pada holdout yang sama): **noise columns merugikan
  secara nyata.** Tanpa noise, model juga berhenti lebih lambat (138–166 vs 121 iterasi), tanda overfit berkurang.
- 8 kolom noise yang dibuang: `kota_asal`, `kota_tujuan`, `skor_prioritas_kirim`, `indeks_rute_sekunder`,
  `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`.

---

## 2. Peta sinyal fitur (Cramér's V terhadap target, data train)

**Sinyal kuat/sedang (pertahankan & kembangkan):**

| Sumber | Kolom (V) |
|---|---|
| customers | `address_quality` (0.30), `complaint_index` (0.23), `credit_score` (0.10) |
| hubs | identitas hub (0.23), `density_index` (0.16), `capacity_index` (0.14), `automation_level` (0.11), `luas_gudang_m2` (0.045) |
| couriers | `courier_score` (0.16), `experience_years` (0.09) |
| shipments | `jumlah_catatan` (0.11), `flag_alamat_baru` (0.11), `declared_value` (0.10), `distance_km` (0.08), `ship_month` (0.06), `is_cod` (0.03) |
| service_packages | `speed_class` (0.03), `fragile_score` (0.02) |
| scan_events | jumlah `upaya_antar` (0 upaya → 13.7% konfirmasi_alamat; ≥5 → 43–63%), ada/tidaknya `selesai`, rata-rata `gap_hours` (tertunda +35%), `scan_quality` (rusak −15%), `is_manual` (rusak +57%, gagal +25%) |
| invoices | ada invoice `klaim` (retur 2×, klaim_hilang 1.8×), `is_penalty=1` ⇔ `payment_status=gagal` (tertunda 56%, tetapi hanya 1.955 baris) |

**Pola penting:**
- `ship_month` berbentuk tangga. Bulan **{3, 10, 11, 12}** → tertunda 21% (vs 11%), normal 33% (vs 41%).
- Scan event adalah **variabel laten per pengiriman yang diukur berulang**: rasio per kelas sama persis di semua tipe
  event. Event pertama selalu `pickup`, semua scan di hub pengiriman, dan event tengah (sortasi/transit/keluar_hub)
  tampak acak. Akibatnya fitur urutan/n-gram kemungkinan **tidak** menambah sinyal; yang berguna adalah estimasi laten
  yang lebih robust.
- Hub kurir **selalu** sama dengan hub pengiriman, jadi `courier__hub_id__freq` redundan.

**Noise (V ≈ 0, tidak ada pola per kategori):**
- shipments: `kota_asal` (gain 5.4%!), `kota_tujuan` (gain 5.5%!), `skor_prioritas_kirim`, `indeks_rute_sekunder`,
  `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`, `goods_category`, `channel`,
  `pickup_type`, `dest_region`; `weight_kg` dan `berat_volumetrik` tidak berpengaruh secara marginal (cek interaksi dulu).
- customers: `segment`, `loyalty_tier`, `region`, `is_business`, `is_verified`, `metode_notifikasi`, `kota_tipe`,
  `tenure_months`, `tagihan_langganan`.
- promotions: semua kolom (`nama_promo`, `tipe_promo`, `diskon_persen`, `bulan_mulai`, `bulan_akhir`).
- couriers: `contract_type`, `vehicle_type`, `shift_code`, `kapasitas_muatan_kg`, `sertifikasi_hazardous`, `training_level`.
- service_packages: `handling_class`, `insurance_default`, `cod_allowed`, `max_weight_kg`, `estimasi_hari`.

> V ≈ 0 secara marginal belum membuktikan kolom itu tidak berguna dalam interaksi. Keputusan buang diambil lewat
> null importance (E2.2), kecuali `kota_*` dan 6 kolom numerik di baris pertama yang bisa langsung diuji (E2.1).

---

## 3. Hipotesis penyebab gap CV 0.51 → LB 0.40

| # | Hipotesis | Bukti saat ini | Cara uji |
|---|---|---|---|
| H1 | Skor yang dibandingkan tidak setara: file yang dinilai berbeda/versi lama, metrik bukan macro-F1 7 kelas, atau label tidak cocok | Semua cek sisi data bersih; kebetulan "F1 normal = 0 → 0.402" | Fase 0 (hampir tanpa biaya) |
| H2 | ~~Model menghafal entitas (customer lewat `credit_score`/`complaint_index` berpresisi tinggi ≈ ID)~~ | **Gugur**: holdout per-customer hanya 0.005 lebih rendah (§1a) | – |
| H3 | Hubungan fitur→label di test memang berbeda (noise label lebih besar / aturan lain) | Tidak bisa dideteksi tanpa label test | Probe submission per kelompok fitur (Fase 5, S2) |

Bukan penyebab gap (sudah gugur): drift fitur, tabel anak test terpotong, tabel dimensi berbeda, bug urutan ID,
subset public LB yang bias, fitur jebakan yang terdeteksi lewat korelasi, hafalan customer.

---

## 4. Cara kerja eksperimen

1. **Fold tetap**, dibuat sekali lalu disimpan ke `folds.parquet` (`shipment_id`, `fold_random`, `fold_group`).
   Isinya `StratifiedKFold(5)` dan `StratifiedGroupKFold(5, groups=customer_id)`. Semua eksperimen memakai fold yang sama.
2. **Harness cepat**: sampel 35% customer (struktur pengiriman berulang tetap utuh), `learning_rate=0.1`,
   `num_leaves=63`, early stopping 50, kira-kira 3–5 menit per run di laptop ini (RAM 7.6 GB, 8 core). Full data
   5-fold hanya untuk kandidat final, karena 1 run full butuh ±35 menit training ditambah ±25 menit load dan fitur.
3. **Cache fitur per kelompok** (`cache/feat_shipments.parquet`, `feat_scan.parquet`, …) agar menambah satu kelompok
   fitur tidak memaksa membangun ulang semua fitur (sekarang 15 menit).
4. **Satu perubahan per eksperimen**, dicatat di `experiments.csv`:
   `id, tanggal, deskripsi, cv_random, cv_group, lb, catatan`.
5. Keputusan diambil dari CV. LB hanya dipakai untuk (a) memverifikasi korelasi CV↔LB dan (b) menguji hipotesis besar.
   Ambang "lolos" di harness: naik ≥ 0.002 di **kedua** skema CV (noise antar-run ±0.001–0.002).

---

## 5. Daftar eksperimen

### Fase 0 — Verifikasi skor (hari ini, tanpa training)

| ID | Langkah | Lolos / keputusan |
|---|---|---|
| E0.1 | Buka *My Submissions* di Kaggle. Pastikan skor ≈ 0.40 berasal dari `submission.csv` versi 23 Nov 16:55 (cocokkan waktu unggah). Kalau file ini belum pernah disubmit, submit sekarang. | Kalau file ini ternyata dapat ≈ 0.51, masalahnya ada di versi lama; lanjut ke Fase 2+ |
| E0.2 | Baca tab *Evaluation*: definisi metrik persis (macro-F1 7 kelas? ada bobot kelas?), persentase public/private. | Kalau metrik berbeda, hitung ulang OOF dengan metrik itu dan ganti fungsi skor di harness |
| E0.3 | Lihat sebaran skor leaderboard (top 10, median). | Kalau top ≈ 0.42–0.45, gap adalah sifat data/label test; fokus ke perbaikan robust |
| E0.4 | *(opsional, 1 submission)* Probe "semua `normal`". | Ekspektasi bila metrik & label sesuai: **0.079** (= 2·0.381/1.381/7). Skor 0 atau jauh berbeda berarti ada masalah label/metrik. Skor ini juga memberi proporsi `normal` di public test: p = 7·LB / (2 − 7·LB) |

### Fase 1 — Validasi yang bisa dipercaya

| ID | Langkah | Lolos / keputusan |
|---|---|---|
| E1.1 | Buat & simpan fold tetap (random + group by customer). | – |
| E1.2 | Baseline ulang (fitur & parameter sama) di kedua skema, full data 5-fold. | Jadi acuan. Di harness selisihnya 0.005; kalau di full data selisihnya jauh lebih besar, jalankan E2.4 |
| E1.3 | Evaluasi pengali kelas secara *nested* (fit di 4 fold, evaluasi di fold ke-5). | Gain saat ini +0.002 kemungkinan sebagian overfit; pakai hanya kalau nested gain > 0 |

### Fase 2 — Bersihkan fitur

| ID | Langkah | Alasan | Lolos |
|---|---|---|---|
| E2.1 | Buang `kota_asal`, `kota_tujuan`, `skor_prioritas_kirim`, `indeks_rute_sekunder`, `faktor_muatan_internal`, `varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek`. | V ≈ 0 tetapi menyerap 11%+ gain | **Sudah lolos di harness (+0.008 di kedua skema).** Tinggal konfirmasi di full data 5-fold |
| E2.2 | *Null importance*: latih 20–30× dengan target diacak di sampel, bandingkan gain asli vs distribusi gain acak. Buang fitur yang gain-nya di bawah persentil 75 null, bertahap per kelompok. | Daftar noise di §2 berbasis marginal saja | CV tidak turun |
| E2.3 | Penanganan kategorikal: (a) kategori → kode frekuensi/ordinal numerik; (b) tetap kategorikal dengan `min_data_per_group=500`, `cat_l2=50`, `cat_smooth=50`, `max_cat_threshold=16`. | Gain besar di `kota_*` menunjukkan split kategorikal mudah overfit | Pilih varian terbaik |
| E2.4 | *(prioritas rendah, hanya kalau E1.2 di full data menunjukkan `cv_group` ≪ `cv_random`)* Bulatkan/buang fitur "pengenal": `customer_id__freq`, `credit_score` (rentang 320–840, bulatkan ke 10), `complaint_index` (rentang 0–1, 17% bernilai 0, bulatkan ke 0.05). | Atribut presisi tinggi = ID terselubung, tetapi efeknya di harness hanya 0.005 | Naik di `cv_group` tanpa turun banyak di `cv_random` |

### Fase 3 — Fitur baru (urut ekspektasi nilai)

| ID | Fitur | Alasan |
|---|---|---|
| E3.1 | Target encoding OOF (fold-aware, smoothing) untuk `hub_id` (±1.900 kiriman/hub) dan `courier_id` (±52 kiriman/kurir), per kelas (7 kolom/entitas). `customer_id` hanya kalau lolos di `cv_group`. | Identitas hub V=0.23, lebih besar dari atribut hub mana pun |
| E3.2 | `is_peak = ship_month ∈ {3,10,11,12}` + interaksi `is_peak × hub capacity/density`, `is_peak × experience_years`. | Efek bulan berbentuk tangga yang bersih |
| E3.3 | Estimasi laten scan yang lebih robust: median & trimmed-mean `gap_hours` dan `scan_quality`, porsi `is_manual`, `n_upaya / n_event`, `n_upaya × ada_selesai`, `ada_selesai`. | Scan = laten per pengiriman yang diukur berulang |
| E3.4 | Rute: kecepatan (Σjarak/Σdurasi), Σdurasi vs `estimasi_hari×24`, Σdurasi / `hub capacity`, jumlah moda berbeda, ada udara/laut. | `durasi_jam__sum` sudah top-15; rasio menormalkan jarak |
| E3.5 | Invoice: `ada_klaim`, `ada_penalty`, `amount/declared_value`, rasio diskon. | Klaim → retur 2× |
| E3.6 | Alamat/komplain: `address_quality × flag_alamat_baru`, `address_quality × jumlah_catatan`, `complaint_index × jumlah_catatan`, `n_upaya × address_quality`. | Tiga sinyal terkuat kelas `konfirmasi_alamat` |

### Fase 4 — Model & aturan keputusan

| ID | Langkah |
|---|---|
| E4.1 | Tuning LightGBM: `learning_rate` 0.03–0.05, `num_leaves` 31/63, `min_child_samples` 100–400, `feature_fraction` 0.5, `lambda_l2` 5–10; 5-fold. |
| E4.2 | Bobot kelas: pangkat 0 / 0.25 / 0.5 / 0.75 pada `(n_max/n_k)`, digabung dengan pengali kelas (nested, E1.3). |
| E4.3 | CatBoost (ordered target statistics, lebih tahan kategori noise) dan XGBoost `hist`, lalu rata-rata probabilitas dengan bobot dari OOF. |
| E4.4 | Seed averaging (3 seed) untuk submission final. |

### Fase 5 — Strategi submission (probe LB)

| Submission | Isi | Yang dipelajari |
|---|---|---|
| S0 | `submission.csv` sekarang (kalau belum pernah) atau probe E0.4 | Memastikan skor 0.40 itu nyata |
| S1 | Baseline bersih (E2.1, ditambah E2.3 kalau lolos) | Apakah LB bergerak searah CV (ekspektasi +0.008) |
| S2 | *(hanya kalau gap tetap ada setelah Fase 0)* Probe kelompok fitur: hanya fitur `shipments` + dimensi, tanpa tabel anak. Hitung juga CV model ini. | Kalau LB-nya ≈ CV-nya, berarti tabel anak yang tidak transfer ke test (H3) |
| S3+ | Model terbaik Fase 3–4 | Skor final |

Setelah 3 titik (CV, LB) terkumpul, cek skema CV mana (random atau group) yang lebih sejalan dengan LB, lalu
jadikan itu skema validasi utama.

---

## 6. Urutan kerja

1. **Hari 1:** Fase 0 → E1.1 → E1.2 → E2.1 di full data → submit S1.
2. **Hari 2:** E2.2, E2.3, E1.3 (dan S2 kalau gap LB tetap ada).
3. **Hari 3–4:** Fase 3 satu per satu di harness, lalu gabungkan yang lolos dan validasi di full data.
4. **Hari 5:** Fase 4, ensemble, seed averaging, submission final.

Fase 0 menentukan arah. Kalau H1 terbukti (skor 0.40 berasal dari kesalahan file/metrik), S2 tidak perlu dan
waktunya dipakai penuh untuk Fase 3–4.

---

## Lampiran — skrip diagnosis

Skrip yang menghasilkan angka-angka utama di atas ada di folder `diagnostics/`. Jalankan dari folder `datavidia-1/`
karena skripnya membaca `models/` dan `cache/features.parquet`, serta data mentah di cache kagglehub.

| Skrip | Isi |
|---|---|
| `diag1.py` | Validasi submission, overlap ID, drift kolom mentah `shipments` |
| `diag2.py` | Skor per kelas OOF, distribusi prediksi OOF vs test, estimasi F1 test |
| `diag3.py` | Adversarial validation + pergeseran struktur korelasi |
| `diag4.py` | Analisis `kota_asal`/`kota_tujuan` dan V kolom numerik |
| `diag5.py` (+ `diag5.log`) | Holdout acak vs per-customer, efek membuang 8 kolom noise. Bisa langsung dijadikan dasar harness cepat (§4) |
