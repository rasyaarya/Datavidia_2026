# PHASE 0 AUDIT — Datavidia 11.0 Task 2 (Zero-Label Disaster Change Classification)

> **Tanggal Audit**: 2026-11-26 | **Seed**: `42` | **Status**: Menunggu Persetujuan **Human Checkpoint #1**
> **Dataset**: `task-2-datavidia-11-0` (1,49 GB, disimpan di `/mnt/windows/datavidia_task2_data/`, symlink `task2/data`)
> **Skrip Forensik**: [phase0_image_eda.py](file:///home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src/phase0_image_eda.py) | **Cache Fitur**: `data/phase0_features.parquet` (3.180 × 106)

---

## 1. Audit Integritas Data & `sample_submission.csv`

| Komponen Audit | Hasil Observasi | Status |
|---|---|---|
| Baris `sample_submission.csv` | **3.180** baris (`Id`, `Phenomenon`), **0 NaN**, **3.180 ID unik** | PASS |
| Panjang & Format `Id` | 100% panjang **12 karakter** acak (tidak bermakna urutan/wilayah) | PASS |
| Nilai default `Phenomenon` | 100% `Earthquake` (3.180 baris) | PASS |
| Kesesuaian folder `Fenomena/<Id>` | **3.180** folder di disk (`0` missing, `0` extra) | PASS |
| File korup / gagal baca | **0** dari 6.360 citra (`pre.jpg` & `post.jpg` seluruhnya valid) | PASS |
| Resolusi & Rasio Aspek | **100% seragam `1024 × 1024`** (`same_size = 100%`, aspect ratio `1.0`) | PASS |
| Mode Warna & EXIF | **100% `RGB`** (3 channel), EXIF metadata kosong (di-strip) | PASS |
| Ukuran File (`pre` / `post`) | Mean `262,0 KB` (`41–524 KB`) / Mean `256,9 KB` (`38–524 KB`) | PASS |

### Deduksi Matematis dari Clue Panitia (`all-Earthquake` ≈ 0,06 Macro F1)
Untuk unweighted Macro F1 pada 6 kelas, memprediksi `Earthquake` untuk seluruh 3.180 sampel menghasilkan $\text{Recall}_{eq} = 1{,}0$, $\text{Precision}_{eq} = p_{eq}$, dan $\text{F1} = 0$ untuk 5 kelas lain:
$$\text{Macro F1} = \frac{1}{6} \cdot \frac{2 p_{eq}}{1 + p_{eq}} \approx 0{,}06 \implies \frac{2 p_{eq}}{1 + p_{eq}} \approx 0{,}36 \implies p_{eq} \approx 22{,}0\% \quad (\approx 630\text{–}760\text{ sampel})$$
**Implikasi strategis**: Distribusi 6 kelas **tidak seragam** (*imbalanced*). Karena evaluasi adalah **Unweighted Macro F1**, kelas yang paling jarang (kemungkinan besar `Explosion` dan/atau `Volcano`) memiliki bobot evaluasi $1/6$ penuh — sehingga **mode collapse** atau hilangnya 1 kelas kecil akan langsung memotong skor maksimal sebesar $-0{,}167$!

---

## 2. Temuan Kritis Forensik Citra (DGP Insights)

### 🚨 Temuan #1 (GAME-CHANGER): `pre.jpg` dan `post.jpg` TIDAK Pixel-Aligned!
Pengujian keselarasan (*registration*) pada seluruh 3.180 pasangan + uji 8 transformasi dihedral (`rot0/90/180/270` × flip) pada 100 sampel acak menunjukkan fakta yang sangat menentukan arsitektur:

| Metrik Keselarasan (`pre` vs `post`) | Nilai Observasi | Makna Fisik |
|---|---|---|
| Pixel-wise `gray_corr` (seluruh 3.180) | Median **`0,0478`**, Mean `0,0621`, P95 `0,3082`, >0,5 hanya **25 pasang (0,79%)** | **Tidak sejajar piksel-ke-piksel** |
| 2D FFT Phase Correlation `pc_peak` | Median **`0,0247`**, Max **`0,0756`** (0 pasang > 0,10) | **Bukan sekadar translasi sederhana** |
| Estimasi `shift_mag` (di 256×256) | Median `27,2 px`, **96,8% > 5 px**, **80,9% > 15 px** | Noise lantai FFT karena beda sudut/zoom/crop |
| Uji 8 transformasi dihedral (100 sampel) | Distribusi pemenang seragam (`9–16` per rotasi/flip), median corr `0,189` | Tidak bisa diselesaikan dengan rotasi 90° |
| `norm_mae` (z-score pixel diff) | Mean **`1,046`** (mendekati baseline 2 citra independen $\frac{2}{\sqrt{\pi}} = 1{,}128$) | **Pengurangan piksel mentah `\|post - pre\|` adalah TRAP!** |

**Namun**, korelasi statistik **distribusi global** antar-pasangan (`pre` vs `post`) sangat nyata:
- `edge_mean` (kepadatan struktur/urban): **$r = +0{,}6506$**
- `ash_frac`: $r = +0{,}4006$ | `hf_energy`: $r = +0{,}3297$ | `sat_mean`: $r = +0{,}3140$
- `r_mean` / `val_mean` / `water_frac` / `border_water_frac`: $r \approx +0{,}22\text{–}+0{,}25$
- `cloud_frac`: **$r = +0{,}0322$** (awan muncul secara independen antara `pre` dan `post`)

**Kesimpulan DGP #1**: `pre.jpg` dan `post.jpg` menggambarkan **lokasi/bioma/kepadatan struktur yang sama**, tetapi mengalami **pergeseran sudut pandang (*off-nadir*), ketinggian/zoom, dan rotasi/crop**. Oleh karena itu:
1. **DILARANG mengandalkan pixel-level subtraction `|post - pre|`** sebagai fitur utama.
2. Wajib menggunakan **Representasi Perubahan Invarian-Pergeseran (*Alignment-Invariant Change Representation*)**:
   - Selisih & interaksi di **ruang embedding semantik global** (`DINOv2`, `ConvNeXt`, `Swin`/EO-SSL): `[e_pre, e_post, e_post - e_pre, |e_post - e_pre|]`.
   - **Patch-to-Patch Optimal Transport / Cross-Attention Matching** (membandingkan himpunan patch `pre` vs `post` tanpa mensyaratkan koordinat $(y,x)$ yang sama!).
   - **Perubahan Distribusi Fisika** (kuantil warna HSV/Lab, vegetasi RGB, air/pesisir, tekstur GLCM/FFT, serta konsentrisitas/radialitas anomali di dalam citra `post`).

---

### 🚨 Temuan #2: Pergeseran Pencahayaan, Awan, dan Anomali Ekstrem
- **Near-blank / low-variance (`gray_std < 0,02`)**: 2 citra `pre`, 1 citra `post` (perlu handling aman agar tidak menghasilkan `NaN`/outlier di normalisasi).
- **Cloud Cover (`cloud_frac > 20%`)**: 82 citra `pre` (2,6%) dan 114 citra `post` (3,6%); **256 pasang (8,1%)** mengalami perubahan tutupan awan $|\Delta\text{cloud}| > 15\%$.
- **Strong Illumination Shift (`|delta_val_mean| > 0,20`)**: **694 pasang (21,8%)** mengalami pergeseran kecerahan global besar antarwaktu.
- **Sinyal Fisika Bencana Sudah Terlihat Kuat di Distribusi Global**:
  - `pre_water_frac > 20%`: **588 pasang** | `post_water_frac > 20%`: **702 pasang** (kandidat kuat `Tsunami` / pesisir).
  - `delta_exg_mean < -0,15` (hilangnya vegetasi tajam): **438 pasang** (kandidat `Fire` / `Hurricane` / `Volcano`).
  - `delta_dark_frac > +0,25` (penggelapan/arang kuat): **461 pasang** (kandidat `Fire`).
  - `delta_ash_frac > +0,25` (selimut abu/abu-abu desaturasi): **446 pasang** (kandidat `Volcano` / debu reruntuhan).

### Preview Clustering Fisika Murni (Baseline Diagnostik Fase 0)
K-Means ($K=6$) cepat pada 88 fitur fisika dasar saja (tanpa deep vision model) menghasilkan Silhouette `0,090` dan DBI `2,30` dengan ukuran klaster `{351, 352, 514, 561, 631, 771}`. Ini membuktikan bahwa fitur fisika dasar saja masih tercampur oleh *illumination shift* (`delta_val_mean` mendominasi PCA), sehingga **Pure-Vision Foundation Models (yang invarian terhadap pencahayaan & sudut pandang)** sangat krusial sebagai tulang punggung representasi utama.

---

## 3. Kondisi Lingkungan Komputasi & Disk

- **Disk**: `/` tersisa `16 GB` (83% terpakai) — **SELURUH data, fitur, cache model (`HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`), dan bobot wajib di `/mnt/windows/datavidia_task2_data/`** (`90 GB` tersedia).
- **Komputasi**: 16 CPU cores (AMD Ryzen), 19 GB RAM, **tanpa GPU NVIDIA** (CPU-only).
- **Strategi Efisiensi CPU**:
  - Gunakan `PyTorch CPU` / `timm` dengan `torch.set_num_threads(14)` dan resolusi terukur (`224×224` hingga `384×384`).
  - Estimasi waktu ekstraksi 6.360 citra di 16 CPU cores: `DINOv2-ViT-S/14` (~3–5 menit), `ConvNeXt-Tiny/Small` (~4–8 menit), `Swin-Tiny/Small` (~4–8 menit).
  - Seluruh embedding disimpan sekali ke `data/embeddings/*.npy` agar seluruh eksperimen clustering, alignment, dan ensemble berjalan dalam hitungan detik.

---

## 4. Ringkasan SOTA Web Research (100% Compliant: Zero-Label, Zero-VLM, Zero-Prompt)

Berdasarkan literatur terbaru *Unsupervised Remote Sensing Change Detection & Disaster Assessment*:
1. **Frozen Self-Supervised Pure-Vision Backbones (`DINOv2`, `SSL4EO-DINO`, `ConvNeXt`, `Swin`)**:
   - `DINOv2` (self-supervised ViT tanpa label/prompt) terbukti menjadi SOTA untuk *training-free* bitemporal change representation pada citra satelit/udara resolusi tinggi (*VHR 1024×1024*), karena menghasilkan fitur semantik & spasial patch-level yang kuat terhadap pergeseran pencahayaan dan sudut pandang.
   - `ConvNeXt` & `Swin` memberikan bias induktif ortogonal (tekstur lokal multi-skala & hierarki spasial) yang melengkapi perhatian global ViT.
2. **Alignment-Invariant Change Representation**:
   - Alih-alih pixel subtraction, gunakan **Global Embedding Transition** (`[e_pre, e_post, e_post - e_pre]`) + **Patch-Level Optimal Transport / Max-Cosine Dissimilarity Map** (untuk mendeteksi *di mana* perubahan terjadi di citra `post` serta mengukur apakah kerusakan bersifat **radial/terkonsentrasi (`Explosion`)** atau **menyebar luas (`Earthquake`/`Hurricane`)**).
3. **RGB-Only Physical & Spectral Indices (Cloud-Masked)**:
   - Indeks vegetasi RGB (`ExG = 2G - R - B`, `NGRDI = (G-R)/(G+R)`, `VARI`), indeks air/pesisir (`B-R`, tepi air), indeks arang/terbakar (`dark_frac` + drop `ExG` + CIE-Lab `L*` drop), indeks abu vulkanik (drop saturasi `S` + peningkatan area abu-abu netral mid-bright + spot merah/oranye lava), serta indeks tekstur reruntuhan (GLCM entropy, Sobel edge density, FFT high-frequency energy).

---

## 5. Tiga Arsitektur Kandidat Ortogonal & Mekanisme Pemetaan Klaster-ke-Kelas (100% Legal)

### Bagaimana Memetakan Klaster ke 6 Kelas Bencana Secara 100% Legal (Tanpa Manual Labeling & Tanpa VLM/CLIP-Prompt)?
Seluruh 3 cabang menggunakan mekanisme **Deterministic Physics-Grounded Cluster-to-Class Alignment** yang sepenuhnya berjalan di kode (zero human visual labeling):
1. **Vektor Profil Fisika Bencana (6-Dimensi, Z-Score Terstandarisasi)** dihitung otomatis untuk setiap sampel/klaster dari fitur fisika *cloud-masked* & *illumination-normalized*:
   - `Score_Fire`: $-\Delta\text{ExG} - \Delta\text{NGRDI} + \Delta\text{dark\_frac} - \Delta L^* - \text{water\_frac}$ (vegetasi terbakar menjadi gelap/arang, bukan perairan).
   - `Score_Tsunami`: $+\text{pre\_water\_frac} + \text{pre\_border\_water\_frac} + \Delta\text{water\_frac} + \text{coastal\_change}$ (berbatasan laut/perairan, genangan & perubahan garis pantai).
   - `Score_Volcano`: $-\Delta\text{sat\_mean} + \Delta\text{ash\_frac} - \Delta\text{ExG} + \text{red\_lava\_spot} - \Delta\text{dark\_frac}$ (selimut abu-abu desaturasi menutupi vegetasi/permukiman, bukan hitam arang).
   - `Score_Explosion`: $+\text{DINO\_patch\_radial\_concentration} - \text{DINO\_patch\_R\_gyr} + \text{DINO\_peak\_to\_med} + \text{pre\_edge\_mean} - \text{water\_frac}$ (anomali semantik **sangat terkonsentrasi/radial** dari satu pusat di area terbangun).
   - `Score_Earthquake`: $+\text{pre\_edge\_mean} + \text{DINO\_widespread\_change} + \text{rubble\_texture\_shift} - \text{DINO\_patch\_radial\_concentration} - \text{water\_frac} - \text{pre\_exg\_mean}$ (kerusakan struktur **menyebar luas** di area urban/bangunan, non-radial, kering).
   - `Score_Hurricane`: $+\text{pre\_exg\_mean} - \Delta\text{ExG} + \text{DINO\_widespread\_change} + \text{moisture/cloud/water\_mod} - \Delta\text{dark\_frac} - \Delta\text{ash\_frac}$ (vegetasi rontok luas + kerusakan tersebar + sinyal badai/basah, bukan terbakar/abu).
2. **Global Optimal Assignment**:
   - Pada $K=6$: **Hungarian Algorithm (`linear_sum_assignment`)** pada matriks skor $6 \times 6$ (menjamin bijeksi 1-ke-1, bebas mode collapse).
   - Pada Over-Clustering ($K \in \{18, 24, 36\}$): **Entropic Optimal Transport (Sinkhorn-Knopp)** dengan regularisasi prior kelas (memanfaatkan fakta `p_Earthquake ≈ 22%` & menjaga kelas minoritas tidak kolaps) untuk memetakan sub-klaster ke 6 kelas target.

---

### 3 Cabang Arsitektur Ortogonal yang Diajukan

#### 🔵 Cabang A: **Multi-Scale DINOv2 Semantic Transition + Patch-OT Anomaly + Over-Clustering GMM/Leiden**
- **Backbone (Pure-Vision, No Prompt)**: `facebook/dinov2-small` (ViT-S/14, self-supervised) + `facebook/dinov2-base` (ViT-B/14).
- **Representasi**:
  1. Global `[CLS]` + mean-pooled patch token untuk `pre` dan `post` $\rightarrow$ `[e_post - e_pre, e_post, e_pre]` (dengan PCA whitening + L2-norm agar invarian skala).
  2. **Patch-to-Patch Nearest-Neighbor Cosine Dissimilarity Map** (untuk setiap patch `post`, cari patch paling mirip di `pre` — **100% kebal terhadap misalignment/rotasi/zoom!**). Dari peta anomali 2D di `post` ini, ekstrak **konsentrisitas radial** (`R_gyr`, `core_frac`, `radial_decay`) untuk membedakan `Explosion` vs `Earthquake`/`Hurricane` secara presisi!
- **Clustering**: Over-clustering ($K=24$ GMM / Spectral / Leiden kNN-graph) $\rightarrow$ Physics-Grounded Sinkhorn Optimal Transport ke 6 kelas.

#### 🟢 Cabang B: **Hierarchical CNN/Swin Multi-Backbone Fusion (`ConvNeXt` + `Swin` + Remote Sensing `SSL4EO`) + Deep Contrastive/DEC Clustering**
- **Backbone (Ortogonal terhadap ViT-DINOv2)**: `convnext_small` / `swin_small` (dari `timm`, pretrained ImageNet pure-vision) + jika tersedia ringan, backbone EO self-supervised (`SSL4EO` / `SatlasPretrain` pure-vision RGB).
- **Representasi**: Fitur multi-stage (stage menengah menangkap **tekstur reruntuhan/kanopi/gelombang**, stage akhir menangkap **semantik adegan**) digabung dengan vektor transisi fisika RGB *cloud-masked* (CIE-Lab, ExG, GLCM, FFT).
- **Clustering**: UMAP/PCA-Whitened Cosine Space + **Spherical K-Means / Von Mises-Fisher Mixture** $\rightarrow$ Hungarian / Sinkhorn Alignment.

#### 🟣 Cabang C: **Unsupervised Graph Label Propagation & Multi-View Self-Training Consensus (Ensemble Meta-Refiner)**
- **Konsep**: Menggabungkan ruang representasi Cabang A (`DINOv2`) + Cabang B (`ConvNeXt`/`Swin`) + Fitur Fisika Invarian.
- **Mekanisme**:
  1. Hitung konsensus klaster-ke-kelas dari Cabang A dan Cabang B.
  2. Ambil sampel **high-confidence consensus** (sampel yang disepakati Cabang A & B dengan margin probabilitas tinggi) sebagai *anchor* tanpa label manusia.
  3. Jalankan **Transductive kNN Graph Label Propagation** + **Regularized Cosine/MLP Classifier** di atas gabungan embedding seluruh 3.180 sampel (termasuk menangani 256 sampel berawan berat & 694 sampel bergeser pencahayaan via tetangga terdekat di ruang DINOv2).
  4. **Macro-F1 Prior Calibration**: kalibrasi distribusi probabilitas akhir menggunakan Sinkhorn temperature scaling agar tidak terjadi collapse pada kelas minoritas.

---

## 6. Protokol Validasi Internal Tanpa Label (Unsupervised Gate)
Karena kita memiliki **0 label** dan kuota ketat **maksimal 3 submission/hari**, setiap eksperimen wajib lolos **5 Gerbang Validasi Internal** sebelum dipertimbangkan untuk submission:
1. **Cluster Geometry**: Silhouette Score (cosine) & Davies-Bouldin Index (DBI).
2. **Invariance Stability (Stab-ARI)**: Konsistensi prediksi (Adjusted Rand Index) ketika citra `pre`/`post` diberi augmentasi rotasi 90°/flip/jitter pencahayaan (harus $> 0{,}85$).
3. **Cross-Backbone Agreement (NMI/ARI)**: Kesepakatan antara Cabang A (`DINOv2`) dan Cabang B (`ConvNeXt`/`Swin`).
4. **Physical Diagonal Dominance (`Phys-Align`)**: Matriks rata-rata skor fisika $6 \times 6$ (kelas prediksi × 6 skor fisika) harus dominan secara tegas di diagonal utama.
5. **Prior Sanity Check**: Proporsi kelas `Earthquake` konsisten di kisaran wajar ($\sim 15\%\text{–}28\%$ sesuai clue `all-Earthquake ≈ 0,06`), dan tidak ada kelas yang kolaps (`Min-Cls% >= 3%`).

---

## 7. Keputusan yang Dibutuhkan di Human Checkpoint #1
Mohon persetujuan Anda sebelum kami mulai menginstal `torch` (CPU) + `timm` dan membangun pipeline ekstraksi fitur & baseline:
1. **Persetujuan Arsitektur**: Apakah Anda menyetujui rencana **3 Cabang Ortogonal (A: DINOv2 + Patch-OT Anomaly, B: ConvNeXt/Swin + Cloud-Masked Physics, C: Graph Consensus Self-Training)** beserta mekanisme **Physics-Grounded Sinkhorn/Hungarian Alignment** (100% berbasis model tanpa manual labeling & tanpa VLM/CLIP)?
2. **Strategi Komputasi**: Apakah seluruh ekstraksi embedding dijalankan lokal di CPU (16 core, estimasi 5–15 menit per backbone, cache di `/mnt/windows/datavidia_task2_data/`), atau ada environment GPU lain yang ingin dipakai?
3. **Konfirmasi Aturan Lomba**: Apakah ada batasan tambahan dari guidebook/diskusi Kaggle Task 2 (misal daftar model pretrained spesifik yang diwajibkan/dilarang)?
