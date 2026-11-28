# Episodic Reflection Buffer (Anti-Plateau Memory) — Task 2

> Catat setiap eksperimen yang **gagal, collapse, atau tercemar confounder** beserta akar penyebabnya agar tidak pernah diulang oleh Coordinator maupun Fresh-Context Subagents.

---

### Refleksi #1 — Kegagalan Cross-Branch Agreement pada EXP-01 / EXP-02 / EXP-03 (Audit Coordinator)
- **Exp ID**: `EXP-01` (Branch A), `EXP-02` (Branch B), `EXP-03` (Branch C)
- **Hipotesis yang Diuji**: Clustering independen per backbone memakai vektor selisih `q - p` + Over-Clustering (`K=24..30`) + Sinkhorn OT.
- **Hasil Audit**:
  - Kesepakatan lintas-cabang sangat rendah: `Exact = 30,0%–37,1%`, `ARI = 0,075–0,122`, All-3 consensus hanya `15,5%` (`Fire=19`, `Explosion=2`).
  - Silhouette 6-kelas negatif di hampir seluruh ruang embedding mentah (`-0,0225` hingga `+0,0123`).
- **Akar Penyebab (Terbukti Secara Kuantitatif)**:
  1. **Trap Pengurangan `q - p` pada Citra Unaligned**: Diagnostik lintas-backbone membuktikan `DIFF_only` (`q - p`) memiliki ARI lintas-backbone hanya **`0,046–0,089`**, sedangkan **`PRE_POST_concat` (`[pre, post]` tanpa pengurangan)** memiliki ARI **`0,351`** (7,6× lebih tinggi!) dan Silhouette `0,214`. Karena `pre` dan `post` tidak sejajar piksel (`gray_corr = 0,048`), `q - p` justru memperkuat noise sudut pandang & pencahayaan.
  2. **Confounder Pencahayaan di Branch B (`EXP-02`)**: Memasukkan 96 fitur `physics_v2` langsung ke ruang clustering membuat Branch B mengelompokkan berdasarkan *brightness shift* (`Fire` `delta_L_mean = -8,49` vs `Volcano` `+8,52`, rentang **`17,01`**!), menyebabkan Silhouette di ruang ConvNeXt sendiri menjadi negatif (`-0,0189`) dan TTA pure-s4 jatuh ke `0,377`.
  3. **Over-Fragmentasi (`K=24..30`)**: Memecah data menjadi 24–30 sub-klaster lalu memaksanya bergabung lewat heuristik fisika merusak struktur manifold visual alami.
  4. **Blind Spot `Explosion` Tanpa Fitur Spasial Lokal**: Branch B & C (tanpa Patch-OT) gagal membedakan `Explosion` (radial/terkonsentrasi) dari `Earthquake` (menyebar luas); di Branch C, `Explosion` jatuh ke rank `4/6` pada indeks radialitasnya.
- **Pelajaran & Perbaikan yang Berhasil (`EXP-04`)**:
  - **DILARANG** memasukkan fitur raw brightness (`delta_L_mean`) ke ruang clustering.
  - Gunakan **Joint Multi-Backbone `[PRE, POST]` concat** (`DINOv2-L + ConvNeXt-L + Swin-L`) + fitur Patch-OT stabil (`K=6` hingga `K=12`), lalu lakukan evaluasi jujur dengan **simultaneous 3-backbone TTA-300**.
  - Hasil `EXP-04`: Silhouette melonjak ke `+0,134` (`EXP-04A`, positif di SEMUA 3 backbone sekaligus), TTA-300 3-backbone stabil di `0,820` (`92,3%`), `delta_L` confounder turun 3× dari `17,01` ke `5,45`, dan `EXP-04C` mencapai `6/6` Top-1 Physical Diagonal Dominance dengan `Earthquake = 21,98%`.

---

### Refleksi #2 — Hasil Anchor Public LB #1 (`EXP05_CHAMPION` = `0.30322`)
- **Exp ID**: `EXP-05_CHAMP` (ref `58946873`)
- **Hasil**: Public LB Macro F1 = **`0.30322`** (5× di atas `all-Earthquake` `0.06` dan ~1.8× di atas random `0.167`, namun berada tepat di tepi **Rezim B** — jauh di bawah potensi maksimal).
- **Akar Penyebab Utama**:
  1. **Dominasi Bioma Latar Belakang pada Global `[PRE, POST]`**: Token `[CLS]` global melihat 100% area gambar (70–85% latar belakang tidak berubah), sehingga klasterisasi masih terlalu banyak mengelompokkan berdasarkan *bioma/lokasi* (kota vs hutan vs pantai) ketimbang *karakteristik zona kerusakan bencana*.
  2. **Noise Rata-Rata Fisika Global**: Menghitung `delta_exg`, `delta_char`, `delta_ash` di seluruh citra membuat sinyal kerusakan lokal (10–25% area) tenggelam oleh pergeseran pencahayaan/musim antarwaktu.
- **Pelajaran & Arah Ortogonal Berikutnya (`EXP-06`)**:
  - **Change-Attended Patch Pooling**: Di `DINOv2-Reg4-Large (518px, 37×37 = 1.369 patch)`, hitung peta anomali Patch-OT $d_j$ lalu bentuk embedding **khusus zona terdampak** $e_{\text{impact}} = \sum w_j p^{\text{post}}_j$ (100% mengabaikan latar belakang tidak berubah & kebal misalignment!).
  - **Same-Image Anomaly-Masked Physics (`Inside vs Outside` pada `post.jpg` yang sama)**: Hitung warna/CIE-Lab/ExG/Char/Ash/Water/Tekstur **di dalam masker anomali vs di luar masker anomali pada citra `post.jpg` yang SAMA** — menghilangkan 100% *illumination shift* antarwaktu!

---

### Refleksi #3 — Red-Team Refutation of Naive `EXP-07` (`K=28` + 4-Centroid Montage + Naive Stage-2 Pseudo-Labeling)
- **Bukti Empiris Red-Team**:
  1. `X_hyb` masih didominasi confounder bioma & pencahayaan (`pre_edge_mean` $R^2=0,6605$, `delta_L_mean` $R^2=0,4596$, `post_cloud_frac` $R^2=0,3832$).
  2. Pada `X_hyb Spectral K=28`: `WithinVar = 0,863`, `18/28 (64,3%)` klaster ambigu, dan `17/28 (60,7%)` klaster berbalik kelas fisika dominannya antara Top-4 centroid vs Outer-50% periferi (membatalkan asumsi 4-centroid montage).
  3. Seluruh 4 model Stage-2 naif pada top-40% core (`LogReg`, `MLP`, `LightGBM`, `CatBoost`) menghasilkan CV palsu `0,925–0,940`, bertentangan dengan `737–754` sampel fisika kuat di luar core, dan menurunkan `TTA-ARI` (CatBoost `0,6454`, LGBM `0,6451`, MLP `0,7157` vs Stage-1 `0,7421`).
  4. `EXP-05` (`0.30322` LB) turun ke `3/6` Top-1 di bawah V3 Same-Image Physics (`Fire` rank `4/6`, `Explosion` `3/6`, `Tsunami` `3/6`).
- **Aturan Baru**:
  - Dilarang menjalankan Stage-2 pseudo-labeling pada ruang fitur yang sama sebelum `WithinVar < 0,65` dan `Clu-TTA-ARI > 0,85`.
  - Dilarang membuat montage 4-centroid saja; wajib multi-quantile (4 centroid + 4 median + 4 outer) setelah gate kemurnian lolos.

---

### Refleksi #4 — Kegagalan Public LB `EXP-07R` (`0.19317` vs `EXP-05` `0.30322`)
- **Exp ID**: `EXP-07R` (ref `58979337`, `MD5=ff0d62b2156a455b3c26986287026992`)
- **Hasil**: Public LB = **`0.19317`** (turun `-0.110` dari `0.30322`), padahal `6Cls-TTA-ARI = 0.968` (tertinggi) dan `PhysDiag V3 = +0.229 (6/6)` (tertinggi).
- **Fakta Terbukti**:
  1. Skor `PhysDiag` berbasis rumus RGB buatan kita **berkorelasi negatif** dengan Public LB (`+0.171 -> +0.229`, tetapi LB turun `0.303 -> 0.193`).
  2. Proporsi `Earthquake` jatuh ke `9,62%` (jauh dari clue `~22%`).
  3. **Mengoptimalkan pemetaan otomatis berbasis heuristik RGB adalah jalan buntu.**
- **Langkah Korektif**: Hentikan pemetaan klaster otomatis berbasis rumus RGB. Gunakan **Multi-Quantile Montage Inspection (FAQ #7 & #9)** oleh tim manusia pada klaster stabil (`Clu-TTA-ARI = 0.940`) untuk memverifikasi langsung kemurnian visual klaster dan menyusun `CLUSTER_TO_CLASS` secara legal.

---

### Refleksi #5 — Temuan Kritis Inspeksi Visual Manusia pada `EXP-08` (Augmentasi/Korupsilah yang Mendominasi Klaster!)
- **Bukti Langsung dari Pengamatan Manusia + Verifikasi Kuantitatif**:
  - Dataset kompetisi memiliki **korupsi/augmentasi sintetis berat** pada `pre`/`post`: rotasi acak (`cluster_18`), blur (`cluster_20`, `23`), noise piksel berat (`cluster_21`: `post_hf_energy=0,408`, `post_kb=314,9`; `cluster_22`: `post_hf_energy=0,375`), color/brightness jitter ekstrem (`cluster_09`, `21`), dan awan (`cluster_05`: `post_cloud=0,083`, `cluster_23`: `0,170`).
  - Backbone *frozen* (`DINOv3-SAT`, `DINOv2-Reg4`, `Swin`, `ConvNeXt`) tidak invarian terhadap 5 korupsi sintetis tersebut, sehingga ~40–60% klaster terbentuk berdasarkan **jenis korupsi & bioma kosong**, bukan jenis bencana.
- **Solusi Struktural Wajib (`EXP-11`, 100% Patuh FAQ #5 & #13)**:
  - **Self-Supervised Contrastive Fine-Tuning (VICReg/SimCLR)** pada 2 blok terakhir `DINOv3-SAT` langsung pada 3.180 pasangan citra kompetisi dengan **5 augmentasi identik** (rotasi 360°, Gaussian blur, pixel noise, color/brightness jitter berat, synthetic cloud cutout) + **D4 multi-angle pooling** saat inferensi.
  - Gate wajib sebelum montage/submit baru: klaster noise (`post_hf_energy`), blur, dan awan harus hilang secara kuantitatif.

---

### Refleksi #6 — Audit 4 Cabang Metrik (M1, M2, M3, M4-Bebas) & Penolakan `EXP-12`
- **4 dari 4 cabang independen menolak `EXP-12` dan meruntuhkan metrik lama**:
  1. `TTA-300 rot90+flip` pada D4-pooled terbukti *vacuous* (`pre.jpg` saja dapat `ARI = 0,9288`).
  2. Linear `Ridge R² = -0,017` di `EXP-12` menyembunyikan kebocoran non-linear berat (`SVC-RBF noise AUC = 0,8740`, `kNN-20 Homophily = 3,32×`, `post_hf_energy/blur R² = 0,663`, `c22/23` `47–58%` awan).
  3. `post_*` $R^2$ berkorelasi `0,974–0,993` dengan latar belakang statis `bg_out`, bukan perubahan bencana.
  4. `EXP-12` memiliki Silhouette negatif di semua 4 backbone independen (`-0,024` s/d `-0,034`), `Cross-Backbone 20-NN Lift = 0,1112` (vs `EXP-05` `0,5885`), dan `Montage Exemplar Accuracy = 15–17%`.
  5. `EXP-12` segera dicabut dari antrean `auto_submit_quota_guard.py`.
- **Scorecard V2 (`src/metrics_v2.py`) Dikunci**: `BC-CNR >= 1,20`, `BiomeNMI <= 0,15`, `PRE_ONLY ARI <= 0,20`, `LOBO_MeanLift >= 3,50`, Nonlinear Artifact `kNN/RF R² < 0,15` & `SVC AUC < 0,65` & `Homophily < 1,50×`, `80%-Subsample ARI >= 0,72`, `Montage Exemplar Acc >= 40%`.
- **Bukti Konstruktif M4**: `MultiBB_ChgDeconf` (gabungan residual perubahan 4 backbone `v5_imp - v5_pm`, `v3_imp - v3_pm`, `Swin_PreRes`, `ConvNeXt_PreRes` + dekonfounding RBF non-linear) langsung menembus `BC-CNR = 1,24–1,39` dan `LOBO_MeanLift = 4,80`.


---

### Refleksi #7 — Aktivasi Protokol Anti-Plateau (Kegagalan Tambal-Sulam Frozen Embeddings `EXP-13` s/d `EXP-16B`)
- **Exp IDs**: `EXP-13`, `EXP-13B`, `EXP-13C`, `EXP-13D`, `EXP-14`, `EXP-15`, `EXP-16`, `EXP-16B`
- **Pola Kegagalan Berulang (Terbukti oleh Audit Subagent & Inspeksi Visual Manusia)**:
  1. **Dinding Matematis Post-Hoc Deconfounding pada Frozen Embeddings**:
     - Jika deconfounding terlalu lemah (`EXP-13`, `EXP-16`, `EXP-16B`): `SVC-RBF Noise AUC = 0.90–0.99`, `blur R² = 0.50–0.68`, dan pada 2.945 sampel non-clean fisikanya terbalik (`ash corr = -0.08`, `Volcano` jadi cluster paling buram).
     - Jika deconfounding terlalu agresif (`EXP-13B` ISWT+GCCA, `EXP-13D` Clean-Anchor CORAL): sinyal bencana hancur (`EXP-13B` kNN `R² <= 0`) atau cluster tidak terbaca mata manusia (`EXP-13D` 0/8 bencana, `EXP-14` mencampur foto laut dengan gedung).
  2. **Circular CV & Drift Self-Training (`EXP-16B`)**:
     - 5-Fold CV `0.913` pada 235 clean-core terbukti 94% sirkular (backbone independen `Swin+ConvNeXt` hanya `0.353`).
     - 3 ronde self-training memangkas `char_contrast η²` sebesar `-42%` (`0.0113 -> 0.0065`) dan memperburuk 3/4 backbone `LOBO`.
  3. **Batas Inspeksi Visual Clean-Core (`n=235`)**: Meski `Volcano (c00)` dan `Tsunami (c04)` terlihat jelas di `EXP-16`, 3–4 cluster sisanya (`c01, c02, c05`) masih didominasi ubin utuh/ambigu.
- **BANNED-LIST (Aktif per `kaggle-competitive-harness` Langkah D)**:
  - **DILARANG** menambah tambal-sulam post-hoc (`CORAL`/`ISWT`/`Ridge`/`Clean-Anchor`) lagi di atas embedding *frozen* yang sama (`EXP-16C` ditunda/dibatalkan).
  - **DILARANG** menjalankan self-training multi-ronde sebelum ruang fitur lulus seluruh Gate 1 & Gate 3 V2.1 (termasuk `blur_post_low_hf` dan CV lintas-backbone non-sirkular).
- **Arah Ortogonal Wajib (Checkpoint #2)**: Beralih dari post-hoc frozen features ke perbaikan di level piksel/model: **(Cabang A)** End-to-End Self-Supervised Fine-Tuning anti-korupsi di Kaggle GPU tanpa merusak warna spektral, **(Cabang B)** Restorasi & Normalisasi Piksel (rotasi sembarang, equalisasi ketajaman/blur, normalisasi eksposur robust) sebelum ekstraksi, atau **(Cabang C)** Model Perubahan Spasial (`32×32` patch-map topology / SwAV-Sinkhorn online clustering di GPU).


---

### Refleksi #8 — Bukti Definitif Public LB `EXP-21` (`0.17146` ≈ Acak `0.167`): Jalur Pure-Change / Biome-Stripping Resmi Mati
- **Exp ID**: `EXP-21` (`ref 59024900`, `MD5=8e74422a31beb3c9d5e420a63d4410db`)
- **Hasil**: Public LB = **`0.17146`** (tepat di tebakan acak 6 kelas `0.167`), meskipun `EXP-21` lulus penuh seluruh gate anti-korupsi (`max_R2 = 0.044`, `Hom = 1.006x`, 5/5 korupsi `<= 0.015`, `BC-CNR = 2.33`, 7/7 korelasi Clean vs NonClean positif, 0 swap fisika).
- **Korelasi Terbukti Across All 5 LB Submissions**:
  - `EXP-05` (`PRE_ONLY ARI = 0.518`, `BNMI = 0.249`) → **`0.30322`**
  - `Hilal` (`PRE_ONLY ARI = 0.208`, `BNMI = 0.189`) → `0.19454`
  - `EXP-07R` (`BNMI ~ 0.14`) → `0.19317`
  - `EXP-21` (`PRE_ONLY ARI = 0.042`, `BNMI = 0.036`) → **`0.17146`**
- **Kesimpulan Mutlak**: Membuang konteks wilayah/event `PRE.JPG` (`BiomeNMI <= 0.15`, `PRE_ONLY ARI <= 0.20` di Scorecard V2) justru **membuang sinyal utama kompetisi** (konsisten dengan inspeksi mata manusia pada zoom 1:1 bahwa 75–85% ubin tidak punya kerusakan kasat mata).
- **Arah Pivot Wajib untuk 2 Sisa Kuota `2026-11-28 UTC`**: **HENTIKAN** pure-change / biome-stripping. Gunakan **`V8 Full-24-Block LoRA` (`sat_v8_pre_cls` + `sat_v8_post_cls`)** — yang sudah bebas noise (`Hom = 1.22x`), bebas blur (`Cabang B`), bebas `delta_L` — dengan **MENJAGA penuh konteks wilayah/event `PRE+POST`** (seperti `EXP-05` tapi 10× lebih bersih dari korupsi!).

## Refleksi #9 (2026-11-28 10:00 WIB) — `EXP-22` (V8 LoRA-24 Event/Region Multi-Backbone Parity) Siap Audit & Submit
- **Arsitektur**: `V8 LoRA-24 [PRE, POST]` (weight `1.80`, noise-free raw) + synthetic-deconfounded `V8_chg` (`0.35`) + `DINOv2-Reg4` (`1.00`) + `Swin` (`0.75`) + `ConvNeXt` (`0.65`) + stable `Reg4 Patch-OT` (`0.22`). OOF-Ridge deconfounding HANYA pada 4 korupsi sintetis (`noise`, `cloud`, `clip`, `delta_L`) pada non-V8 `POST` — **menjaga penuh konteks event/wilayah `PRE+POST`**.
- **Peningkatan Terukur vs `EXP-05` (`0.30322` LB)**:
  - `post_noise_med η²`: **`0.0002–0.0004`** (6–11× lebih bersih dari `EXP-05 = 0.0023`).
  - `delta_L_mean η²`: **`0.0053–0.0077`** (2–3× lebih bersih dari `EXP-05 = 0.0164`).
  - `post_cloud_frac η²`: **`0.0198–0.0254`** (setara/lebih bersih dari `EXP-05 = 0.0231`).
  - **Clean-vs-NonClean Non-Inversion**: **`r = +0.8185` (`22A`) / `+0.8242` (`22C`)** (nol inversi fisik!).
  - **Multi-Backbone LOBO Lift**: **`3.293×` (`22A`) / `3.196×` (`22C`)** di seluruh 4 backbone independen (`V8`, `Reg4`, `Swin`, `ConvNeXt`).
  - **2 Kandidat Siap Submit** (checkpoint tersimpan di `models/exp22_v8_event_parity_ckpt/exp22_model.joblib`):
    1. **`EXP-22A` (`exp22a_v8_event_physv2.csv`)**: Exact `EXP-05` PhysV2 Sinkhorn rule di ruang `V8` — `Earthquake = 22.01%` (persis prior LB), `NormEnt = 0.9820`, `LOBO = 3.293×`, menjaga debris pesisir di `Tsunami` (`21.67%`) dan menghapus laut dari `Volcano` (`pre_water = -0.21`).
    2. **`EXP-22C` (`exp22c_v8_event_blend.csv`)**: Blend 35% PhysV2 + 65% PhysV3-Fixed — `FamParityARI = 0.3109` (lebih tinggi), `PRE_ARI = 0.4837`, `Explosion` lebih tajam ke urban/blast (`pre_edge = +0.34, char = +0.33`), tapi `Earthquake = 27.55%` mengambil sebagian debris pesisir `Tsunami`.

## Refleksi #10 (2026-11-28 10:34 WIB) — Upgrade `EXP-22C-v2` (PCA-32 + GMM-tied + PhysV4 + Volcano-Split) & Audit Independen vs `EXP-22A`
- **3 Perbaikan Akar Masalah pada `EXP-22C`**:
  1. Proyeksi `X_exp22 (327-D)` → `L2-norm PCA-32` + mengganti `GMM-diag` 327-D menjadi `GMM-tied` di PCA-32: menaikkan `Boot10` `K=6` ke **`0.9531 (min 0.9311)`**, `ClsParity` dari `0.2067` → **`0.4065`** (2× lipat!), dan `LOBO_Lift` ke **`3.496×`**.
  2. `PhysV4` memperbaiki swap `Tsunami` ↔ `Earthquake` (menghukum `pre_coast_edge_frac` & `water_contrast` pada `Earthquake`) + kalibrasi Sinkhorn final menjaga `Earthquake = 21.89%` (bukan `27.55%`).
  3. **Temuan Auditor Independen (Flash, fresh context)**: `EXP-22A` peringkat #3 (terlemah pada stabilitas, paritas, LOBO, dan `Explosion` rusak). `EXP-22C-v2 K=6` peringkat #1 paling stabil & konsisten, tetapi punya 1 bug: 197 tile laut (`pre_water=+0.94`) masih menempel di `Volcano`.
  4. **Perbaikan Bedah (`EXP-22C-v2 K=6 + VolcSplit`, MD5 `f2841bf8904a843726692c6fa58fc712`)**: Sub-split visual murni `KMeans(2)` khusus di dalam cluster `Volcano` (417 tile) memisahkan bersih **220 tile abu vulkanik (`pre_water=-0.12, delta_ash=+0.31, disp=-0.72`)** vs **197 tile laut (`pre_water=+0.94, delta_ash=-0.02` → dipindah ke `Tsunami`)**, menghasilkan **6/6 kelas #1 pada signature fisiknya masing-masing** dengan `CleanVsNonClean_r = +0.8709`, `PRE_ARI = 0.5025`, `noise η² = 0.0008`, `clip η² = 0.0041`, `delta_L η² = 0.0061`.

## Refleksi #11 (2026-11-28 17:04 WIB) — Hasil Falsifikasi `EXP-23`, `EXP-24`, dan Peluncuran `EXP-25 (V9 BiTemporal GPU)`
- **`EXP-24` (`pre.jpg` Swath/MTF & Border-Stitching) — FALSIFIKASI GAGAL (`ABORT`)**:
  - `Swath/MTF` top-10 `V8_pre` lift hanya `1.48×` (target `>3×`), `Border Top<->Bot` hanya `1.28×`, `Lft<->Rgt` `1.27×`, dan `delta_L η² = 0.2633` + `blur η² = 0.1835`. **Dibatalkan otomatis** — tile tidak berbagi tepi mosaik langsung dan MTF/radiometri didominasi kecerahan/blur.
- **`EXP-23` (Mutual-kNN Louvain Event Graph + Epicenter-Only `PhysV5`) — HASIL TERBELAH (Stage 1 MENANG BESAR, Stage 2 GAGAL FALSIFIKASI)**:
  - **Stage 1 (Louvain Event Graph)**: **Modularity `Q = 0.7250`** (`K=14` komunitas event geografis alami, ukuran seimbang `110–451`), `post_noise_med η² = 0.0005`, dan **`blur_post_low_hf η² = 0.0791`** (3.3× lebih bersih dari `EXP-05 = 0.2589`!). Membuktikan secara matematis bahwa graf mutual-kNN `V8 [pre, post] + Reg4_pre` menangkap struktur komunitas event geografis yang sangat kuat.
  - **Stage 2 (Epicenter-Only `PhysV5` top-15%)**: **GAGAL Gerbang Falsifikasi** — `Gate 1 (50/50 Epicenter Split Agreement) = 47.9%` (jauh di bawah `85%`), `Gate 4 (Biome-Ablation) = 42.9%`, `Explosion SNR = -0.134`, `Tsunami` menyusut ke `8.99%`. Penyebab: mengambil 15% dari komunitas ~120 tile menyisakan hanya ~15 tile berisik untuk rumus RGB manual. **Jangan submit `EXP-23` raw ini**; pertahankan **Stage 1 Louvain `Q=0.7250`**, lalu ganti Stage 2 dengan pemetaan berbasis `V9` bi-temporal + stabilitas penuh komunitas!
- **`EXP-25` (`V9` Phase-Correlated Registration + `384px/512px` Bi-Temporal Intact-Patch Alignment LoRA-24)**:
  - Berhasil di-push ke Kaggle GPU (`syaaaja/datavidia26-task2-dinov3-sat-v9-bitemporal`, status `QUEUED` -> berjalan ~35–45 menit di cloud).

## Refleksi #12 (2026-11-28 19:15 WIB) — `EXP-23v2` (Louvain `Q=0.7250` Stage 2 Fixed) & Status `EXP-25 (V9)`
- **`EXP-23v2` (`exp23v2_louvain_calibrated.csv`, MD5 `48e4350c`)**:
  - Mengganti hard top-15% (`47.9%` split-half) dengan smooth clean-epicenter weighting (`0.50 + 0.50*sigmoid(sal)`) + `0.35*PhysV2 + 0.65*PhysV4` + difusi graf `W`:
  - **Gate 1 (50/50 Split-Half Agreement)** melonjak **`47.9%` -> `85.7%` (PASS `> 85%`)**!
  - **Korupsi Terbersih di `V8`**: `noise η² = 0.0004`, **`cloud η² = 0.0129`** (terendah dari semua model!), `clip η² = 0.0104`, **`blur η² = 0.1235`** (2.1× lebih bersih dari `EXP-05`).
  - **`V8 LOBO = 4.179×`** (tertinggi!), `CleanVsNonClean_r = +0.8708`, `Earthquake = 21.32%`.
  - **Kekurangan Jujur vs `EXP-22C-v2 K=6+VolcSplit`**: `Explosion` masih terlalu lebar (`20.5%`, `peak=+0.13`), `Earthquake` menyerap sebagian puing pesisir (`water_contrast=+0.28`), dan `ARI_EXP05 = 0.1356` lebih rendah dari `EXP-22C-v2 K=6+VolcSplit` (`0.3035`). Oleh karena itu **`EXP-22C-v2 K=6+VolcSplit` tetap #1 siap submit**, sementara `EXP-23v2` menjadi kandidat diversitas utama sambil menunggu `EXP-25 (V9)`.
- **`EXP-25` (`syaaaja/datavidia26-task2-dinov3-sat-v9-bitemporal`)**: Per `19:15 WIB` masih `QUEUED` di antrean GPU Kaggle (didorong pukul `17:00 WIB`). Akan langsung diunduh & diaudit begitu status menjadi `COMPLETE`.
