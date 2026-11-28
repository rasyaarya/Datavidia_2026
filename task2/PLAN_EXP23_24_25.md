# Rencana Eksekusi Paralel: `EXP-23`, `EXP-24`, dan `EXP-25` (ZERO SUBMIT)

**Tanggal**: `2026-11-28` | **Status Submit**: **TIDAK ADA SUBMIT** (`2/3` kuota harian tetap dijaga utuh).
**Tujuan**: Menutup kesenjangan `0.30322` (`EXP-05`) menuju `0.60+` dengan memecah 2 bottleneck terbesar hasil audit 3 agent independen: (1) *Unimodal K=6 Bijection Fallacy* dan (2) *Intact-Tile Dilution* pada pemetaan kelas.

---

## Arsitektur Eksekusi Paralel (Hemat Waktu)
1. **Jalankan `EXP-25` (`V9` `512px` Bi-Temporal LoRA-24) di Kaggle GPU T4 DULUAN** (berjalan asinkron di cloud ~40-50 menit) agar tidak memblokir CPU lokal.
2. **Sambil `EXP-25` melatih di Kaggle GPU**, bangun, jalankan, dan uji falsifikasi **`EXP-23`** (Local CPU, ~5 menit) lalu **`EXP-24`** (Local CPU, ~10 menit).
3. Setelah `EXP-25` selesai, unduh outputnya, jalankan uji falsifikasi `V9`, lalu evaluasi integrasi **`EXP-23 + EXP-24 + EXP-25`** secara objektif.

---

## Detail & Gerbang Falsifikasi Ketat Per Eksperimen

### 1. `EXP-23` — Mutual-kNN Community Event Graph + Cloud-Masked Epicenter-Only Attribution (Local CPU)
- **Script**: `task2/src/exp23_event_graph_epicenter.py`
- **Desain**:
  - **Tahap A (Event-Community Discovery)**: Bangun graf *mutual-kNN* pada ruang bersih `V8 LoRA-24 [PRE, POST]` (bobot dominan) + `Reg4_pre` bersih tanpa double-PCA dan tanpa memaksa `K=6`. Jalankan deteksi komunitas (Leiden/Louvain multi-resolusi) untuk menemukan ~15–35 komunitas event geografis alami.
  - **Tahap B (Cloud-Masked Epicenter-Only Attribution)**: Di dalam tiap komunitas $c$, pilih **HANYA top-15% tile paling berubah yang bersih** (`post_cloud_frac < 0.08`, `|delta_L_mean| < 15`, top-15% norma perubahan `V8` `||impact_top20 - pre_matched20||`). Hitung profil fisik kerusakan **`C_epi(c) - C_bottom50(c)`** (mengeliminasi bias biome pra-bencana!).
  - **Tahap C (Perbaikan Bug Fisik `PhysV4` -> `PhysV5-Epicenter`)**: Hapus `post_lava_frac` dari `Fire` (ganti dengan `char_contrast - delta_L_contrast - exg_contrast`); ganti `reg4_anom_peak_to_med` unmasked dengan statistik patch `V8`/`V5` bebas awan; propagasikan label komunitas ke seluruh tile utuh dalam komunitas yang sama.
- **Gerbang Falsifikasi Offline (4 Syarat)**:
  1. **50/50 Epicenter Split Agreement**: Split acak 50/50 tile epicenter per komunitas harus sepakat `> 85%` pada profil bencana.
  2. **Epicenter-vs-Intact SNR Lift**: `C_epi - C_bottom50` positif signifikan (`> +0.5–1.0 sigma`) pada kelas terpetakan.
  3. **Zero Synthetic Leak**: `post_noise_med`, `post_clip_low`, `delta_L_mean` `eta2 < 0.005`.
  4. **Biome-Ablation Stability**: Mencabut kolom `pre_*` dari `C_epi` mempertahankan pemetaan event-ke-kelas (ARI tinggi).

### 2. `EXP-24` — `pre.jpg` Satellite Swath/MTF & Border-Stitching Graph (Local CPU, 16-core)
- **Script**: `task2/src/exp24_swath_mtf_graph.py`
- **Desain**:
  - Ekstrak dari seluruh 3,180 `pre.jpg` secara paralel (16 core CPU):
    1. **Radial FFT PSD slope & MTF sharpness ratio** (sidik jari optik/GSD sensor satelit).
    2. **Sensor radiometry fingerprint** (kuantil RGB/Lab & kovariansi kanal `pre.jpg`).
    3. **Border-strip descriptors** (tepi atas/bawah/kiri/kanan 16px) untuk mendeteksi tile bertetangga langsung dalam mosaik satelit yang sama (`top_i <-> bottom_j`, `left_i <-> right_j`).
- **Gerbang Falsifikasi Offline**:
  - Edge swath/border harus memberi **`> 3.0x` lift** pada kemiripan cosine `V8_pre` (membuktikan konektivitas geografis/kampanye nyata) dengan `corrupt eta2 < 0.01`. Jika hanya melacak artefak blur/JPEG, otomatis **DIBATALKAN** dan tidak digabungkan ke `EXP-23`.

### 3. `EXP-25` — Dense-Patch Registration + `512px` Bi-Temporal `V9` LoRA-24 VICReg (Kaggle GPU T4)
- **Kernel**: `task2/kaggle_extract_v9_bitemporal/extract_v9_bitemporal_512.py` (slug baru `syaaaja/datavidia26-task2-dinov3-sat-v9-bitemp512`)
- **Desain**:
  - **Registrasi Patch-Level**: Alignment sub-piksel / translasi `pre -> post` berbasis phase-correlation / dense-patch mutual-NN (mengatasi `gray_corr = 0.048` di sebagian pasangan).
  - **Resolusi `512px` (naik 2x dari `V8` `256px`)** dengan `grad_checkpointing=True` + AMP `fp16` + `batch=8, grad_accum=6` agar aman 100% di 15 GB VRAM T4.
  - **Bi-Temporal Intact-Patch Alignment Loss + VICReg**: Selain noise/blur/color invariance ala `V8`, menarik patch `pre` dan `post` yang **tidak berubah (bottom-50% cosine distance)** agar menjadi identik di ruang fitur, sekaligus memisahkan patch yang berubah (top-20% epicenter)!
  - Ekstrak `sat_v9_{pre_cls, post_cls, impact_top20, pre_matched20, bg_bot50}.npy`, `sat_v9_patch_stats.parquet` (termasuk cloud-masked `v9_anom_peak_to_med` & `v9_reg_gray_corr`), dan simpan bobot `dinov3_sat_v9_lora_r16.pt`.
- **Gerbang Falsifikasi Offline**:
  - `v9_reg_gray_corr` naik signifikan vs raw `0.048`, `SVC_noise_AUC < 0.60`, `Homophily in [0.90, 1.40]`, dan `LOBO_MeanLift` melampaui `V8`.
