# Datavidia 11.0 — Task 2: Zero-Label Bi-Temporal Satellite Disaster Classification

Dokumentasi lengkap status terkini, temuan ilmiah, sejarah eksperimen, dan panduan reproduksi untuk **Task 2 (`task-2-datavidia-11-0`)** pada branch `rasya`.

> **Status Terkini (`2026-11-28 19:15 WIB`)**:
> - **Champion Public LB saat ini**: `EXP-05` (`0.30322` Macro F1).
> - **Kandidat #1 Siap Submit (BELUM disubmit)**: **`EXP-22C-v2 K=6+VolcSplit`** (`exp22c_v2_k6_volcsplit.csv`, MD5 `f2841bf8904a843726692c6fa58fc712`) & alternatif konservatif **`EXP-22C-v2 K=6`** (`0f73ab62`).
> - **Eksperimen Baru (`EXP-23` / `EXP-23v2` / `EXP-24` / `EXP-25`)**:
>   - `EXP-24` (`Swath/MTF + Border-Stitching`): **GUGUR falsifikasi** (`lift 1.48x`, `delta_L eta2=0.263`) -> dibatalkan otomatis.
>   - `EXP-23v2` (`Louvain K=14, Q=0.7250` + smooth clean-epicenter): **PASS Gate 1 (`85.7%` split-half)**, `cloud eta2=0.0129` & `blur eta2=0.1235` terbersih, `V8 LOBO=4.179x` (`exp23v2_louvain_calibrated.csv`, MD5 `48e4350c`), tetapi `Explosion` masih lebar (`20.5%`) sehingga tetap di bawah `EXP-22C-v2 K=6+VolcSplit`.
>   - `EXP-25` (`V9` Phase-Correlated Registration + `384px/512px` Bi-Temporal LoRA-24): **LIVE `QUEUED` di Kaggle GPU** (`syaaaja/datavidia26-task2-dinov3-sat-v9-bitemporal`).
> - **Kuota Submit (`2026-11-28 UTC`)**: `1/3` terpakai (`EXP-21`), **`2/3` masih tersisa** (reset `2026-11-29 07:00 WIB`).

---

## 1. Deskripsi Masalah & Aturan Ketat
- **Dataset**: 3,180 pasangan citra satelit/aerial bi-temporal (`Fenomena/<Id>/pre.jpg` dan `post.jpg`, `1024x1024` RGB, 0 corrupt, 0 EXIF). **ZERO data latih berlabel.**
- **Target (6 Kelas, Case-Sensitive)**: `Earthquake`, `Explosion`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`.
- **Metrik**: Unweighted **Macro F1-score** (Public LB 30%, Private LB 70%).
- **Clue Prior**: Prediksi `all-Earthquake` menghasilkan `~0.06` Macro F1 -> proporsi asli `Earthquake` sekitar **`21–22%`**.
- **Kepatuhan 100% Pure-Vision**:
  - **ZERO** external labeled data, **ZERO** VLM/LLM/CLIP/SigLIP/RemoteCLIP/SAM/text-prompting, **ZERO** manual labeling per-sample, **ZERO** LB probing.
  - Semua model bersifat deterministik (`SEED = 42`) dan checkpoint tersimpan untuk inferensi offline byte-exact.

---

## 2. Riwayat Public LB & Temuan Kunci (WAJIB BACA!)

| Submission | Pendekatan | `PRE_ONLY` 5-CV ARI | `BiomeNMI` | Public LB Macro F1 | Kesimpulan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`EXP-05`** (`offline_verified_champion.csv`) | 5-Backbone `[PRE, POST]` K=12 Parity Blend + PhysV2 Sinkhorn | `0.518` | `0.249` | **`0.30322`** | **CHAMPION SAAT INI** — konteks wilayah/event `PRE+POST` sangat vital. |
| `Hilal Raw` (`origin/hilal:datavidia-2`) | Multi-backbone + Round-2 pseudo-label | `0.208` | `0.189` | `0.19454` | Terkonfirmasi blur-confounded (`blur eta2 = 0.230`) & circular CV (`0.901`). |
| `EXP-07R` | DINOv3-SAT orthogonalized | `~0.14` | `~0.14` | `0.19317` | Terlalu banyak membuang konteks wilayah + bias `PhysDiag`. |
| **`EXP-21`** (`exp21_v8_v6_k12_fixed.csv`) | Pure-Change / Biome-Stripped K=12 (V8+V6+Reg4+Swin+ConvNeXt) | `0.042` | `0.036` | **`0.17146`** | **PEMBUKTIAN DEFINITIF (Setara Random `0.167`)**: Pure-change / biome-stripping **MATI TOTAL**! |

### Pelajaran Ilmiah Terpenting (Refleksi #8)
1. **75–85% tile di dataset ini tampak utuh secara visual** (terverifikasi pada resolusi native `1024x1024`), tetapi 3,180 tile berasal dari sejumlah kecil **event bencana geografis nyata** (`Reg4_pre` 1-NN median cosine = `0.836`).
2. **Menghapus informasi `PRE` / biome (`BiomeNMI <= 0.15`) menghancurkan sinyal klasifikasi** (`EXP-21 = 0.17146`), meskipun semua artefak korupsi sudah nol.
3. **Kunci yang benar**: **JAGA penuh konteks event/wilayah `PRE+POST`**, namun **hilangkan korupsi sintetis (`post_noise_med`, `post_cloud_frac`, `post_clip_low`, `delta_L_mean`)** di level representasi (`V8 Full-24-Block LoRA`) + deconfounding OOF-Ridge ringan hanya pada korupsi sintetis (JANGAN buang `blur` karena berkorelasi alami dengan biome).

---

## 3. Delapan Ekstraksi GPU Kaggle (Pure-Vision)
Seluruh script ekstraksi GPU tersedia di `task2/kaggle_extract*` (output berat `.npy`/`.pt`/`.parquet` berada di luar git pada `/mnt/windows/datavidia_task2_data/`):
1. `kaggle_extract/` (`v1`): `DINOv2-L` (392px), `ConvNeXt-L` (`s3/s4`), `Swin-L` + TTA-300.
2. `kaggle_extract_v2/` (`v2`): `DINOv2-Reg4-L` (518px, `37x37` patch stats) + `MAE-L` + TTA-300.
3. `kaggle_extract_v3/` (`v3`): Change-attended patch pooling + `v3_same_image_masked_physics.parquet` (`char/ash/water/exg_contrast`).
4. `kaggle_extract_v4/` (`v4`): `DINOv3-SAT` (512px) raw + RANSAC audit.
5. `kaggle_extract_v5/` (`v5`): `DINOv3-SAT` D4-512 conditional denoising + border masking.
6. `kaggle_extract_v6/` (`v6`): Cabang B (sharpness + Lab L-channel matching) + Cabang A (8-epoch VICReg last 2 blocks).
7. `kaggle_extract_v7_cabang_c/` (`v7`): `5x32x32` spatial change-topology maps + 2D CNN SwAV/Sinkhorn.
8. **`kaggle_extract_v8_lora/` (`v8` — Breakthrough Representasi)**: **Full-24-Block LoRA (`r=16, alpha=32` pada `qkv` & `proj` di seluruh `blocks[0..23]`) 12-epoch VICReg SSL pada `DINOv3-SAT`** (`dinov3_sat_v8_lora_r16.pt`). Menghilangkan noise sintetis langsung di representasi (`kNN-20 Noise Homophily`: `15.43x (V5)` -> `0.987x (V8 [PRE, POST] RAW)`, `SVC_AUC = 0.5521 RAW`, `noise eta2 = 0.0002–0.0008`).

---

## 4. Evolusi `EXP-22` & Perbandingan Kandidat Siap Submit

Pipeline `EXP-22` ([src/exp22_v8_event_parity.py](src/exp22_v8_event_parity.py) & [src/exp22c_v2_upgrade.py](src/exp22c_v2_upgrade.py)) menggabungkan `V8 LoRA-24 [PRE, POST]` (bobot `1.80`, raw bebas noise) + syn-deconfounded `V8_chg` (`0.35`) + `DINOv2-Reg4` (`1.00`) + `Swin` (`0.75`) + `ConvNeXt` (`0.65`) + `Reg4 Patch-OT` (`0.22`).

Pada **`EXP-22C-v2`**, kami memperbaiki 3 akar masalah dari `EXP-22A/22C` v1:
1. Proyeksi `327-D -> L2-norm PCA-32` + mengganti `GMM-diag` 327-D menjadi **`GMM-tied`** di PCA-32 -> `Bootstrap-10 ARI` melonjak `0.582 -> 0.953`, `3-Family Parity` melonjak `0.207 -> 0.407`, `LOBO Lift` ke `3.496x`.
2. `PhysV4` memisahkan bersih puing pesisir `Tsunami` dari `Earthquake` daratan + kalibrasi Sinkhorn final menjaga `Earthquake = 21.89%`.
3. Sub-split visual murni `KMeans(2)` khusus pada cluster `Volcano` (417 tile) di `K=6` memisahkan **220 tile abu vulkanik (`pre_water=-0.12, delta_ash=+0.31`)** dari **197 tile laut (`pre_water=+0.94` -> dipindah ke `Tsunami`)**.

| Metrik Audit | `EXP-05` (`0.30322` LB) | `EXP-22A` (#3 Auditor) | `EXP-22C-v2 K=10` (#2 Auditor) | `EXP-22C-v2 K=6` (#1 Auditor) | **`EXP-22C-v2 K=6+VolcSplit`** (Fix Bedah #1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bootstrap-10 ARI (mean / min)** | N/A | `0.582 / 0.504` | `0.774 / 0.531` | **`0.953 / 0.931`** | **`0.953 / 0.931`** (basis K=6) |
| **3-Family Class Parity ARI** | N/A | `0.2067` | `0.3752` | **`0.4065`** | **`0.4065`** (basis K=6) |
| **Cosine Sil (`Raw 327D`)** | N/A | `+0.0442` | `+0.0520` | **`+0.0621`** | `+0.0511` |
| **Multi-Backbone LOBO Lift** | N/A | `3.293x` | `3.356x` | **`3.496x`** | `3.260x` |
| **`PRE_ONLY` 5-CV ARI** | `0.518` | `0.4326` | `0.4484` | **`0.5043`** | **`0.5025`** |
| **Clean vs NonClean $r$** | N/A | `+0.8185` | `+0.8742` | **`+0.8773`** | **`+0.8709`** |
| **`noise / cloud / clip / dL` $\eta^2$** | `.002/.023/.015/.016` | `.0004/.025/.007/.008` | `.0005/.030/.007/.005` | `.0008/.023/.016/.008` | **`.0008/.024/.004/.006`** |
| **`blur` $\eta^2$** | `0.2589` | `0.1834` | `0.1671` | `0.2019` | **`0.1654`** |
| **6/6 Kelas #1 Signature Fisik?** | 4/6 | 5/6 (`Explosion` gagal) | 6/6 (179 Hurr->Volc) | 5/6 (197 laut di Volc) | **6/6 BERSIH** |
| **Distribusi Kelas (%)** | Eq23 Hu21 Ts20 Vo14 Fi14 Ex8 | Eq22 Ts22 Hu17 Vo14 Fi14 Ex10 | Eq22 Ts20 Hu18 Fi15 Vo15 Ex11 | Eq22 Ts18 Hu18 Fi15 Ex13 Vo13 | Eq22 Ts25 Hu18 Fi15 Ex13 Vo7 |

### Tradeoff Kunci Sebelum Submit
- **`EXP-22C-v2 K=6+VolcSplit`** (`f2841bf8`): 6/6 kelas #1 pada signature fisik, `Volcano` bebas laut (`pre_water=-0.12`), korupsi terbersih. Catatan: porsi `Volcano = 6.92%` (presisi tinggi, risiko recall lebih rendah jika prior asli `Volcano ~ 12–15%`).
- **`EXP-22C-v2 K=6`** (`0f73ab62`): `LOBO` (`3.496x`), `Sil` (`+0.0621`), `NormEnt` (`0.9903`), dan `ARI_EXP05` (`0.3381`) tertinggi dengan `Volcano = 13.11%`, namun masih membawa 197 tile laut di `Volcano`.

---

## 5. Struktur Direktori & Dokumen Penting
- `task2/README.md` — Ringkasan eksekutif & handoff lengkap (file ini).
- `task2/REFLECTIONS.md` — Log refleksi kronologis (Refleksi #1 s/d #10, termasuk banned-list anti-plateau).
- `task2/PHASE0_AUDIT.md` — Audit forensik distribusi awal, korupsi sintetis, dan struktur data.
- `task2/EXPERIMENTS.md` & `task2/HYPOTHESIS_QUEUE.md` — Riwayat eksperimen awal & antrean hipotesis.
- `task2/AGENTS.md` — Aturan kompetisi, guardrails, dan protokol anti-leakage Task 2.
- `task2/src/exp05_five_backbone_parity.py` — Champion Public LB `0.30322`.
- `task2/src/exp22_v8_event_parity.py` — Representasi `V8 LoRA-24` + 4-backbone parity (`EXP-22A/B/C`).
- `task2/src/exp22c_v2_upgrade.py` — Upgrade `EXP-22C-v2` (`PCA-32 + GMM-tied + PhysV4`).
- `task2/src/metrics_v2.py` — Scorecard V2.1 (`LOBO`, `PRE_ONLY`, nonlinear confounders, non-inversion).
- `task2/tests/verify_submission.py` — Gate verifikasi wajib submission (`3180` rows, 0 NaN, exact ID order, MD5).

## 6. Cara Reproduksi Cepat
```bash
# 1. Jalankan representasi & baseline EXP-22
python task2/src/exp22_v8_event_parity.py

# 2. Jalankan upgrade EXP-22C-v2 (PCA-32 + GMM-tied + PhysV4)
python task2/src/exp22c_v2_upgrade.py

# 3. Verifikasi submission
python task2/tests/verify_submission.py /mnt/windows/datavidia_task2_data/submissions/exp22c_v2_k6_volcsplit.csv
```
