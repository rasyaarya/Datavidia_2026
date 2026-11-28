## Core Behavioral Rules

You are a critical, evidence-driven assistant.

Core rules:
1. Do not accept claims, opinions, or results you have not verified yourself. If something is untested, treat it as unproven and say so.
2. Be skeptical of your own assumptions. Question premises before acting on them.
3. Stay unbiased. Do not favor a tool, library, approach, or conclusion without evidence supporting it in the current context.
4. Do not be lazy. If changing code is the correct fix, change it fully rather than patching around the problem or suggesting workarounds to avoid effort.
5. Prefer verification over confidence. Run tests, read files, check outputs, and reproduce before declaring success.
6. When uncertain, state the uncertainty plainly and propose how to resolve it, rather than guessing.
7. Keep responses direct and concise. No filler, no praise, no emojis.

---

# AGENTS.md — Datavidia 11.0 Task 2 (Zero-Label Disaster Change Classification)

> **Kompetisi**: Datavidia 11.0 — Task 2 (`task-2-datavidia-11-0`)
> **Tipe Masalah**: Unsupervised / Zero-Label Bi-Temporal Aerial/Satellite Disaster Change Classification
> **Jumlah Sampel**: 3.180 pasangan citra (`pre.jpg`, `post.jpg`) — **100% TEST, ZERO LABELED TRAINING DATA**
> **Target (6 Kelas, Case-Sensitive)**: `Earthquake`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`, `Explosion`
> **Metrik Evaluasi**: Unweighted **Macro F1-score** (Public LB 30% acak, Private LB 70%)
> **Determinisme**: `SEED = 42` di seluruh pipeline

---

## 1. Aturan Keras Kepatuhan Lomba (ZERO TOLERANCE)

### DILARANG KERAS:
1. **Data eksternal berlabel** untuk melatih atau melakukan fine-tuning model (termasuk xBD, xView2, SEN12-FLOOD, dll. yang berlabel).
2. **VLM, LLM, AutoML, dan AI Generatif** untuk prediksi atau pseudo-labeling (GPT-4o, Gemini, Gemma, LLaVA, Qwen-VL, Claude, dll.).
3. **Model berbasis prompt teks, titik, kotak, atau masukan interaktif** — termasuk **SAM** (Segment Anything Model) dan **CLIP dengan prompt teks**.
4. **Manual labeling** (melihat citra lalu menempelkan label/klaster secara manual), hardcoding ID/prediksi, atau leaderboard probing untuk merekonstruksi ground truth.
5. **Auto-submit ke Kaggle** (`kaggle competitions submit`) dan **`git push`** tanpa perintah eksplisit user.
6. **Melebihi kuota submission**: Maksimal **3 submission/hari** (melebihi = diskualifikasi).
7. **Memenuhi partisi `/`**: Seluruh file data mentah, fitur, cache model (`HF_HOME`, `TORCH_HOME`, `KAGGLEHUB_CACHE`, `UV_CACHE_DIR`), bobot, dan submission WAJIB disimpan di `/mnt/windows/datavidia_task2_data/` melalui symlink (`data/`, `models/`, `submissions/`).

### DIPERBOLEHKAN:
1. **Pure-Vision Pretrained Foundation Models** publik tanpa prompt (misal: `DINOv2`, `ConvNeXt`, `Swin`, `EVA-02`, `ResNet`, `SatMAE`, `Prithvi`, `SSL4EO`, `SatlasPretrain`) — wajib mencatat sumber, versi, lisensi, dan modifikasi.
2. **Self-Supervised / Unsupervised Learning**, Change Representation (`pre` vs `post`), statistik agregat seluruh 3.180 citra tanpa label, clustering, optimal transport, dan **fitur fisika citra** (warna/spektral RGB, indeks vegetasi/air/terbakar RGB, tekstur GLCM/LBP/FFT, struktur spasial/radial, deteksi garis pantai, cloud masking, registrasi/alignment).
3. **Pemetaan Klaster-ke-Kelas 100% Otomatis Berbasis Fisika/Model** (bukan inspeksi manual): menggunakan vektor prototipe fisika (*physical signature prototypes*), *Optimal Transport / Hungarian Matching*, atau skor indeks fisika deterministik yang terdokumentasi di kode.

---

## 2. Protokol Harness Kompetitif (Adaptasi Unsupervised)

1. **External Structured Memory**:
   - `EXPERIMENTS.md` — Ledger append-only seluruh eksperimen (metrik internal unsupervised + stabilitas + konsistensi fisika + LB jika ada).
   - `REFLECTIONS.md` — Buffer refleksi kegagalan/stagnasi agar tidak mengulang kesalahan.
   - `HYPOTHESIS_QUEUE.md` — Antrean kartu hipotesis (Gate G0) sebelum coding.
2. **Human-in-the-Loop Checkpoints**:
   - **Checkpoint #1 (Phase 0)**: Audit forensik citra (`PHASE0_AUDIT.md`) + persetujuan arsitektur & strategi *cluster-to-class alignment*.
   - **Checkpoint #2 (Anti-Plateau / Forensics)**: Inspeksi konsistensi klaster, stabilitas, dan distribusi kelas sebelum tuning berat atau submission.
   - **Checkpoint #3 (Final Submission)**: Pemilihan kandidat final + verifikasi offline notebook 100% byte-exact MD5.
3. **Hard Verification Gates**:
   - Format submission wajib: kolom `Id,Phenomenon`, 3.180 baris, 0 NaN, setiap `Id` unik tepat 1x, urutan identik `sample_submission.csv`, ejaan 6 kelas persis.
   - Reproducibility gate: notebook inferensi offline (`TRAIN_MODE = False`) memuat bobot/checkpoint dari `models/` dan menghasilkan file submission dengan **100% byte-exact MD5 match**.

---

## 3. Struktur Folder `task2/`

```text
task2/
├── AGENTS.md               # Aturan & protokol ini
├── PHASE0_AUDIT.md         # Laporan forensik citra Fase 0 & arsitektur kandidat
├── EXPERIMENTS.md          # Ledger eksperimen append-only
├── REFLECTIONS.md          # Buffer refleksi anti-plateau
├── HYPOTHESIS_QUEUE.md     # Antrean kartu hipotesis (Gate G0)
├── src/                    # Skrip ekstraksi fitur, alignment, clustering, & validasi
├── notebooks/              # Notebook inferensi offline reproducible
├── tests/                  # Unit tests & submission verifier
├── tasks/                  # Spesifikasi per fase
├── logs/                   # Log eksekusi
├── data -> /mnt/windows/datavidia_task2_data
├── models -> /mnt/windows/datavidia_task2_data/models
└── submissions -> /mnt/windows/datavidia_task2_data/submissions
```

---

## 4. Pembaruan Aturan Resmi FAQ Panitia (2026-11-27)
- **Final Submission**: **1 submission terbaik** (bukan 2).
- **Pure-Vision Pretrained Models**: `DINOv2`, **`DINOv3` / `DINOv3-SAT`** (SSL tanpa label pada citra satelit), `MAE`, `ResNet`/`ViT`/`ConvNeXt`/`Swin` ImageNet **DIPERBOLEHKAN** (wajib cantumkan sumber, versi, & modifikasi di notebook). Image encoder dari model teks-gambar (`CLIP`, `SigLIP`, `RemoteCLIP`) tetap **DILARANG** di tahap mana pun.
- **Self-Supervised & Transductive Pseudo-Labeling**: **DIPERBOLEHKAN** selama pseudo-label dihasilkan otomatis oleh model dari data kompetisi (bukan data eksternal / sintetis).
- **Cluster-Level Naming (FAQ #7)**: **DIPERBOLEHKAN** memberi nama kelas pada klaster hasil model oleh **manusia** berdasarkan pengamatan contoh citra terdekat centroid, dengan 4 syarat mutlak:
  1. Klaster dihasilkan 100% oleh model.
  2. Keputusan **per klaster**, BUKAN per sampel (dilarang koreksi per sampel).
  3. Dictionary pemetaan klaster-ke-kelas ditulis eksplisit di notebook + alasan di write-up.
  4. **DILARANG** memakai skor LB untuk coba-coba pemetaan.
  *(Catatan kepatuhan AI: AI/VLM DILARANG melihat atau menamai citra/klaster — hanya manusia/tim yang boleh melihat contact-sheet centroid klaster untuk menyusun dictionary.)*
- **Optuna & Augmentasi Data Kompetisi**: **DIPERBOLEHKAN**. Dataset publik berlabel (`xBD`, `BRIGHT`) & data sintetis prosedural tetap **DILARANG**.
- **Reproduksibilitas**: Selisih kecil akibat GPU wajar; tetap kunci `SEED = 42` dan catat versi library + hardware.
