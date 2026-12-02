# Episodic Reflection Buffer (Anti-Plateau Memory)

> Catat setiap eksperimen yang **gagal atau stagnan** beserta akar penyebabnya agar tidak pernah diulang oleh Coordinator maupun Fresh-Context Subagents.

## Banned-List Awal (Aturan Lomba & Anti-Anchoring)
- **DILARANG**: Menggunakan model AutoML atau LLM (GPT, Claude, Gemini, Llama, Qwen, dll.) untuk menghasilkan prediksi (aturan keras Guidebook Datavidia 11.0 poin 4).
- **DILARANG**: Menyalin fitur/model dari Task 1/Task 2 tanpa bukti DGP dari data mentah Task 3.
- **DILARANG**: Mengisi `pred_2 == pred_1` pada submission final karena menyia-nyiakan peluang metrik `Accuracy@2`.

## Log Refleksi

### EXP-01 (Falsified — Trigger Kriteria Falsifikasi `< 20%` Acc@2)
- **Hipotesis yang Diuji**: Baseline Encoder-Decoder Character Transformer (6E+4D, `d=384`, 20.1M) memprediksi langsung kata terakhir (`Direct Last-Word`) dari 6–12 kalimat support.
- **Hasil**: `Test-Weighted CV Acc@2 = 0.00018` (`Unseen T = 0.00020`, `Seen TR = 0.00000`), train loss macet di `2.5311` (entropi unigram huruf `a-z`) setelah 8 epoch (77 menit).
- **Akar Penyebab Kegagalan (Terbukti dari Log)**:
  1. **Bug Presisi Hardware T4 (`bfloat16` software emulation)**: Kaggle menyediakan `2x Tesla T4` (Turing `sm_75`). `torch.cuda.is_bf16_supported()` mengembalikan `True` via emulasi software yang ~4–5x lebih lambat (`540s/epoch` -> hanya sempat 8 epoch / 7.144 step). Wajib cek `get_device_capability()[0] >= 8` untuk `bf16`, selain itu wajib **`torch.float16` + `GradScaler`** agar Tensor Core T4 aktif penuh.
  2. **Supervisi Terlalu Jarang (*Sparse 7-Token Supervision*)**: Encoder memproses ~900 karakter tetapi Decoder hanya menerima gradien dari ~7 karakter kata terakhir (< 0.8% token). Tanpa supervisi padat di seluruh kalimat, Transformer dari nol gagal melewati *phase transition* pembentukan *induction heads*.
  3. **Evaluasi Tanpa KV-Cache Lambat**: Beam search 15.600 query tanpa KV-cache memakan ~50 menit.
- **Pelajaran & Arah Perbaikan Segera**:
  - Kunci `amp_dtype = torch.float16` pada T4 (percepatan ~4–5x -> 30–40+ epoch dalam 60–75 menit).
  - Beralih ke **Dense All-Sentence Supervision** (`EXP-04` Causal Meta-Transformer: gradien pada seluruh output kalimat `s2..sK + q`, 60x lebih padat per episode, `dropout=0.0`, `lr=1e-3`, RoPE + SwiGLU + KV-Cache) dan/atau **Paired Character-Level Alignment**!

### EXP-02 & EXP-02v2 vs EXP-04 (Terobosan Arsitektur & Densitas Supervisi)
- **Temuan Kunci**: `EXP-04` (Jalur B: Decoder-Only Causal Meta-Transformer 17.7M param dengan RoPE+SwiGLU + **Dense All-Sentence Loss**) mencapai **Test-Weighted CV Acc@2 = `0.64242`** hanya dalam **6 epoch** — **4.8x lebih tinggi** dari `EXP-02v2` (`0.13451`, 11 epoch, 24.9M param).
- **Akar Penyebab Dominasi Jalur B**:
  1. **Supervisi 6x–12x Lebih Padat per Episode**: Menghitung Cross-Entropy di seluruh output kalimat `s2..sK` + `q` (~400–600 token/episode vs ~35 token di Enc-Dec) mempercepat pembentukan *induction heads* secara eksponensial.
  2. **RoPE (Relative Positional Embedding)**: Secara native memodelkan jarak relatif karakter & alignment substring lintas kalimat support (jauh lebih unggul dibanding Sinusoidal PE absolut pada `EXP-02v2`).
  3. **Error Forensics `EXP-04`**: **47.0%** miss hanya salah **1 karakter** (*1-char off*), `1-word Acc@2 = 75.41%`, `n_words=7 = 59.40%`, `Seen TR = 68.89%`, dan loss masih turun tajam (`0.3725`, `lr=9.68e-4`).
- **Arah Berikutnya (Setelah Kalibrasi Submit #1)**:
  - **Prioritas #1**: Resume / latih penuh Jalur B (`EXP-04v2`: 25–35 epoch penuh + *cosine decay* hingga konvergen, serta varian skala lebih besar `d_model=512, 12L` ~38M param) -> target realistis `80%–92%+ Acc@2`.
  - **Prioritas #2**: **Support-Order Permutation TTA (`M=4–8` permutasi support)** pada inferensi `EXP-04` (gratis tanpa retrain, mengagregasi log-probabilitas kandidat untuk memperbaiki 47% kasus *1-char off*!).
  - **Prioritas #3**: **Test-Time Training (TTT)** berbasis *Leave-One-Out* khusus 150 mesin `TR` (13 kalimat) dan uji pada `T` (6 kalimat).
  - **Prioritas #4**: **Jalur A+B Ortogonal Sejati** — jika membangun model kedua untuk ensemble, wajib sama-sama memakai **Dense All-Sentence Loss** (misal Causal Meta-Transformer beda arsitektur/skala/seed/format *word-interleaved*, atau *Prefix-LM / Hybrid Mamba-GRU* ber-supervisi padat) agar tidak kalah kelas seperti `EXP-02v2`.

### Audit Fresh-Context `submit-gate-critic` (30 Nov 13:34 WIB) — 5 Blind Spot Kritis Terungkap
- **Sanity Check Offline (`exp04_causal_meta.csv` & `exp04_val_oof.csv`)**:
  - `Exact row_id order match sample_submission`: `True` | `T` (`p1_len=6.12`) & `TR` (`p1_len=6.46`) keduanya sehat (tidak ada kolaps RoPE 13-shot).
  - **BUG NYATA TERDETEKSI (`22.53%` test / `20.65%` OOF)**: Fallback `pred_2 = pred_1 + "a"` terpicu pada **41.83% query 7-kata**, `41.56%` 6-kata, `40.06%` 5-kata, `28.34%` 4-kata, `19.88%` 3-kata, karena `beam_size=4` habis dipakai untuk variasi kata prefiks (`w1..w_{K-1}`) sehingga keempat beam menghasilkan kata terakhir `wK` yang sama persis.
- **Perbaikan Wajib untuk `EXP-04-TTA` & `EXP-04v2`**:
  1. Ganti inferensi menjadi **Last-Word-Focused Beam Search (`beam_size=8` + filter eksak `n_words_out == n_words_in` + Support-Order Permutation TTA `M=4..6`)** agar `fallback_rate -> 0%`.
  2. Sort batch inferensi berdasarkan `len(prompt)` (bukan `len(q_in)`) agar `T` (6-shot) dan `TR` (13-shot) tidak tercampur padding 2x.
  3. Tambahkan **13-shot** ke distribusi training `EXP-04v2` + acak urutan support `TR` saat inferensi (konsisten dengan training).

### EXP-04v2 (30 Nov 20:05 WIB) — Peak `0.71645` & Temuan Kritis Overfitting > Epoch 20
- **Hasil**: `Test-Weighted CV Acc@2 = 0.71645` (`Unseen T = 0.71160`, `Seen TR = 0.76222`, `1-word = 0.80203`, `Multi-word = 0.68805`, **`Beam@6 Recall = 0.80550`**, `1-word Beam@6 = 0.8998`).
- **Temuan Kritis**:
  1. Model memuncak di Epoch 14 lanjutan (total 20 epoch, `loss=0.1822`), lalu **overfit pada 28.600 mesin latih** (`loss` turun ke `0.1125` tetapi `FastVal` turun `0.677 -> 0.636`) karena `dropout=0.0` dan `weight_decay=0.01`.
  2. **`Beam@6 Recall = 80.55%`** (+9.39% di atas `Acc@2 = 71.16%`) dan **51.1% miss hanya salah 1 huruf** -> bukti bahwa **Ensemble reranking (`EXP-04v2 + EXP-07`)** + **Test-Time Training (TTT)** pada support mesin uji punya potensi lonjakan sangat besar!

### Aturan Keras FAQ Resmi Task 3 (30 Nov 20:27 WIB) & Revisi Rules Resmi Day 2 (1 Des 20:55 WIB) — BANNED-LIST PERMANEN
- **DILARANG KERAS (Rules Resmi & `aturanbaru.txt`, Deadline Diperpanjang s.d. Kamis 3 Des 2026 23:59 WIB)**:
  - **SELURUH MODEL BER-DECODER** — baik pretrained maupun dilatih dari nol: **Decoder-Only (GPT-style)**, **Encoder-Decoder (ByT5/Transformer)**, **Seq2Seq (GRU/LSTM)**, maupun **Prefix-LM autoregressive**. Seluruh eksperimen lama (`EXP-01` s.d. `EXP-09`, termasuk `EXP-04v2`, `EXP-07`, `EXP-08`, `EXP-09`) **DIBATALKAN / TIDAK BOLEH DIPILIH UNTUK PRIVATE LB**.
  - **Test-Time Training (TTT)** (`EXP-05-TTT` dihapus).
  - **Menggunakan baris `support` di `test.csv` sebagai data training / update bobot** (hanya boleh sebagai konteks/input saat inferensi).
  - **Program pencarian kombinasi operasi simbolik buatan tangan / interpreter / simulator / retrieval kNN**.
  - **Data eksternal & data sintetis** dalam bentuk apa pun (termasuk *alphabet permutation* atau distilasi label aturan tambahan).
- **DIIZINKAN SECARA EKSPLISIT**:
  - **Model Pure Encoder-Only tanpa decoder** (baik from-scratch maupun pretrained pure encoder publik seperti `CANINE` / `DeBERTa` / `ModernBERT`), di mana prediksi akhir keluar langsung dari *forward pass* encoder (mis. probabilitas huruf per posisi jawaban).
  - **Feature Engineering otomatis dari hasil EDA** (FAQ #18: hitungan huruf per kelas mod $p$, posisi karakter/kata, fitur prefiks kumulatif) sebagai input model.
  - Acak urutan kalimat & pilih subset kalimat dalam 1 mesin, *prefix truncation* di batas kata (FAQ #7, #8, #13), pencocokan umum `task_id` untuk 13 baris `TR` (FAQ #3), dan training di Kaggle / Colab (FAQ #6).
  - **Deliverable Wajib**: Notebook final yang menyertakan bobot/checkpoint (`.pt`) dan bisa langsung menjalankan inferensi tanpa retrain; maksimal 3 submit/hari; 1 submission terpilih untuk Private LB (70%).
