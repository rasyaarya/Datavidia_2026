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
