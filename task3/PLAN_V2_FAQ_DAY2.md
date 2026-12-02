# PLAN V2 — Re-Arsitektur Task 3 Pasca-FAQ Day 2 (2 Des 2026)

> **Konteks Kritis**: Deadline akhir **2 Desember 2026, 23:59 WIB** (sisa ~10 jam).
> **Status Aturan (Masih Ada Risiko Miskom Panitia vs Probset)**:
> - Klarifikasi problem setter menyatakan komponen decoder dilarang (kata "decoding" hanya merujuk ke konversi probabilitas huruf ke teks).
> - Namun untuk mengantisipasi dinamika miskom panitia vs problem setter, kita mempertahankan **2 Skenario Paralel**:
>   - **Skenario 2 (Utama / Zero-Risk)**: **100% Pure Encoder-Only** (nol decoder, nol causal mask) — aman di semua interpretasi.
>   - **Skenario 1 (Tambahan / Cadangan)**: **Non-Autoregressive (NAR) Decoder** (CMLM / Mask-Predict paralel, tanpa autoregressive loop) — siap dijalankan cepat jika panitia mengizinkan NAR-Decoder.
> - **Aturan Keras Sebelum Full Run**: Kedua skenario **WAJIB lulus 3 tahap Uji Pilot Cepat ($\le 25$ menit)** sebelum masuk full training 3–4 jam.

---

## 1. Audit Kepatuhan FAQ Day 2 (Matriks Legal vs Terlarang)

| Komponen / Teknik | Status FAQ | Rujukan | Dampak Desain |
| :--- | :---: | :---: | :--- |
| **Decoder-only (GPT), Enc-Dec, Seq2Seq (dari nol / pretrained)** | **DILARANG** | FAQ #5, #11 | Wajib migrasi dari arsitektur kausal/seq2seq ke Encoder-Only (Skenario 2) atau NAR-Decoder jika diklarifikasi boleh (Skenario 1). |
| **Pretrained Encoder-Only (e.g., CANINE, DeBERTa)** | **BOLEH** | FAQ #5 | `google/canine-c` / `canine-s` (character-level encoder murni tanpa decoder) legal sebagai partner ensemble ortogonal! |
| **Support rows sebagai konteks input saat inferensi** | **BOLEH** | FAQ #15 | In-context meta-learning dengan seluruh support `T` (6-shot) dan `TR` (13-shot) tetap sah 100%. |
| **Generic `task_id` matching untuk `TR` (13 baris train)** | **BOLEH** | FAQ #3 | Tetap dipakai secara otomatis untuk seluruh data tanpa hardcoding ID. |
| **Prefix truncation di batas kata (`kata 1..k`) + shuffle support** | **BOLEH** | FAQ #7, #8, #13 | Augmentasi legal paling kuat (~5x sampel query valid dari kalimat train tanpa membuat data sintetis). |
| **Feature Engineering EDA sebagai input model** | **BOLEH (KUNCI!)** | FAQ #18 | **Terobosan terbesar**: injeksi eksplisit `mod p` prefix counters + aligned char-shift `(ord(o)-ord(i))%26` + `len_diff` langsung ke input model. |
| **Permutasi huruf / data sintetis / label aturan (distilasi)** | **DILARANG** | FAQ #9, #12, #16 | Tidak boleh augmentasi substitusi huruf dan tidak boleh multi-task auxiliary target hasil ekstraksi aturan. |
| **TTT / Pencarian kombinasi operasi / Prediksi parameter + fungsi tetap / kNN** | **DILARANG** | FAQ #1, #2, #4, #17, #19 | Seluruh prediksi huruf target wajib keluar langsung dari forward pass model neural. |

---

## 2. Landasan Riset & Bukti Empiris EDA

### 2.1 Temuan Empiris Kunci dari `train.csv` (Untuk Desain Slot & Fitur)
1. **Panjang Kata Output Terbatas Ketat**:
   - `p50=7, p90=10, p95=11, p99=13, p99.9=16, max=20` karakter.
   - **100.00% kata output memiliki panjang $\le 20$ karakter** (`99.95% <= 16`).
   - *Implikasi*: Kita **tidak butuh unbounded generation**. Cukup sediakan **20 slot tetap** (`<MASK_0>..<MASK_19>` dengan token `<PAD>/<EOS>`) untuk setiap kata target — menghilangkan bottleneck prediksi panjang yang biasanya melemahkan model Non-Autoregressive!
2. **Sinyal Fitur FAQ #18 Terbukti Nyata di Data**:
   - **47.0% mesin** (235/500 sampel) memiliki pergeseran karakter dominan `(ord(out_c) - ord(in_c)) % 26` (>35% karakter sejajar pada kata sama panjang).
   - **State tracking berbasis modular counting**: Penelitian *Transformers Learn Shortcuts to Automata* (Liu et al., ICLR 2023) membuktikan Transformer ber-depth tetap sulit mempertahankan akurasi *modular counting / FSM state* yang panjang tanpa *shortcut* eksplisit. Menyuntikkan fitur **`prefix counts mod p` ($p \in \{2,3,4,5,6\}$)** secara otomatis ke embedding input (legal per FAQ #18) secara langsung memecahkan *state-tracking bottleneck* pada arsitektur non-kausal!

### 2.2 Landasan Literatur SOTA
1. **Masked Diffusion Language Models — MDLM (Sahoo et al., NeurIPS 2024) & LLaDA (2025)**:
   - Membuktikan bahwa **Pure Bidirectional Encoder-Only Transformer** dengan objektif *absorbing-state masked diffusion* (weighted MLM cross-entropy pada rasio masking acak $t \sim U(0,1)$) dan *confidence-based iterative unmasking* mampu menyamai akurasi model autoregressive tanpa decoder dan tanpa causal mask.
2. **Mask-Predict / CMLM (Ghazvininejad et al., EMNLP 2019) & Glancing Transformer — GLAT (Qian et al., ACL 2021)**:
   - Kerangka standar untuk **Non-Autoregressive (NAR) Parallel Decoding**: memprediksi seluruh token target secara paralel, mengunci token berkepercayaan tinggi, dan me-remask token berkepercayaan rendah dalam $T=4\text{--}6$ iterasi.
3. **CANINE (Clark et al., TACL 2022)**:
   - Pretrained **character-level pure encoder-only** tanpa subword tokenizer dan tanpa decoder — sangat cocok untuk karakter/morfologi sandi dan 100% legal per FAQ #5.

---

## 3. Dua Skenario Arsitektur Lengkap

---

### SKENARIO 1: Non-Autoregressive Decoder (Decoder Diperbolehkan, Non-Autoregressive)
> *Prasyarat*: Hanya dipilih jika ada klarifikasi panitia bahwa larangan "decoder" merujuk pada *autoregressive decoding*, bukan modul cross-attention decoder paralel.

#### A. Arsitektur: Word-Interleaved Bidirectional Encoder + Parallel NAR Cross-Attention Decoder (CMLM / Mask-Predict)
1. **Encoder (Bidirectional Transformer, 10L, `d_model=512`, `n_heads=8`, RoPE)**:
   - Memproses seluruh pasangan support dalam format **Word-Interleaved** (`w_1 <IO> o_1 <WSEP> ... <SSEP>`) + kalimat query (`qw_1 ... qw_K`) dengan **full bidirectional self-attention**.
   - Dilengkapi **EDA Feature Injection (FAQ #18)** pada setiap token input.
2. **Parallel NAR Decoder (4L–6L, Cross-Attention ke Encoder, TANPA Causal Mask)**:
   - Menerima **20 query slots** (`slot_0 .. slot_19`) yang diinisialisasi dengan `[MASK]` (atau prediksi iterasi sebelumnya) + positional embedding `0..19` + fitur kata terakhir query `qw_K`.
   - Tidak ada autoregressive loop kiri-ke-kanan; ke-20 karakter kata terakhir diprediksi **secara paralel** dalam 1 forward pass.
   - **Auxiliary Word-Level State Alignment**: Dapat juga memprediksi paralel slot untuk seluruh kata query `o_1..o_K` secara bersamaan dalam 1 pass (atau fokus pada `o_K` dengan prefix-truncation training per FAQ #13).
3. **Training Objective (GLAT + CMLM)**:
   - *Conditional Masked Language Modeling*: untuk setiap training step, pilih rasio masking $r \sim U(0.15, 1.0)$ pada 20 slot output (termasuk token `<PAD>` setelah akhir kata), hitung Cross-Entropy loss pada seluruh slot yang di-mask.
   - *Glancing Sampling (GLAT)*: pada epoch awal, perlihatkan sebagian karakter target acak sebagai input NAR decoder agar model belajar ketergantungan antar-karakter (*inter-character dependency*), lalu kurangi rasio glancing menuju 0 saat konvergen.
4. **Inferensi & Ekstraksi Top-2 (`Accuracy@2`)**:
   - **Mask-Predict 4–6 Iterasi**: Mulai dari 20 `[MASK]` -> prediksi paralel -> kunci top-$k$ karakter paling yakin -> ulangi sampai semua slot terisi.
   - **Entropy-Guided Branching + Support-Order TTA ($M=6$)**: Pada iterasi terakhir / posisi berentropi tertinggi, cabang menjadi 2 kandidat berbeda (`pred_1 != pred_2`) dengan skor log-probabilitas gabungan terbaik (menjawab temuan forensics bahwa **49.8% miss hanya beda 1 karakter**!).

---

### SKENARIO 2: Pure Encoder-Only (100% Patuh FAQ #5 & #11 — NOL Decoder, NOL Causal Mask)
> **REKOMENDASI UTAMA (ZERO RISK)**: 100% mematuhi teks harfiah FAQ #11 (*"Model dengan decoder tidak boleh dipakai sama sekali"*). Tidak ada blok decoder, tidak ada cross-attention decoder, tidak ada causal attention mask.

#### A. Model 2A (Utama — From Scratch): RoPE Bidirectional Masked-Diffusion Encoder (`MDLM-BiEncoder`, 12L, `d_model=512`, `n_heads=8`, ~38M params)
1. **Representasi Input Tunggal (Pure Encoder Sequence)**:
   - Seluruh episode (support + query) masuk sebagai **satu sekuens encoder bidireksional**:
     ```text
     [Support 1..S (Word-Interleaved)]:
       w_1 <IO> o_1 <WSEP> w_2 <IO> o_2 <WSEP> ... <SSEP>
     [Query Sentence]:
       qw_1 <WSEP> qw_2 <WSEP> ... qw_K <IO> <MASK> <MASK> ... <MASK> (20 slot)
     ```
   - **Opsi Dense Supervision (Sangat Kritis agar Konvergen Cepat seperti EXP-07/08!)**:
     - Sesuai **FAQ #13** (*memotong kalimat di batas kata menjadi awalan + mengacak pilihan kalimat contoh*), dalam 1 episode training yang berisi 13 kalimat dari 1 mesin:
       - Kita memilih **1..3 kalimat acak sebagai target** (masing-masing bisa dipotong pada prefiks kata acak $1..K$), dan mengganti output kata terakhirnya dengan 20 slot (`[MASK]` / partially unmasked sesuai jadwal MDLM $t \sim U(0,1)$).
       - Sisa kalimat lainnya menjadi konteks support utuh.
       - **Keuntungan**: 100% bidirectional encoder, supervisi padat pada seluruh 20 slot (karakter `a-z` + `<EOS/PAD>`), dan tidak ada kebocoran antar-target.
2. **Injeksi Fitur EDA Legal (FAQ #18 — Pembeda Utama Menuju 0.85–0.90+)**:
   Pada setiap posisi karakter $i$ dalam sekuens, selain `token_emb(c_i)`, kita menjumlahkan proyeksi linear dari vektor fitur otomatis (dihitung deterministik dari raw string untuk seluruh train & test):
   - **Fitur Posisi & Struktur Kata**:
     - `char_pos_in_word` ($0..19$), `char_pos_from_end` ($0..19$), `word_len` ($1..20$).
     - `is_vowel`, `is_consonant`, `is_support_input`, `is_support_output`, `is_query_input`, `is_target_slot`.
   - **Fitur Modular State Counters (Prefix dari Awal Kalimat hingga Kata Ini)**:
     - `word_idx % p` untuk $p \in \{2, 3, 4, 5, 6\}$.
     - `prefix_char_len % p` untuk $p \in \{2, 3, 4, 5, 6\}$.
     - `prefix_vowel_count % p` untuk $p \in \{2, 3, 4, 5, 6\}$.
     - `prefix_cons_count % p` untuk $p \in \{2, 3, 4, 5, 6\}$.
     - `prefix_word_ending_vowel_count % p` untuk $p \in \{2, 3, 4\}$.
   - **Fitur Relasi Pasangan Support (Hanya pada Token Support Output)**:
     - `len_diff = clamp(len(o_w) - len(i_w), -5, +10)` (embedded).
     - `aligned_shift_fwd = (ord(o[j]) - ord(i[j])) % 26` (jika $j < \text{len}(i\_w)$).
     - `aligned_shift_rev = (ord(o[j]) - ord(i[-1-j])) % 26` (mendeteksi sandi pembalikan kata + shift secara langsung!).
     - `is_exact_copy = (o[j] == i[j])`, `is_rev_copy = (o[j] == i[-1-j])`.
3. **Training & Inferensi (MDLM Iterative Unmasking + Top-2 Branching)**:
   - **Training**: Absorbing-state masking pada 20 slot target dengan probabilitas mask $p_{mask} \sim \text{Uniform}(0.15, 1.0)$ + probabilitas 25% *full-mask* ($p_{mask} = 1.0$) agar model selalu tajam di langkah pertama inferensi.
   - **Inferensi (4–6 Langkah Paralel — Sangat Cepat!)**:
     - Langkah 1: Semua 20 slot berisi `<MASK>`. Forward pass 1x -> dapatkan distribusi probabilitas $P(c_j \mid \text{context})$ untuk $j=0..19$.
     - Langkah 2..5: Kunci 4 karakter dengan *confidence* (margin atau max-prob) tertinggi di setiap langkah, pertahankan `<MASK>` pada sisa slot, lalu forward pass ulang.
     - **Ekstraksi `pred_1` dan `pred_2` (Khusus `Accuracy@2`)**:
       1. Lakukan **Support-Order Permutation TTA ($M=6$)** — setiap permutasi menghasilkan kandidat & skor log-prob.
       2. Pada posisi karakter dengan *confidence* terendah (entropi tertinggi) di kandidat utama, lakukan **1-step counterfactual unmasking** dengan memilih karakter runner-up top-2, lalu refine 1 pass lagi untuk memastikan konsistensi seluruh kata! Ini secara eksplisit menargetkan **49.8% kasus near-miss 1 karakter**.

#### B. Model 2B (Partner Ensemble Ortogonal — 100% Encoder-Only):
Ada 2 pilihan kuat untuk model kedua yang benar-benar ortogonal secara arsitektur (keduanya 100% Encoder-Only):
1. **Opsi 2B-1 (Inductive Bias Rekuren untuk State Tracking): Hybrid BiGRU + Transformer Encoder (`BiGRU-BiEncoder`)**
   - 2 layer **Bidirectional GRU** di bagian bawah (atau per-kalimat *Forward GRU* untuk exact FSM state tracking $h_t = f(h_{t-1}, x_t)$) diikuti 8 layer **Bidirectional Transformer Encoder** -> Linear Classification Head di atas 20 slot `[MASK]`.
   - *Kenapa sangat kuat?*: GRU memodelkan transisi state FSM secara eksak tanpa kelemahan attention pada rantai state panjang, sementara Transformer Encoder melakukan in-context matching lintas kalimat support! Nol decoder!
2. **Opsi 2B-2 (Pretrained Encoder-Only Legal per FAQ #5): `google/canine-s` / `canine-c`**
   - Pretrained character-level pure encoder. Fine-tune langsung dengan 20 slot `[MASK]` + fitur EDA.

---

## 4. Perbandingan Skenario 1 vs Skenario 2

| Aspek | Skenario 1 (NAR Decoder) | Skenario 2 (Pure Encoder-Only) |
| :--- | :--- | :--- |
| **Kepatuhan FAQ #11** | **Abu-abu / Berisiko** (masih ada blok decoder meski non-AR) | **100% AMAN & PATUH** (nol decoder, nol causal mask) |
| **Kualitas In-Context Matching** | Cross-attention decoder ke encoder support | Full self-attention langsung antara 20 slot target & seluruh token support |
| **Kecepatan Training & Inferensi** | Cepat (parallel 20 slot) | Sangat cepat (1 stack encoder, parallel 20 slot, ~5x lebih cepat dari AR beam search!) |
| **Kompatibilitas Fitur FAQ #18** | Penuh | Penuh |
| **Potensi Skor (dengan Fitur #18 + TTA + Ensemble)** | `0.78 - 0.86+` | `0.80 - 0.88+` (dengan BiGRU-Encoder + MDLM-BiEncoder) |

---

## 5. Rencana Uji Pilot & Gate Verifikasi (WAJIB Lulus Sebelum Full Training!)

Karena sisa waktu menuju deadline hanya ~10 jam, kita **dilarang langsung menjalankan training 4 jam tanpa uji pilot**. Setiap skenario wajib melewati 3 Gate berikut:

### Gate 1: Audit Unit, Kepatuhan, & Zero-Leakage (CPU Lokal, ~5 Menit)
1. **Audit Kepatuhan Arsitektur**:
   - **Skenario 2 (Encoder-Only)**: Verifikasi kode 0 pemanggilan `TransformerDecoder`, 0 `is_causal=True`, 0 causal triangular mask.
   - **Skenario 1 (NAR-Decoder)**: Verifikasi 0 autoregressive loop (`for t in range(L): feed prev token`), seluruh 20 slot diprediksi paralel.
2. **Audit Zero-Leakage Fitur EDA (FAQ #18)**:
   - Verifikasi otomatis bahwa fitur `aligned_shift_fwd`, `aligned_shift_rev`, `len_diff`, `is_exact_copy` **hanya bernilai non-nol pada token support output**, dan **100% bernilai nol/netral** pada seluruh token query dan 20 slot `[MASK]` target.
   - Verifikasi seluruh fitur `prefix mod p` hanya membaca teks *input* (tidak pernah menyentuh target output).
3. **1-Batch Overfit Sanity Check (32 Episode, 150 Steps)**:
   - Kriteria Lulus: Cross-Entropy Loss pada 20 slot `[MASK]` harus turun mulus dari `~3.4` ke **`< 0.15`**, membuktikan aliran gradien, RoPE, feature projection, dan masking 100% benar.

### Gate 2: Fast Pilot Training — 3 Epoch + Benchmark Unmasking (GPU, ~15–20 Menit)
Jalankan tepat **3 Epoch** pada split resmi `folds_seed42.parquet`, lalu evaluasi pada **FastVal Subset** (`300 Unseen T` + `150 Seen TR` — identik dengan FastVal `EXP-07`/`EXP-08` agar dapat dibandingkan langsung):

| Metrik Uji Pilot (Epoch 3) | Target Lulus (GO FULL) | Acuan Historis (`EXP-08` Causal Ep 3) | Tindakan Jika Gagal (NO-GO / FIX) |
| :--- | :---: | :---: | :--- |
| **FastVal TW-Acc@2 (Ep 3)** | **`>= 0.150`** (target ideal `0.20+`) | `0.1506` | Naikkan dense supervision (4–6 target/episode) atau tambahkan LayerNorm pada feature injection |
| **1-Pass vs 4-Step Iterative Unmasking** | 4-Step **`> 1-Pass`** | N/A | Sesuaikan jadwal masking MDLM (tambah porsi `p_mask=1.0` jadi 30% & kurangi step jadi 3–4) |
| **1-Char Counterfactual Top-2 Gain** | `Acc@2 - Acc@1 >= +0.08` | `+0.08..+0.13` | Perbaiki kalibrasi skor margin entropi / branching Top-2 |
| **Fallback / Distinct Rate** | `distinct = 100.0%`, `fb = 0.0%` | `fb = 0.0%` | Wajib perbaiki logika pemilihan `pred_2` sebelum full run |
| **Kecepatan & VRAM** | `<= 10 m/ep` (L4), VRAM `< 18 GB` | `10 m/ep` (L4) | Turunkan `micro_bs` + naikkan `grad_accum` (efektif batch tetap 64) |

### Gate 3: A/B Cepat Skenario 2 vs Skenario 1 (Opsional Paralel 20 Menit)
- **Colab L4**: Jalankan Pilot 3 Epoch **Skenario 2A (`MDLM-BiEncoder` + Fitur FAQ #18)**.
- **Kaggle T4x2**: Jalankan Pilot 3 Epoch **Skenario 2B (`BiGRU-BiEncoder`)** *atau* **Skenario 1 (`NAR-CMLM`)** jika ingin melihat perbandingan angka `FastVal` keduanya secara objektif sebelum memutuskan full run!
- Karena script memiliki fitur **auto-resume**, checkpoint Epoch 3 dari pilot yang lulus **langsung dilanjutkan ke Epoch 4..40** tanpa membuang waktu 1 menit pun!

---

## 6. Timeline Eksekusi Menuju Deadline (13:50 – 23:59 WIB)

1. **13:50 – 14:25 WIB (35 menit)**: Bangun modul shared `eda_features_faq18.py` + script Pilot **Skenario 2A (`MDLM-BiEncoder`)** & **Skenario 1 (`NAR-CMLM`)** + loloskan **Gate 1** di CPU lokal.
2. **14:25 – 14:55 WIB (30 menit)**: Jalankan **Gate 2 (Pilot 3 Epoch)** di Colab L4 & Kaggle T4x2 -> evaluasi angka `FastVal` & konfirmasi GO/NO-GO.
3. **14:55 – 19:00 WIB (4 jam)**: **Full Training** (auto-resume dari Epoch 3 -> Epoch 35–40) untuk model yang lulus Gate 2 (+ model ortogonal `BiGRU-BiEncoder` di GPU satunya).
4. **19:00 – 21:30 WIB (2.5 jam)**: Full OOF evaluation (`folds_seed42.parquet`), Error Forensics, Support-Order TTA ($M=6$), Ensemble Reranking, & kalibrasi Public LB.
5. **21:30 – 23:59 WIB (Buffer 2.5 jam)**: Final submission, verifikasi MD5, select submission legal untuk Private LB, dan finalisasi notebook reproduksibel (`SEED=42`).
