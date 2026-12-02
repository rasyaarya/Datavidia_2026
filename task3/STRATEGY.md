# STRATEGY — Datavidia 11.0 Task 3 (`task-3-datavidia-11-0`)

> **Tujuan Dokumen Ini**: Merancang strategi **khusus untuk Task 3** dari bukti data mentah (*first principles*).
> **Status**: `[APPROVED]` — Disetujui user pada `[HUMAN CHECKPOINT #1]` (30 Nov 2026). Strategi dapat direvisi berbasis bukti eksperimen.

---

## 1. Bedah Aturan, Metrik, & Batas Operasional
- **Modalitas & Jenis Supervisi**: `Sequence-to-Sequence / Few-Shot Meta-Learning Character-Level String Transduction` | `Supervised Meta-Learning` (30.600 mesin latih berlabel)
- **Metrik Evaluasi Resmi**: **`Accuracy@2`**
  $$\text{Accuracy@2} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\!\left(y_i = \text{strip}(a_i) \;\lor\; y_i = \text{strip}(b_i)\right)$$
  - Exact match pada **kata terakhir** kalimat query; *case-sensitive* (seluruh output data mentah adalah huruf kecil `a-z`); spasi awal/akhir diabaikan; prediksi kosong dihitung salah.
  - **Implikasi Strategis**: Wajib selalu menghasilkan 2 kandidat **berbeda** (`pred_1 != pred_2`) dari probabilitas posterior / *beam search* / ensemble reranking.
- **Aturan Keras Lomba (Guidebook Datavidia 11.0)**:
  - **AutoML / LLM**: **DILARANG KERAS** dalam bentuk apa pun untuk melakukan prediksi (Poin 4). Seluruh model harus dilatih sendiri dari nol (*from scratch*) pada `train.csv`.
  - **Deliverables Wajib**: Submission Kaggle + Notebook `NamaTim_Task3_Notebook.ipynb` (maksimal 1 jam setelah task tutup, wajib fixed `SEED = 42`, skor wajib reproduksibel terhadap Kaggle) + Technical Write-Up 2 (setelah Task 4).
  - **Bobot Penilaian**: Task 3 = 17.5% dari Babak Penyisihan; skor Kaggle = 70% Private + 30% Public.
- **Batas Sumber Daya & Kuota**:
  - **Komputasi**: Lokal CPU `AMD Ryzen 7 8845HS` (16 thread, 19 GB RAM, tanpa GPU CUDA) untuk EDA, validasi, & analisis; **Kaggle Kernels GPU (`syaaaja`, T4x2 / P100)** terverifikasi aktif via CLI untuk seluruh training & inferensi neural.
  - **Storage**: Seluruh data/model/submission disimpan di `/mnt/windows/datavidia_task3_data/` (sisa 73 GB) dan di-symlink ke `task3/{data,models,submissions}`.
  - **Deadline Akhir**: **2 Desember 2026, 23:59 WIB** (~63.5 jam sejak Fase 0 selesai).

---

## 2. Temuan Inspeksi 30–50 Sampel Mentah Asli (Bukti Data)
*(Hasil eksekusi langsung [eda_phase0.py](file:///home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/eda_phase0.py) & [eda_dgp_deep.py](file:///home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/eda_dgp_deep.py) & [eda_dgp_mechanics.py](file:///home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/eda_dgp_mechanics.py) pada data asli)*

- **Struktur Data & Ukuran**:
  - `train.csv`: **397.800 baris** = **30.600 mesin (`task_id`) × 13 kalimat** (`_00`..`_12`). Tidak ada nilai kosong (`0`), tidak ada duplikat `(task_id, input)` (`0`).
  - `test.csv`: **9.800 baris** (1.000 mesin, **4.700 query** tepat cocok dengan `sample_submission.csv`):
    - **850 mesin baru (`T.....`)**: 6 support (`_s0.._s5`) + 5 query (`_q0.._q4`) = **4.250 query (90.43%)**.
    - **150 mesin lama (`TR.....`)**: 0 support di `test.csv` (seluruh 150/150 ada di `train.csv` dengan 13 kalimat) + 3 query (`_x0.._x2`) = **450 query (9.57%)**. Tidak ada kalimat query `TR` yang identik dengan `train.csv` (`0`).
  - **Alfabet & Panjang**:
    - Input: 19 huruf (`a b d e g h i k l m n o p r s t u w y`) + spasi = 20 karakter.
    - Output: 26 huruf kecil (`a..z`) + spasi = 27 karakter (0 huruf besar).
    - **Jumlah kata selalu 100.00% sama** antara input dan output (spasi tidak pernah berubah).
    - **Panjang karakter per kata TIDAK selalu sama**: `diff = len(out) - len(in)` berkisar dari `-4` sampai `+11` (52.17% sama panjang, 27.21% bertambah `+2`, 9.26% `+1`, 6.30% `+3`). Panjang kata output: `min=1, p99.9=16, max=20`.
    - **Total panjang konteks karakter** (semua support `in+out+sep` + query):
      - `T` (6-shot): support `p50=680, p95=797, max=924` karakter + query `p50=21, max=62` karakter -> **total $\le 1.050$ karakter**!
      - `TR` (13-shot): support `p50=1.168, p95=1.382, max=1.535` karakter -> **total $\le 1.650$ karakter**!

- **Temuan Kritis Kosakata & Holdout Struktural (Anti-Memorisasi)**:
  - Seluruh dataset (`train` & `test`) memakai **tepat 300 kata masukan buatan yang sama** (100.00% overlap kosakata global).
  - **NAMUN**: **0.00% (0/4.700)** kata terakhir query di `test.csv` (baik `T` maupun `TR`) pernah muncul di kalimat support mesin tersebut!
  - **Cerminan Sempurna di `train.csv`**:
    - Baris `_00.._07` (8 baris/mesin) memiliki distribusi panjang `5..8` kata (`mean=7.45`), identik dengan `test support` (`5..8` kata, `mean=7.51`).
    - Baris `_08.._12` (5 baris/mesin) memiliki distribusi panjang `1..7` kata (`mean=3.71`), identik dengan `test query` (`1..7` kata, `mean=3.59–3.63`), dengan **0.00% (0/10.000)** kata terakhir `_08.._12` muncul di `_00.._07`!
    - Kata-kata prefiks (sebelum kata terakhir) muncul ~46.8% di support test dan ~49.6% di `_00.._07` train.
    - ~22.2% query test (1.045/4.700) adalah kalimat **1 kata (posisi-0)**.

- **Inspeksi 40+ Sampel Mentah & Mekanisme State Mesin**:
  - **100.00% Deterministik**: Kata pada posisi-0 selalu menghasilkan output identik (`2.443/2.443 = 100.00%`), demikian pula kata dengan prefiks kalimat identik (`2.507/2.507 = 100.00%`; excluding pos0: `64/64 = 100.00%`).
  - **Ketergantungan State (bukan sekadar posisi/offset)**: Di luar posisi-0 (`idx >= 1`), determinisme hanya berdasarkan kata = `36.87%`, `word_idx` = `51.19%`, `char_offset` = `50.09%`, `prev_word` = `41.22%`. Hanya `5/2.000` mesin yang stateless. Jumlah variasi output berbeda untuk kata yang sama dalam 1 mesin memuncak pada **2–5 bentuk** (indikasi kuat mesin memiliki ~2–6 state diskrit).
  - **Ragam Operasi Komposisional Nyata (dari inspeksi `TR00000`..`TR00007`, `TR15000`)**:
    - `TR00000`: Substitusi vokal (konsonan tetap) + insersi karakter `o` secara kontekstual (`hotkes -> hoxtokonso`).
    - `TR00002`: **Reduplikasi silabel pertama di akhir kata** (`nowegami -> uowegaiino`, `teklore -> deglaoretek`, `ora -> orao`) + mutasi konsonan/vokal.
    - `TR00004`: **Multi-mode ber-state** — pada satu state melakukan rotasi vokal (`nowegami -> newagumo`, `dogeyu -> deguyo`), pada state lain melakukan masking karakter (`mobagi -> mxexex`, `dogeyu -> dxgxyx`).
    - `TR00005`: **Rotasi silabel pertama ke belakang** (`nobelatde -> belatdeno`, `nokumtu -> kumtuno`) + **pembalikan kata (*word reversal*)** (`towodusyu -> uymudowot`, `ora -> aro`).
    - `TR00006`: **Reduplikasi silabel pertama di awal** (`kisponrin -> qiyqiybozdizin`) + **sufiks `<vokal_akhir> + n`** pada setiap kata (`ora -> zaxoan`, `goso -> eeoqoon`).

- **Hipotesis *Data Generating Process* (DGP) Lomba Ini**:
  1. Setiap `task_id` adalah **mesin transduksi komposisional ber-state deterministik** (mirip *Finite-State Machine* dengan 2–6 state, selalu mulai dari state awal tetap $s_0$ di awal kalimat, membaca kiri-ke-kanan termasuk spasi) di mana setiap state menerapkan komposisi operasi karakter & morfologis/silabel (substitusi, insersi/delesi, afiksasi, reduplikasi/rotasi silabel, pembalikan kata).
  2. Karena kata target query **0.00%** pernah muncul di support mesin tersebut dan banyak operasi bersifat non-lokal (rotasi silabel, pembalikan kata), pendekatan *lookup* atau induksi FST klasik murni (OSTIA) tidak memadai; sebaliknya, **Meta-Learning Neural Character-Level Transducer** yang dilatih pada 30.600 mesin dapat mempelajari *prior* ruang operasi + mekanisme transisi state, lalu menginferensi aturan & state mesin uji secara *in-context* (dan/atau *Test-Time Training*) dalam konteks kompak $\le 1.050$ karakter.

---

## 3. Desain Validasi Lokal & Rencana Kalibrasi ke Public LB
- **Skema Validasi Dipilih (`folds_seed42.parquet`, `SEED = 42`)**:
  - **Zero-Leakage Task-Level Split**:
    - **150 mesin `TR`** yang ada di `test.csv`: masuk training set (karena 13 kalimatnya adalah support legal test), **DILARANG** masuk slice validasi `Unseen T`.
    - **Slice Validasi Utama — `Unseen T (6-shot)`**: **2.000 mesin acak** (100% disjoint `task_id` dari training). Untuk setiap mesin, ambil tepat **6 baris support** (acak deterministik dari `_00.._07`) dan evaluasi **`Accuracy@2`** pada **5 baris query** (`_08.._12`) -> total **10.000 query validasi** dengan 0.00% overlap kata terakhir, mencerminkan `T.....` (90.43% test) secara eksak.
    - **Slice Validasi Sekunder — `Seen TR (10/13-shot)`**: **300 mesin acak** dari pool training (bukan 150 `TR` test) di mana 10 baris (`_00.._09`) masuk training + konteks support, dan 3 baris (`_10.._12`) ditahan untuk evaluasi **`Accuracy@2`** (900 query), mencerminkan `TR.....` (9.57% test).
    - **Metrik Keputusan Utama (`Test-Weighted CV`)**:
      $$\text{Test-Weighted CV} = 0.9043 \times \text{Unseen\_T\_6shot\_Acc@2} + 0.0957 \times \text{Seen\_TR\_Acc@2}$$
    - Kita juga wajib mencatat **`Acc@1`**, **`1-word Query Acc@2`** (posisi-0, 22% test), **`Multi-word Query Acc@2`** (state-tracking, 78% test), serta **Char Cross-Entropy Loss** di `EXPERIMENTS.md`.
- **Alasan Pemilihan ("Kenapa")**:
  - Data `train.csv` (`_00.._07` vs `_08.._12`) terbukti memiliki distribusi panjang kalimat dan aturan 0% overlap kata terakhir yang **identik** dengan `test.csv`. Split tingkat `task_id` menjamin nol kebocoran antar-mesin pada 90.43% test set.
- **Rencana Kalibrasi LB ($\le 24$–$48$ jam)**:
  - **Submit #1 (Hari 1, $\le 12$ jam)**: Baseline bersih Jalur A (Encoder-Decoder Character Transformer ukuran sedang, ~10–15 epoch di Kaggle GPU) dengan Beam Search Top-2 -> kalibrasi format submission, verifikasi MD5, dan titik jangkar Public LB pertama.
  - **Submit #2 (Hari 1–2, $\le 30$ jam)**: Varian ortogonal (Jalur B Decoder-Only Causal Meta-Transformer atau peningkatan Full-Sentence CoT Transduction) -> memverifikasi bahwa kenaikan `Test-Weighted CV` berkorelasi searah dengan Public LB.
- **Aturan Penghentian Proxy (*Goodhart Guard*)**: Karena CV kita adalah *supervised exact metric* (`Accuracy@2`), risiko bias rendah; namun jika `Test-Weighted CV` naik sementara Public LB turun pada 1–2 submit berturut-turut, **HENTIKAN** iterasi model dan audit distribusi prediksi `T` vs `TR` serta format string segera.

---

## 4. Opsi Strategi Kandidat (3 Jalur Ortogonal)

### Jalur A (Utama / Tercepat Terverifikasi): Meta-Learning Character-Level Encoder-Decoder Transformer (MLC) + Beam Search Top-2 & Support-Order TTA
- **Ide Inti & Alasan ("Kenapa")**:
  - Konteks 6-shot `T` hanya $\le 1.050$ karakter (vocab 32 token). Encoder-Decoder Transformer *character-level* dari nol (6–8 layer, `d_model=384–512`, RoPE, ~20–35M parameter, 100% non-LLM) memberi **bidirectional self-attention penuh** atas seluruh pasangan support + query input, sehingga dapat membandingkan seluruh contoh mesin secara paralel (ideal untuk mendeteksi operasi non-lokal seperti reduplikasi silabel, sufiks, dan pembalikan kata).
  - **Augmentasi DGP Spesifik**:
    1. *Mixed-shot & shuffled support* (acak 6–12 kalimat support per episode + acak urutannya) agar satu model menguasai `T` (6-shot) dan `TR` (13-shot).
    2. *Prefix-truncation augmentation* (setiap prefiks panjang $1..L$ dari 13 kalimat train adalah query valid yang sah, memperbesar data latih ~5x!).
    3. **Eksperimen A/B Supervisi**: membandingkan *Direct Last-Word Decoding* vs *Full-Sentence Left-to-Right Transduction* (men-transduce `w1..wK -> o1..oK` sebagai *state-tracking scratchpad* lalu mengambil `oK`).
  - **Inferensi Optimal untuk `Accuracy@2`**: Beam Search (`beam_size=8`) + **Support-Order Permutation TTA** ($M=4\text{–}8$ permutasi acak kalimat support, agregasi log-probabilitas kandidat untuk memilih 2 kandidat terbaik yang pasti berbeda).
- **Estimasi Waktu & Komputasi**: ~1–3 jam per run di Kaggle GPU (T4x2 / P100, `fp16`/`bf16` + SDPA).
- **Kriteria Falsifikasi**: Jika baseline 10–15 epoch menghasilkan `Unseen T (6-shot) Acc@2 < 20%` atau gagal mengalahkan baseline karakter lokal pada query 1-kata, hentikan scaling dan lakukan *Error Forensics* pada representasi pasangan `input|output` dan positional encoding.

### Jalur B (Ortogonal — Formulasi & Adaptasi Berbeda): Decoder-Only Causal Meta-Transformer + Test-Time Training (TTT)
- **Ide Inti & Alasan ("Kenapa")**:
  - Seluruh episode diformat sebagai **1 sekuens kausal penuh** (`in_1>out_1\nin_2>out_2\n...\nin_K>out_K\nquery_in>query_out`) dengan loss dihitung pada **seluruh token `out` dari semua kalimat dalam episode** (supervisi gradien 6x–12x lebih padat per langkah dibanding Encoder-Decoder yang hanya menghitung loss pada 1 query). Ini melatih *induction heads* kausal belajar membaca transisi aturan mesin secara bertahap.
  - **Test-Time Training (TTT)**: Pada waktu inferensi, untuk setiap mesin uji (`T` 6-shot & terutama `TR` 13-shot), lakukan adaptasi gradien singkat (*LoRA* atau fast-weights) berbasis *Leave-One-Out* pada kalimat support mesin tersebut sebelum memprediksi query.
- **Estimasi Waktu & Komputasi**: ~2–4 jam training di Kaggle GPU T4x2/P100; TTT inferensi ~15–25 menit untuk 1.000 mesin.
- **Kriteria Falsifikasi**: Batalkan TTT jika adaptasi gradien 6-shot menurunkan `Unseen T CV` karena overfitting; batalkan cabang Decoder-Only jika gagal melampaui Jalur A DAN gagal menambah `Test-Weighted CV >= +0.3%` saat di-ensemble dengan Jalur A.

### Jalur C (Ortogonal — Inductive Bias State-Tracking Eksplisit): Hybrid Support-Encoder + Recurrent State-Tracking Transducer (Cross-Attention BiGRU/LSTM) + Ensemble Reranking
- **Ide Inti & Alasan ("Kenapa")**:
  - Mesin sandi bekerja secara rekuren kiri-ke-kanan per karakter. Arsitektur Attention murni diketahui dapat lemah pada *exact state-tracking* panjang (rantai transisi state pada kalimat 5–7 kata), sementara **Recurrent State Tracker (GRU/LSTM)** memodelkan $h_t = f(h_{t-1}, x_t)$ secara native.
  - Jalur C mengkodekan support pairs dengan Transformer/BiGRU Encoder, lalu menjalankan **Recurrent Character-Level Transducer** kiri-ke-kanan di atas query dengan *cross-attention* ke memori support.
  - Digabungkan dengan Jalur A & B melalui **Weighted Log-Prob / MBR Candidate Reranking** untuk memaksimalkan `Accuracy@2` (memilih 2 kandidat paling beragam & berprobabilitas gabungan tertinggi).
- **Estimasi Waktu & Komputasi**: ~1.5–2.5 jam training di Kaggle GPU T4x2/P100.
- **Kriteria Falsifikasi**: Batalkan jika CV tunggal tertinggal $> 5\%$ dari Jalur A DAN tidak memberikan kenaikan ensemble $\ge +0.2\%$ pada `Test-Weighted CV`.

---

## 5. Rencana Pacing Kuota Submit & Persetujuan User
*(Deadline: **2 Desember 2026, 23:59 WIB**; Zero Auto-Submit selalu berlaku)*

- **Hari 1 (30 Nov 2026)**:
  - Kunci split deterministik `folds_seed42.parquet`.
  - Latih & evaluasi **EXP-01 (Baseline Jalur A — Enc-Dec Char Transformer)** di Kaggle GPU.
  - Usulkan **Submit #1** untuk kalibrasi pipeline, format, dan jangkar Public LB pertama.
  - Mulai **EXP-02** (uji *Full-Sentence CoT Transduction* + *Prefix-Truncation Augmentation*).
- **Hari 2 (1 Des 2026)**:
  - Scaling Jalur A (model lebih besar + *Mixed-shot 6..13* + Support-Order TTA).
  - Latih **Jalur B (Decoder-Only Causal Meta-Transformer + uji TTT untuk `TR`/`T`)**.
  - Usulkan **Submit #2 & #3** hanya untuk lompatan terverifikasi pada `Test-Weighted CV` (kalibrasi arah CV vs LB).
- **Hari 3 (2 Des 2026, deadline 23:59 WIB)**:
  - Latih **Jalur C (Recurrent State-Tracker)** + **Ensemble Candidate Reranking** (`pred_1 != pred_2`) lintas Jalur A + B + C.
  - **$\ge 2$ jam sebelum deadline (maks 21:30 WIB)**: Kunci 2 kandidat final (**Champion High-CV/LB** + **Stability Shield**), bangun notebook reproduksibel `NamaTim_Task3_Notebook.ipynb` dengan `SEED = 42` dan verifikasi **100% Byte-Exact MD5 Match**.

- **Pre-Flight Checklist**:
  1. Sudah menginspeksi 30–50 sampel mentah pada bentuk/resolusi asli? **[Y]**
  2. `STRATEGY.md` khusus lomba ini sudah ditulis & disetujui user? **[Y]**
  3. Metrik validasi sudah direncanakan & siap dikalibrasi terhadap submit LB nyata? **[Y]**
  4. Setiap cabang strategi punya kriteria falsifikasi yang jelas? **[Y]**
  5. Kuota submit harian sudah dijadwalkan agar model terbaik tidak mangkrak di disk? **[Y]**

- **Status Persetujuan User (`[HUMAN CHECKPOINT #1]`)**: `[APPROVED]`

---

## 6. Revisi Strategi v2 (1 Des 2026 — Pivot Wajib ke 100% Pure Encoder-Only Pasca Rules Day 2 #11)
> **Pemicu Revisi**: Pengumuman resmi panitia ([aturanbaru.txt](file:///home/hilal/kuliah/datavidia/task3/aturanbaru.txt) & halaman Rules Kaggle): **larangan total seluruh model ber-decoder** (Decoder-Only, Encoder-Decoder, Seq2Seq, Prefix-LM autoregressive), baik pretrained maupun from-scratch; deadline diperpanjang s.d. **Kamis, 3 Desember 2026, 23:59 WIB** (~51 jam tersisa).

### Arsitektur Legal 100% Pure Encoder-Only (3 Jalur Ortogonal Baru)
1. **Jalur E1 (`ENC-01`) — Pure Bidirectional Character Encoder (`12L d=512`, RoPE+SwiGLU) + Parallel Position-Wise `[MASK]`-Slot Head (20 Slots) + EDA Feature Embeddings (FAQ #18)**:
   - **Zero Decoder, Zero Causal Mask, Single Forward Pass**: Support sentences (`w_i <IO> o_i`) + Query sentences (`q_m <IO> [MASK]×20`) diproses penuh secara **bidirectional** oleh 12-layer Transformer Encoder; linear head `nn.Linear(d_model, 27)` langsung mengeluarkan probabilitas karakter (`a..z` + `<EMPTY>`) di setiap posisi `0..19`.
   - **EDA Features (FAQ #18)**: within-word forward & reverse char position (memudahkan reversal & sufiks), word index, vowel/consonant class, input word length, serta running cumulative char/vowel count mod `2,3,4,5,6` sebelum tiap kata (memudahkan tracking FSM state).
   - **Multi-Query Packed Bidirectional Training**: mengepak hingga 3–5 query independen per episode berbagi prefix support bidirectional yang sama (~250–400 slot tersupervisi per episode, nol cross-query leakage, 100% cocok dengan distribusi inferensi).
   - **Exact Top-2 Extraction + `M=8` Support-Order TTA**: mengekstrak Top-16 sequence joint probability dari matriks `(20, 27)` hasil 1 forward pass encoder, lalu agregasi probabilitas lintas 8 permutasi support untuk `pred_1 != pred_2`.
2. **Jalur E2 (`ENC-02`) — Pure Bidirectional Character Encoder (`12L d=512`) + Alignment-Free CTC Head (`28` Slots, `CTCLoss` + CTC Prefix Beam Search)**:
   - **Ortogonal secara fundamental vs `ENC-01`**: `CTCLoss` invarian terhadap pergeseran panjang insersi/delesi (`-4..+11` karakter), sangat kuat pada mesin dengan reduplikasi silabel / insersi di tengah kata.
   - 100% Pure Encoder (1 forward pass menghasilkan `(28, 27)` log-probabilitas -> CTC Prefix Beam Search mengekstrak Top-8 kandidat kata berbeda).
3. **Jalur E3 (`ENC-03`) — Pretrained Pure Encoder (`google/canine-c` / `DeBERTa-v3`, diizinkan FAQ #5) atau Scaled Deeper `16L` Pure Encoder**:
   - Diversitas representasi & arsitektur untuk **Pure Encoder Grand Ensemble (`ENC-ENS`)** pada submission final Private LB.
4. **Deliverable Wajib**: Notebook inferensi mandiri yang memuat checkpoint `.pt` tanpa retrain, 100% reproduksibel (`SEED=42`, byte-exact MD5).
