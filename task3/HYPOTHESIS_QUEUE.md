# Hypothesis Queue — Datavidia 11.0 Task 3 (Revisi Pasca-FAQ Resmi & LB #1 = 0.75319)

> Seluruh kandidat 100% patuh FAQ Resmi (ZERO TTT, ZERO synthetic data, ZERO symbolic search, ZERO pretrained decoder; 100% trained from scratch on `train.csv`).

| Priority | Exp ID | Platform | Hipotesis | Expected Impact | Status |
|---:|---|---|---|---|---|
| 1 | `EXP-07` | Kaggle GPU (sisa ~4-5j setelah selesai) | **Word-Interleaved 12L `d=512` (~39M)**, 1-token `wi->oi` alignment, dedicated `beam=8` + 6x TTA | Sangat Tinggi (target CV `0.80–0.88+`) | **RUNNING (~23:00 WIB)** |
| 2 | `EXP-08` | **Google Colab GPU** | **Anti-Local-Optimum Word-Interleaved 12L `d=512`** (`dropout=0.10`, `wd=0.05`, EMA, Stochastic Support-Count Curriculum 4..12-shot) | Sangat Tinggi (pecah ceiling overfit ep-20) | **Ready (`task3/colab/train_exp08_colab.py`)** |
| 3 | `EXP-09` | **Google Colab GPU** | **Prefix-LM Word-Interleaved** (*Bidirectional Self-Attention* penuh antar seluruh 6–13 kalimat support + Causal Query) — ortogonal secara fundamental terhadap Causal murni! | Tinggi (sintesis aturan order-invariant + ensemble) | Queued |
| 4 | `EXP-10` | CPU / Colab GPU | **Orthogonal Ensemble Probability Reranking** (`EXP-04v2` Sentence-Level + `EXP-07` + `EXP-08` + `EXP-09` + Multi-Perm TTA) untuk memaksimalkan `Accuracy@2` | Tinggi (+3%–6% di atas single model terbaik) | Queued |
| — | ~~`EXP-05-TTT`~~ | — | ~~Test-Time Training~~ | — | **BANNED (FAQ Resmi)** |
