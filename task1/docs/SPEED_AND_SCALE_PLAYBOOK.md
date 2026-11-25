# PLAYBOOK STRATEGI KECEPATAN & SKALABILITAS KOMPETISI DATA SCIENCE
*Panduan Best Practice untuk Kompetisi Skala Besar (>1 Juta Baris / Multiclass)*

## 1. Kombinasi Terbaik: Arsitektur Hybrid (Local Fast Exploration + Colab/Kaggle GPU Scaling)
Eksperimen membuktikan bahwa setup yang memberikan hasil terbaik (skor tertinggi + waktu tersingkat) adalah pola **Two-Tier Hybrid**:

### Tier 1: Eksplorasi Cepat & Feature Engineering di Lokal (CPU + Subsample 35%)
- Gunakan data subsample terstruktur 30-35% (misal hash entitas % 100 < 35).
- Pipeline Polars/DuckDB lokal sangat cepat (<1 menit untuk 1,2 juta baris).
- Uji korelasi fitur, Cramér's V, dan Feature Ablation di subsample ini. Waktu iterasi: **~3-4 menit per eksperimen**.
- Di tahap ini, singkirkan fitur noise sejak awal (pangkas dari 500 fitur menjadi 150-200 fitur inti).

### Tier 2: Heavy 5-Fold Training & Stacking di Google Colab / Kaggle (GPU)
- Pindahkan training 5-fold data penuh (100% data) ke Google Colab (A100/V100/T4) atau Kaggle Notebooks (2x T4).
- Konfigurasi GBDT GPU:
  - **XGBoost**: `tree_method="hist", device="cuda"` (1 fold selesai dalam 2-3 menit vs 25 menit di CPU).
  - **CatBoost**: `task_type="GPU"` (sangat cepat untuk categorical & OOF target stats).
  - **LightGBM**: `device="gpu"` atau histogram CPU terparalelisasi.
- **Deep Learning / Tabular Neural Nets**: Hanya layak dijalankan di Colab GPU (misal FT-Transformer, TabNet, atau Multi-Layer Perceptron dengan Entity Embeddings) untuk diversitas ensemble orthogonal terhadap pohon.

---

## 2. Checklist Optimasi Waktu Wajib Sebelum Training Penuh
1. **Dtype Downcasting**: Selalu cast numerik ke `float32`, `int16`, atau `int8` (menghemat 50% RAM dan mempercepat cache CPU/GPU).
2. **Feature Cutoff**: Jangan biarkan fitur dengan Cramér's V ~ 0 atau Gain ~ 0 masuk ke model final (setiap 100 fitur ekstra memperlambat training 25%).
3. **Optimasi Bins**: Gunakan `max_bin = 127` saat eksplorasi dan `max_bin = 255` hanya saat final pass.
4. **Subsampling Baris/Kolom**: Pasang `colsample_bytree = 0.50` dan `subsample = 0.80` (memangkas waktu training 40-50% dan memberikan regularisasi superior).
5. **Regularisasi Kategorikal Kardinalitas Tinggi**: Hindari raw category tanpa batas. Selalu pasang `min_data_per_group=500` dan `max_cat_threshold=16` agar pohon tidak terjebak membuat puluhan ribu split palsu.
