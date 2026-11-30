# Menjalankan `EXP-08` (Anti-Local-Optimum 12L `d=512` Word-Interleaved + EMA) di Google Colab GPU

Skrip ini otomatis menyesuaikan GPU Colab Anda:
- **A100 / L4 (`sm >= 80`)**: native `bfloat16` + FlashAttention + batch 64/32 (paling cepat, ~3x–6x lebih cepat dari Kaggle T4!).
- **T4 (`sm 75`)**: native `float16` + `GradScaler` + `grad_accum=4` (effective batch 64, aman VRAM 15 GB).
- **Auto-Resume**: Menyimpan `exp08_last.pt` & `exp08_best.pt` tiap 3 epoch (arahkan `--out_dir` ke Google Drive agar aman jika runtime putus).

## Langkah Eksekusi di Terminal Colab (atau via `agy` di Colab)

```bash
# 1. Clone repo branch rasya
git clone -b rasya https://github.com/rasyaarya/Datavidia_2026.git /content/Datavidia_2026
# (Jika private repo, gunakan PAT atau upload folder task3/colab/)

# 2. Unduh dataset kompetisi (pastikan ~/.kaggle/kaggle.json terpasang)
mkdir -p /content/data
kaggle competitions download -c task-3-datavidia-11-0 -p /content/data
unzip -o /content/data/task-3-datavidia-11-0.zip -d /content/data

# 3. Jalankan EXP-08 di background (log realtime di /content/exp08.log)
# Ganti --out_dir ke /content/drive/MyDrive/datavidia_task3/exp08 jika Google Drive sudah di-mount!
nohup python -u /content/Datavidia_2026/task3/colab/train_exp08_colab.py \
  --data_dir /content/data \
  --out_dir /content/exp08_out \
  --max_epochs 45 \
  --max_minutes 360 \
  > /content/exp08.log 2>&1 &

# 4. Pantau progres
tail -f /content/exp08.log
```
