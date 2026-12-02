import os
import subprocess

# Clone into /tmp so /kaggle/working stays clean
subprocess.run(
    "rm -rf /tmp/Datavidia_2026 && git clone -b rasya --depth 1 https://github.com/rasyaarya/Datavidia_2026.git /tmp/Datavidia_2026",
    shell=True, check=True,
)
data_dir = "/kaggle/input/competitions/task-3-datavidia-11-0"
if not os.path.exists(os.path.join(data_dir, "train.csv")):
    data_dir = "/kaggle/input/task-3-datavidia-11-0"

# STRICT PILOT MODE ONLY (3 epochs, ~15-20 mins) to preserve 2h30m Kaggle GPU quota!
cmd = (
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "python -u /tmp/Datavidia_2026/task3/colab/train_exp11_dense_encoder.py "
    f"--data_dir {data_dir} --out_dir /kaggle/working --pilot --max_epochs 3 --max_minutes 35"
)
print("Running:", cmd, flush=True)
subprocess.run(cmd, shell=True, check=True)
