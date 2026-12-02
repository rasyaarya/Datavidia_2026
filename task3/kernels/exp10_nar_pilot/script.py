import os
import subprocess

subprocess.run(
    "git clone -b rasya --depth 1 https://github.com/rasyaarya/Datavidia_2026.git /kaggle/working/Datavidia_2026",
    shell=True, check=True,
)
data_dir = "/kaggle/input/competitions/task-3-datavidia-11-0"
if not os.path.exists(os.path.join(data_dir, "train.csv")):
    data_dir = "/kaggle/input/task-3-datavidia-11-0"

cmd = (
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "python -u /kaggle/working/Datavidia_2026/task3/colab/train_exp10_nar_cmlm.py "
    f"--data_dir {data_dir} --out_dir /kaggle/working/exp10_pilot --pilot"
)
print("Running:", cmd, flush=True)
subprocess.run(cmd, shell=True, check=True)
