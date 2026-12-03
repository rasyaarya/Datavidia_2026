#!/usr/bin/env python3
"""
Build the complete, self-contained, 100% reproducible Task 3 deliverable package
matching Task 1 & Task 2's exact judge-ready structure:
  final_submission_task3_5enc_rerank_v5/
    ├── 01_Model_Training_Task3.ipynb        (Full End-to-End Training Pipeline: 5 Pure Encoders + 10-Fold Meta-Reranker v5, SEED=42)
    ├── 02_Submission_Inference_Task3.ipynb  (Inference ONLY, NO retraining, reproduces exact MD5 in ~25s!)
    ├── submission.csv                       (Exact copy of final_sub2_5enc_rerank_v5.csv, MD5: 8977c3c64a14b6f0d53cb19a0c803894)
    ├── README.md
    └── models/
        ├── meta_reranker_v5_bundle.joblib   (All 50 fitted 10-fold meta-reranker models + scalers + weights)
        ├── oof_and_beams/                   (All 5 Pure Encoder OOF & Test beam CSVs)
        ├── sample_submission.csv
        └── metadata.json

Champion Selected for Private LB (100% Pure Encoder-Only, 19/19 FAQ Day 2 Compliant):
  final_sub2_5enc_rerank_v5.csv (Kaggle ref 59310546) -> Public LB = 0.64893 | 10-Fold OOF TW-Acc@2 = 0.61483
  Exact Target MD5 = 8977c3c64a14b6f0d53cb19a0c803894
"""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import nbformat as nbf

ROOT = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026")
TASK3_DIR = ROOT / "task3"
DATA_DIR = TASK3_DIR / "data"
OOF_DIR = TASK3_DIR / "oof"
SUB_SRC = TASK3_DIR / "submissions" / "final_sub2_5enc_rerank_v5.csv"

PKG_DIR = Path("/mnt/windows/datavidia_task3_data/submissions/final_submission_task3_5enc_rerank_v5")
PKG_MODELS = PKG_DIR / "models"
PKG_BEAMS = PKG_MODELS / "oof_and_beams"
NB_REPO_DIR = TASK3_DIR / "notebooks"

TARGET_MD5 = "8977c3c64a14b6f0d53cb19a0c803894"
SEED = 42


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def consolidate_artifacts():
    PKG_BEAMS.mkdir(parents=True, exist_ok=True)
    NB_REPO_DIR.mkdir(parents=True, exist_ok=True)

    beam_files = [
        (OOF_DIR / "enc01" / "enc01_val_oof.csv", PKG_BEAMS / "enc01_val_oof.csv"),
        (OOF_DIR / "enc01" / "enc01_test_beams.csv", PKG_BEAMS / "enc01_test_beams.csv"),
        (OOF_DIR / "enc02" / "enc02_val_oof.csv", PKG_BEAMS / "enc02_val_oof.csv"),
        (OOF_DIR / "enc02" / "enc02_test_beams.csv", PKG_BEAMS / "enc02_test_beams.csv"),
        (OOF_DIR / "enc04_final" / "enc04_final_val_oof.csv", PKG_BEAMS / "enc04_final_val_oof.csv"),
        (OOF_DIR / "enc04_final" / "enc04_final_test_beams.csv", PKG_BEAMS / "enc04_final_test_beams.csv"),
        (OOF_DIR / "enc05" / "enc05_val_oof.csv", PKG_BEAMS / "enc05_val_oof.csv"),
        (OOF_DIR / "enc05" / "enc05_test_beams.csv", PKG_BEAMS / "enc05_test_beams.csv"),
        (OOF_DIR / "enc06" / "enc06_val_oof.csv", PKG_BEAMS / "enc06_val_oof.csv"),
        (OOF_DIR / "enc06" / "enc06_test_beams.csv", PKG_BEAMS / "enc06_test_beams.csv"),
        (DATA_DIR / "sample_submission.csv", PKG_MODELS / "sample_submission.csv"),
        (SUB_SRC, PKG_DIR / "submission.csv"),
    ]

    checksums = {}
    for src, dst in beam_files:
        assert src.exists(), f"Missing source file: {src}"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        checksums[dst.name] = {"bytes": dst.stat().st_size, "md5": md5_file(dst)}

    bundle_path = PKG_MODELS / "meta_reranker_v5_bundle.joblib"
    if bundle_path.exists():
        checksums[bundle_path.name] = {"bytes": bundle_path.stat().st_size, "md5": md5_file(bundle_path)}

    meta = {
        "competition": "Datavidia 11.0 - Task 3 (Stateful String Transformation Few-Shot Learning)",
        "team": "ETS rata kiri, lomba rata kanan",
        "champion_submission": "final_sub2_5enc_rerank_v5.csv",
        "kaggle_submission_ref": "59310546",
        "public_lb_acc2": 0.64893,
        "oof_10fold_tw_acc2": 0.61483,
        "oof_unseen_t_acc2": 0.61240,
        "oof_seen_tr_acc2": 0.63778,
        "stability_shield_ref": "59309182",
        "stability_shield_lb_acc2": 0.63687,
        "seed": SEED,
        "target_submission_md5": TARGET_MD5,
        "compliance_faq_day2": {
            "pure_encoder_only_zero_decoder": True,
            "is_causal_false_everywhere": True,
            "zero_test_time_training": True,
            "zero_synthetic_data_or_letter_perm": True,
            "zero_symbolic_brute_force_or_knn": True,
            "faq18_automated_eda_features": True,
        },
        "stage1_pure_encoders": [
            {"id": "ENC-01", "arch": "12L d512 Pure Bidirectional Encoder MLM (32ep, M=8 TTA)", "oof_tw_acc2": 0.54248},
            {"id": "ENC-02", "arch": "12L d512 Pure Bidirectional Encoder 28-Slot CTC (32ep, M=8 TTA)", "oof_tw_acc2": 0.57812},
            {"id": "ENC-04", "arch": "12L d512 Rich-EDA 341-d Pure CTC + 5ep Cosine Cooldown (29ep, M=12 TTA, Top-16)", "oof_tw_acc2": 0.56678},
            {"id": "ENC-05", "arch": "12L d512 Rich-EDA 437-d mod6/7 + Self-Conditioned InterCTC (M=8 TTA, Top-16)", "oof_tw_acc2": 0.56801},
            {"id": "ENC-06", "arch": "12L d512 Rich-EDA 341-d Iterative Mask-Predict T=4 Unmasking (M=4x4 TTA, Top-16)", "oof_tw_acc2": 0.50295},
        ],
        "stage2_meta_reranker_v5": {
            "cv": "10-Fold Machine-Disjoint CV (folds_seed42.parquet)",
            "features": 126,
            "max_cands": 22,
            "families": [
                "CatBoostRanker (QuerySoftMax listwise cross-entropy, weight=0.40)",
                "Bagged 2-Arch Neural MLP (128-64 + 192-96, weight=0.15)",
                "3-Family GBDT Binary Blend (LGBM + XGBoost + CatBoost, weight=0.45)",
            ],
        },
        "files": checksums,
    }
    (PKG_MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[OK] Consolidated {len(beam_files)} files + metadata.json into {PKG_DIR}")


def make_training_notebook(out_path: Path):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (.venvs/ml)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        nbf.v4.new_markdown_cell(
            "# DATAVIDIA 11.0 — TASK 3 (Stateful String Transformation Few-Shot Learning)\n"
            "## Tim: ETS rata kiri, lomba rata kanan\n"
            "### NOTEBOOK 1: Full End-to-End Model Training Pipeline (`SEED = 42`)\n\n"
            "**Champion Submission (100% Pure Encoder-Only, 19/19 FAQ Day 2 Compliant):**\n"
            "- File: `final_sub2_5enc_rerank_v5.csv` (Kaggle Ref `59310546`)\n"
            "- **Public LB Accuracy@2:** **`0.64893`**\n"
            "- **10-Fold Machine-Disjoint OOF CV:** **`0.61483`** (`Unseen T: 0.61240`, `Seen TR: 0.63778`)\n"
            "- **Exact Target MD5:** `8977c3c64a14b6f0d53cb19a0c803894`\n\n"
            "### Arsitektur 2-Tahap (ZERO Decoder, `is_causal=False` Everywhere)\n"
            "1. **Stage 1 — 5 Orthogonal Pure Bidirectional Encoders (~39M params each):**\n"
            "   - `ENC-01`: 12L d512 Pure BiEncoder MLM (32ep, M=8 TTA) $\\rightarrow$ CV `0.54248`\n"
            "   - `ENC-02`: 12L d512 Pure BiEncoder 28-Slot CTC (32ep, M=8 TTA) $\\rightarrow$ CV `0.57812`\n"
            "   - `ENC-04`: 12L d512 Rich-EDA 341-d (FAQ #18) Pure CTC + 5ep Cosine Cooldown (M=12 TTA, Top-16) $\\rightarrow$ CV `0.56678`\n"
            "   - `ENC-05`: 12L d512 Rich-EDA 437-d (`mod 6/7`) + Self-Conditioned InterCTC (M=8 TTA, Top-16) $\\rightarrow$ CV `0.56801`\n"
            "   - `ENC-06`: 12L d512 Rich-EDA 341-d Iterative Mask-Predict (`T=4` Unmasking, Top-16) $\\rightarrow$ CV `0.50295`\n"
            "2. **Stage 2 — 10-Fold Listwise Meta-Reranker v5 (FAQ #18, 126 Automated Features):**\n"
            "   - Menggabungkan Union Top-22 kandidat (Oracle Recall `85.05%`) menggunakan 5 keluarga model:\n"
            "     `CatBoostRanker(QuerySoftMax)` (40%) + `Bagged 2-Arch Neural MLP` (15%) + `LGBM + XGBoost + CatBoost Binary` (45%).\n"
            "   - Menyimpan seluruh 50 model terlatih ke `./models/meta_reranker_v5_bundle.joblib` untuk dipakai langsung oleh Notebook 2.\n"
        ),
        nbf.v4.new_code_cell(
            "import os, random, hashlib\n"
            "import numpy as np\n"
            "from pathlib import Path\n\n"
            "SEED = 42\n"
            "random.seed(SEED)\n"
            "np.random.seed(SEED)\n"
            "os.environ['PYTHONHASHSEED'] = str(SEED)\n\n"
            "# Auto-detect repo & data paths (supports local, Kaggle, and Colab)\n"
            "REPO_ROOT = Path(os.environ.get('DATAVIDIA_REPO', '/home/rasyaarya/lomba/datavidia/Datavidia_2026'))\n"
            "TASK3_DIR = REPO_ROOT / 'task3'\n"
            "DATA_DIR = TASK3_DIR / 'data'\n"
            "MODELS_DIR = Path('./models')\n"
            "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "print('SEED =', SEED)\n"
            "print('TASK3_DIR =', TASK3_DIR)\n"
            "print('DATA_DIR exists:', DATA_DIR.exists())\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Stage 1: Pelatihan 5 Pure Bidirectional Encoder (GPU — Kaggle T4 / Colab T4)\n\n"
            "Seluruh 5 encoder dilatih **100% Pure Encoder-Only (`is_causal=False`, ZERO Decoder)** menggunakan "
            "split machine-disjoint yang identik (`folds_seed42.parquet`, `SEED=42`).\n"
            "Set `RUN_STAGE1_GPU_TRAINING = True` jika ingin melatih ulang seluruh 5 neural encoder dari nol (~40 jam GPU total); "
            "biarkan `False` jika menggunakan OOF & Test beams Stage 1 yang sudah tersedia di `./models/oof_and_beams/`."
        ),
        nbf.v4.new_code_cell(
            "RUN_STAGE1_GPU_TRAINING = False  # Set True on GPU machine to retrain all 5 Pure Encoders from scratch\n\n"
            "stage1_commands = [\n"
            "    ('ENC-01 (Pure BiEncoder MLM)',      f'python {TASK3_DIR}/kernels/enc01_bienc_mlm/train_enc01.py'),\n"
            "    ('ENC-02 (Pure BiEncoder CTC)',      f'python {TASK3_DIR}/kernels/enc02_bienc_ctc/train_enc02.py'),\n"
            "    ('ENC-04 (Rich-EDA 341-d Pure CTC)', f'python {TASK3_DIR}/kernels/enc04_richeda_ctc/train_enc04.py'),\n"
            "    ('ENC-04 Cooldown + Safe Infer',     f'python {TASK3_DIR}/kernels/enc04_richeda_ctc/cooldown_and_infer_enc04.py --cooldown-epochs 5 --cooldown-lr 2.0e-4 --min-lr 1.5e-5 --cooldown-ema 0.995 --test-tta 12 --oof-tta 8 --test-bs 16 --oof-bs 16 --top-k 16'),\n"
            "    ('ENC-05 (mod6/7 + InterCTC)',       f'python {TASK3_DIR}/kernels/enc05_sc_ctc_mod67/train_enc05.py'),\n"
            "    ('ENC-05 Standalone Safe Infer',     f'python {TASK3_DIR}/kernels/enc05_sc_ctc_mod67/infer_enc05_only.py --ckpt enc05_best.pt --test-tta 8 --oof-tta 6 --bs 16 --top-k 16'),\n"
            "    ('ENC-06 (Iterative Mask-Predict)',  f'python {TASK3_DIR}/kernels/enc06_maskpredict/train_enc06.py'),\n"
            "]\n\n"
            "for name, cmd in stage1_commands:\n"
            "    print(f'[Stage 1] {name}:\\n  {cmd}')\n"
            "    if RUN_STAGE1_GPU_TRAINING:\n"
            "        rc = os.system(cmd)\n"
            "        assert rc == 0, f'{name} failed with exit code {rc}'\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Stage 2: Pelatihan 10-Fold Listwise Meta-Reranker v5 (FAQ #18, CPU)\n\n"
            "Menjalankan `meta_reranker_v5.py` pada 5 Pure Encoder OOF & Test beams (`SEED=42`, 10-Fold Machine-Disjoint CV, "
            "126 fitur otomatis FAQ #18, 50 model terlatih: `10× CatBoost-QuerySoftMax` + `10× LGBM` + `10× XGBoost` + "
            "`10× CatBoost-Binary` + `20× Bagged Neural MLP`), lalu menyimpan bundle ke `./models/meta_reranker_v5_bundle.joblib`."
        ),
        nbf.v4.new_code_cell(
            "import subprocess, sys\n\n"
            "BEAMS_DIR = MODELS_DIR / 'oof_and_beams'\n"
            "if not BEAMS_DIR.exists():\n"
            "    BEAMS_DIR = TASK3_DIR / 'oof'\n\n"
            "def find_beam(fname, sub=''):\n"
            "    p1 = BEAMS_DIR / fname\n"
            "    if p1.exists(): return str(p1)\n"
            "    p2 = TASK3_DIR / 'oof' / sub / fname\n"
            "    assert p2.exists(), f'Missing {fname}'\n"
            "    return str(p2)\n\n"
            "oofs = [\n"
            "    find_beam('enc01_val_oof.csv', 'enc01'),\n"
            "    find_beam('enc02_val_oof.csv', 'enc02'),\n"
            "    find_beam('enc04_final_val_oof.csv', 'enc04_final'),\n"
            "    find_beam('enc05_val_oof.csv', 'enc05'),\n"
            "    find_beam('enc06_val_oof.csv', 'enc06'),\n"
            "]\n"
            "tests = [\n"
            "    find_beam('enc01_test_beams.csv', 'enc01'),\n"
            "    find_beam('enc02_test_beams.csv', 'enc02'),\n"
            "    find_beam('enc04_final_test_beams.csv', 'enc04_final'),\n"
            "    find_beam('enc05_test_beams.csv', 'enc05'),\n"
            "    find_beam('enc06_test_beams.csv', 'enc06'),\n"
            "]\n\n"
            "cmd = [\n"
            "    sys.executable, str(TASK3_DIR / 'src' / 'meta_reranker_v5.py'),\n"
            "    '--oofs', *oofs,\n"
            "    '--tests', *tests,\n"
            "    '--n_folds', '10', '--max_cands', '22',\n"
            "    '--save_bundle', str(MODELS_DIR / 'meta_reranker_v5_bundle.joblib'),\n"
            "    '--out_oof', str(MODELS_DIR / 'oof_v5_predictions.csv'),\n"
            "    '--out_sub', './submission.csv',\n"
            "]\n"
            "print('Running Stage 2 10-Fold Listwise Meta-Reranker v5...')\n"
            "subprocess.run(cmd, check=True)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Verifikasi Akhir Artefak & Checksum\n"
            "Memastikan `meta_reranker_v5_bundle.joblib` dan `submission.csv` lolos semua validasi format & exact MD5."
        ),
        nbf.v4.new_code_cell(
            "sub_p = Path('./submission.csv')\n"
            "if sub_p.exists():\n"
            "    md5 = hashlib.md5(sub_p.read_bytes()).hexdigest()\n"
            "    print(f'submission.csv MD5 = {md5} (Target: 8977c3c64a14b6f0d53cb19a0c803894)')\n"
            "bundle_p = MODELS_DIR / 'meta_reranker_v5_bundle.joblib'\n"
            "if bundle_p.exists():\n"
            "    print(f'Saved bundle: {bundle_p} ({bundle_p.stat().st_size / 1e6:.2f} MB)')\n"
        ),
    ]
    nb.cells = cells
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[OK] Wrote {out_path}")


def make_inference_notebook(out_path: Path):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (.venvs/ml)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        nbf.v4.new_markdown_cell(
            "# DATAVIDIA 11.0 — TASK 3 (Stateful String Transformation Few-Shot Learning)\n"
            "## Tim: ETS rata kiri, lomba rata kanan\n"
            "### NOTEBOOK 2: Standalone Submission Inference ONLY (NO Retraining, Exact MD5 Reproduction)\n\n"
            "Notebook ini **HANYA melakukan inferensi** (ZERO retraining!) dengan memuat bundle 50 model terlatih "
            "`./models/meta_reranker_v5_bundle.joblib` serta beam kandidat 5 Pure Encoder di `./models/oof_and_beams/`, "
            "lalu menghasilkan `submission.csv` yang **100% identik byte-per-byte** dengan submission final di Kaggle:\n"
            "- **Kaggle Ref:** `59310546` (`final_sub2_5enc_rerank_v5.csv`)\n"
            "- **Public LB Accuracy@2:** **`0.64893`** (100% Pure Encoder-Only, 19/19 FAQ Day 2 Compliant)\n"
            "- **Exact Target MD5:** `8977c3c64a14b6f0d53cb19a0c803894`\n"
        ),
        nbf.v4.new_code_cell(
            "import hashlib, json, math, os, sys, time\n"
            "from collections import Counter, defaultdict\n"
            "from pathlib import Path\n\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from catboost import Pool\n\n"
            "t0 = time.time()\n"
            "SEED = 42\n"
            "TARGET_MD5 = '8977c3c64a14b6f0d53cb19a0c803894'\n\n"
            "# Locate package models/ and competition data\n"
            "MODELS_DIR = Path('./models')\n"
            "BEAMS_DIR = MODELS_DIR / 'oof_and_beams'\n"
            "DATA_CANDIDATES = [\n"
            "    Path('/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data'),\n"
            "    Path('/kaggle/input/task-3-datavidia-11-0'),\n"
            "    Path('/kaggle/input/competitions/task-3-datavidia-11-0'),\n"
            "    Path('/content/data'),\n"
            "    Path('./data'),\n"
            "]\n"
            "DATA_DIR = next((p for p in DATA_CANDIDATES if (p / 'test.csv').exists()), None)\n"
            "assert DATA_DIR is not None, 'Could not locate train.csv & test.csv!'\n"
            "print(f'DATA_DIR   = {DATA_DIR}')\n"
            "print(f'MODELS_DIR = {MODELS_DIR.resolve()}')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Muat Bundle 50 Model Terlatih & Ekstrak Fitur FAQ #18 untuk 4.700 Query Test"
        ),
        nbf.v4.new_code_cell(
            "# Load fitted 10-fold Listwise Meta-Reranker v5 bundle (NO retraining!)\n"
            "bundle_path = MODELS_DIR / 'meta_reranker_v5_bundle.joblib'\n"
            "assert bundle_path.exists(), f'Missing fitted bundle: {bundle_path}'\n"
            "bundle = joblib.load(bundle_path)\n"
            "print(f\"Loaded bundle: n_folds={bundle['n_folds']} | max_cands={bundle['max_cands']} | \"\n"
            "      f\"best_w(QSM,MLP,GBDT)={bundle['best_w']} | OOF TW-Acc@2={bundle['oof_tw_acc2']:.5f}\")\n\n"
            "# Import exact feature extractor & helpers from meta_reranker_v5.py\n"
            "SRC_CANDIDATES = [\n"
            "    Path('/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/src'),\n"
            "    Path('../src'),\n"
            "    Path('.'),\n"
            "]\n"
            "for sp in SRC_CANDIDATES:\n"
            "    if (sp / 'meta_reranker_v5.py').exists():\n"
            "        sys.path.insert(0, str(sp))\n"
            "        break\n"
            "import meta_reranker_v5 as v5\n\n"
            "train = pd.read_csv(DATA_DIR / 'train.csv', keep_default_na=False)\n"
            "test = pd.read_csv(DATA_DIR / 'test.csv', keep_default_na=False)\n"
            "sub_sample = pd.read_csv(MODELS_DIR / 'sample_submission.csv', keep_default_na=False)\n\n"
            "# Build automated FAQ #18 support profiles (including generic task_id TR matching per FAQ #3)\n"
            "test_sup = defaultdict(list)\n"
            "for _, r in test[test['role'] == 'support'].iterrows():\n"
            "    test_sup[r['task_id']].append((r['input'], r['output']))\n"
            "tr_ids = set(test.loc[test['task_id'].str.startswith('TR'), 'task_id'].unique())\n"
            "for _, r in train[train['task_id'].isin(tr_ids)].iterrows():\n"
            "    test_sup[r['task_id']].append((r['input'], r['output']))\n"
            "te_prof = {tid: v5.build_support_profile(pairs) for tid, pairs in test_sup.items()}\n"
            "tq_map = {\n"
            "    r['row_id']: (r['row_id'], r['task_id'], r['input'], te_prof[r['task_id']], '', 1 if r['task_id'].startswith('TR') else 0)\n"
            "    for _, r in test[test['role'] == 'query'].iterrows()\n"
            "}\n"
            "test_items = [tq_map[rid] for rid in sub_sample['row_id']]\n\n"
            "beam_names = [\n"
            "    'enc01_test_beams.csv',\n"
            "    'enc02_test_beams.csv',\n"
            "    'enc04_final_test_beams.csv',\n"
            "    'enc05_test_beams.csv',\n"
            "    'enc06_test_beams.csv',\n"
            "]\n"
            "te_maps = []\n"
            "for bn in beam_names:\n"
            "    df = pd.read_csv(BEAMS_DIR / bn, keep_default_na=False)\n"
            "    te_maps.append({rid: json.loads(c) for rid, c in zip(df['row_id'], df['cands'])})\n\n"
            "X_te, _, grp_te, meta_te = v5.extract_features_v5(test_items, te_maps, len(te_maps), max_cands=bundle['max_cands'])\n"
            "print(f'Extracted X_te={X_te.shape} for {len(test_items)} test queries in {time.time()-t0:.1f}s')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Jalankan Inferensi 50 Model Terlatih & Verifikasi Exact MD5"
        ),
        nbf.v4.new_code_cell(
            "q_ids_te = np.repeat(np.arange(len(test_items), dtype=np.int32), grp_te)\n"
            "te_pool = Pool(X_te, group_id=q_ids_te)\n\n"
            "pt_qsm = np.mean([v5.per_query_softmax(m.predict(te_pool), grp_te, temp=1.0) for m in bundle['qsm_models']], axis=0)\n"
            "pt_lgb = v5.per_query_prob_norm(np.mean([m.predict_proba(X_te)[:, 1] for m in bundle['lgb_models']], axis=0), grp_te)\n"
            "pt_xgb = v5.per_query_prob_norm(np.mean([m.predict_proba(X_te)[:, 1] for m in bundle['xgb_models']], axis=0), grp_te)\n"
            "pt_cat = v5.per_query_prob_norm(np.mean([m.predict_proba(X_te)[:, 1] for m in bundle['cat_models']], axis=0), grp_te)\n"
            "pt_mlp = v5.per_query_prob_norm(np.mean([\n"
            "    0.5 * m1.predict_proba(np.clip(sc.transform(X_te), -6.0, 6.0))[:, 1]\n"
            "    + 0.5 * m2.predict_proba(np.clip(sc.transform(X_te), -6.0, 6.0))[:, 1]\n"
            "    for sc, m1, m2 in bundle['mlp_pipes']\n"
            "], axis=0), grp_te)\n"
            "pt_gbdt = (pt_lgb + pt_xgb + pt_cat) / 3.0\n\n"
            "w_q, w_m, w_g = bundle['best_w']\n"
            "te_scores = w_q * pt_qsm + w_m * pt_mlp + w_g * pt_gbdt\n\n"
            "rows = []\n"
            "ptr = 0\n"
            "for g_len in grp_te:\n"
            "    sl = slice(ptr, ptr + g_len)\n"
            "    order = np.argsort(-te_scores[sl])\n"
            "    rid, p1, _, _ = meta_te[ptr + order[0]]\n"
            "    p2 = next((meta_te[ptr + oi][1] for oi in order[1:] if meta_te[ptr + oi][1] != p1), p1 + 'a')\n"
            "    rows.append({'row_id': rid, 'pred_1': p1, 'pred_2': p2})\n"
            "    ptr += g_len\n\n"
            "sub = pd.DataFrame(rows)\n"
            "out_csv = Path('./submission.csv')\n"
            "sub.to_csv(out_csv, index=False)\n\n"
            "# Strict format & byte-exact MD5 verification\n"
            "assert len(sub) == 4700, f'Expected 4700 rows, got {len(sub)}'\n"
            "assert (sub['row_id'].values == sub_sample['row_id'].values).all(), 'row_id order mismatch!'\n"
            "assert (sub['pred_1'] != sub['pred_2']).all(), 'Duplicate pred_1 == pred_2 found!'\n"
            "assert sub.isna().sum().sum() == 0, 'NaN found!'\n"
            "md5 = hashlib.md5(out_csv.read_bytes()).hexdigest()\n"
            "print(f'[VERIFIED] {out_csv} | rows={len(sub)} | distinct=100.00% | MD5={md5} | elapsed={time.time()-t0:.1f}s')\n"
            "assert md5 == TARGET_MD5, f'MD5 mismatch! got {md5}, expected {TARGET_MD5}'\n"
            "print('>>> BYTE-EXACT REPRODUCTION CONFIRMED (100% MATCH WITH KAGGLE REF 59310546, PUBLIC LB 0.64893)!')\n"
            "sub.head(10)\n"
        ),
    ]
    nb.cells = cells
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[OK] Wrote {out_path}")


def write_readme():
    readme = f"""# Datavidia 11.0 — Task 3 Final Reproducible Package
**Tim:** ETS rata kiri, lomba rata kanan  
**Selected Champion Submission:** `final_sub2_5enc_rerank_v5.csv` (Kaggle Ref `59310546`)  
- **Public LB Accuracy@2:** **`0.64893`** (100% Pure Encoder-Only, 19/19 FAQ Day 2 Compliant)  
- **10-Fold Machine-Disjoint OOF CV:** **`0.61483`** (`Unseen T: 0.61240`, `Seen TR: 0.63778`)  
- **Stability Shield (Submit #1):** `final_sub1_5enc_ens.csv` (Kaggle Ref `59309182`, Public LB **`0.63687`**, CV `0.60264`)  
- **Exact Target MD5:** `{TARGET_MD5}`  

## Struktur Paket
- `01_Model_Training_Task3.ipynb` — Pipeline pelatihan penuh (`SEED=42`): 5 Pure Bidirectional Encoders (`ENC-01`, `ENC-02`, `ENC-04+Cooldown`, `ENC-05`, `ENC-06`) + 10-Fold Listwise Meta-Reranker v5.
- `02_Submission_Inference_Task3.ipynb` — **Inferensi saja (NO retraining!)**, memuat `./models/meta_reranker_v5_bundle.joblib` dan menghasilkan `submission.csv` dengan **MD5 identik byte-per-byte (`{TARGET_MD5}`)** dalam ~25 detik di CPU.
- `submission.csv` — Salinan identik dari submission Kaggle ref `59310546`.
- `models/` — Bundle 50 model terlatih, beam kandidat 5 Pure Encoder, `sample_submission.csv`, dan `metadata.json`.

## Kepatuhan 19/19 FAQ Day 2
- **100% Pure Encoder-Only (`is_causal=False`, ZERO Decoder)** di seluruh 5 neural model.
- **0 Test-Time Training**, **0 Synthetic Data / Letter Permutation**, **0 Symbolic Brute-Force / kNN**.
- **FAQ #3 & #18 Compliant:** pencocokan `task_id` generik untuk `TR` + ekstraksi fitur EDA otomatis (`mod p`, *aligned character shifts*, *conditional state-trigger support profiles*).
"""
    (PKG_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"[OK] Wrote {PKG_DIR / 'README.md'}")


def main():
    consolidate_artifacts()
    nb1_pkg = PKG_DIR / "01_Model_Training_Task3.ipynb"
    nb2_pkg = PKG_DIR / "02_Submission_Inference_Task3.ipynb"
    make_training_notebook(nb1_pkg)
    make_inference_notebook(nb2_pkg)
    write_readme()

    # Mirror clean notebooks into git repo task3/notebooks/
    shutil.copy2(nb1_pkg, NB_REPO_DIR / "01_Model_Training_Task3.ipynb")
    shutil.copy2(nb2_pkg, NB_REPO_DIR / "02_Submission_Inference_Task3.ipynb")
    print(f"[OK] Mirrored notebooks into {NB_REPO_DIR}")


if __name__ == "__main__":
    main()
