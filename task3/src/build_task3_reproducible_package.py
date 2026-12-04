#!/usr/bin/env python3
"""
Build the complete, self-contained, 100% reproducible Task 3 deliverable package
strictly compliant with all 5 committee submission requirements:
  final_submission_task3_5enc_rerank_v5/
    ├── 01_Model_Training_Task3.ipynb        (Notebook 1: Full Training Pipeline, SEED=42, relative ./src/)
    ├── 02_Submission_Inference_Task3.ipynb  (Notebook 2: Inference ONLY, NO retraining, supports .pt & cached beams, exact MD5)
    ├── submission.csv                       (Exact copy of Kaggle ref 59310546, Public LB 0.64893, MD5 8977c3c64a14b6f0d53cb19a0c803894)
    ├── README.md
    ├── src/                                 (All Stage 1 + Stage 2 pure-encoder Python modules — zero external path dependencies)
    └── models/
        ├── meta_reranker_v5_bundle.joblib   (All 50 fitted Stage 2 10-fold models, 27.89 MB)
        ├── weights/                         (Stage 1 PyTorch .pt checkpoints: enc04_cooled_best.pt, enc05_best.pt, enc06_best.pt [+ enc01/02 if present])
        ├── oof_and_beams/                   (All 5 Pure Encoder OOF & Test beam CSVs)
        ├── sample_submission.csv
        └── metadata.json
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import nbformat as nbf

ROOT = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026")
TASK3_DIR = ROOT / "task3"
DATA_DIR = TASK3_DIR / "data"
OOF_DIR = TASK3_DIR / "oof"
SUB_SRC = TASK3_DIR / "submissions" / "final_sub2_5enc_rerank_v5.csv"

PKG_DIR = Path("/mnt/windows/datavidia_task3_data/submissions/final_submission_task3_5enc_rerank_v5")
PKG_SRC = PKG_DIR / "src"
PKG_MODELS = PKG_DIR / "models"
PKG_WEIGHTS = PKG_MODELS / "weights"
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
    PKG_SRC.mkdir(parents=True, exist_ok=True)
    PKG_WEIGHTS.mkdir(parents=True, exist_ok=True)
    PKG_BEAMS.mkdir(parents=True, exist_ok=True)
    NB_REPO_DIR.mkdir(parents=True, exist_ok=True)

    # Remove old stray root-level .py copies if present (keep root ultra-clean)
    for stray in ["meta_reranker_v5.py", "verify_submission.py"]:
        sp = PKG_DIR / stray
        if sp.exists():
            sp.unlink()

    # Bundle all Stage 1 & Stage 2 pure-encoder source scripts cleanly in ./src/
    src_files = [
        (TASK3_DIR / "kernels" / "enc01_bienc_mlm" / "train_enc01.py", PKG_SRC / "train_enc01.py"),
        (TASK3_DIR / "kernels" / "enc02_bienc_ctc" / "train_enc02.py", PKG_SRC / "train_enc02.py"),
        (TASK3_DIR / "kernels" / "enc04_richeda_ctc" / "train_enc04.py", PKG_SRC / "train_enc04.py"),
        (TASK3_DIR / "kernels" / "enc04_richeda_ctc" / "cooldown_and_infer_enc04.py", PKG_SRC / "cooldown_and_infer_enc04.py"),
        (TASK3_DIR / "kernels" / "enc05_sc_ctc_mod67" / "train_enc05.py", PKG_SRC / "train_enc05.py"),
        (TASK3_DIR / "kernels" / "enc05_sc_ctc_mod67" / "infer_enc05_only.py", PKG_SRC / "infer_enc05_only.py"),
        (TASK3_DIR / "kernels" / "enc06_maskpredict" / "train_enc06.py", PKG_SRC / "train_enc06.py"),
        (TASK3_DIR / "kernels" / "enc06_maskpredict" / "infer_enc06_only.py", PKG_SRC / "infer_enc06_only.py"),
        (TASK3_DIR / "src" / "meta_reranker_v5.py", PKG_SRC / "meta_reranker_v5.py"),
        (TASK3_DIR / "src" / "verify_submission.py", PKG_SRC / "verify_submission.py"),
    ]
    for src, dst in src_files:
        assert src.exists(), f"Missing script: {src}"
        shutil.copy2(src, dst)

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

    weights_present = []
    for wp in sorted(PKG_WEIGHTS.glob("*.pt")):
        weights_present.append(wp.name)
        checksums[f"weights/{wp.name}"] = {"bytes": wp.stat().st_size, "md5": md5_file(wp)}

    meta = {
        "competition": "Datavidia 11.0 - Task 3 (Stateful String Transformation Few-Shot Learning)",
        "team": "ETS rata kiri, lomba rata kanan",
        "champion_submission": "final_sub2_5enc_rerank_v5.csv",
        "kaggle_submission_ref": "59310546",
        "public_lb_acc2": 0.64893,
        "oof_10fold_tw_acc2": 0.61483,
        "oof_unseen_t_acc2": 0.61240,
        "oof_seen_tr_acc2": 0.63778,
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
        "weights_included": weights_present,
        "files": checksums,
    }
    (PKG_MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[OK] Consolidated {len(src_files)} scripts, {len(weights_present)} .pt weights, {len(beam_files)} beams + metadata.json")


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
            "Seluruh kode sumber Pure Encoder & Meta-Reranker dibundle secara relatif di `./src/` (nol path lokal)."
        ),
        nbf.v4.new_code_cell(
            "import os, random, hashlib, subprocess, sys\n"
            "import numpy as np\n"
            "from pathlib import Path\n\n"
            "SEED = 42\n"
            "random.seed(SEED)\n"
            "np.random.seed(SEED)\n"
            "os.environ['PYTHONHASHSEED'] = str(SEED)\n\n"
            "SRC_DIR = Path('./src')\n"
            "MODELS_DIR = Path('./models')\n"
            "WEIGHTS_DIR = MODELS_DIR / 'weights'\n"
            "BEAMS_DIR = MODELS_DIR / 'oof_and_beams'\n"
            "WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)\n"
            "BEAMS_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "print('SEED =', SEED)\n"
            "print('Bundled scripts:', sorted(p.name for p in SRC_DIR.glob('*.py')))\n"
            "print('Saved .pt weights:', sorted(p.name for p in WEIGHTS_DIR.glob('*.pt')))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Stage 1: Pelatihan 5 Pure Bidirectional Encoders (`is_causal=False`, ZERO Decoder)\n"
            "Set `RUN_STAGE1_GPU_TRAINING = True` untuk melatih ulang seluruh 5 neural encoder dari nol di GPU T4/A100."
        ),
        nbf.v4.new_code_cell(
            "RUN_STAGE1_GPU_TRAINING = False  # Set True on GPU to retrain all 5 Pure Encoders from scratch\n\n"
            "stage1_commands = [\n"
            "    ('ENC-01 (Pure BiEncoder MLM 32ep)',        [sys.executable, str(SRC_DIR / 'train_enc01.py')]),\n"
            "    ('ENC-02 (Pure BiEncoder CTC 32ep)',        [sys.executable, str(SRC_DIR / 'train_enc02.py')]),\n"
            "    ('ENC-04 (Rich-EDA 341-d Pure CTC)',        [sys.executable, str(SRC_DIR / 'train_enc04.py')]),\n"
            "    ('ENC-04 5ep Cosine Cooldown + Infer',      [sys.executable, str(SRC_DIR / 'cooldown_and_infer_enc04.py'), '--ckpt-dir', str(WEIGHTS_DIR), '--out-dir', str(BEAMS_DIR), '--cooldown-epochs', '5', '--cooldown-lr', '2.0e-4', '--min-lr', '1.5e-5', '--cooldown-ema', '0.995', '--test-tta', '12', '--oof-tta', '8', '--test-bs', '16', '--oof-bs', '16', '--top-k', '16']),\n"
            "    ('ENC-05 (437-d mod6/7 + InterCTC)',        [sys.executable, str(SRC_DIR / 'train_enc05.py')]),\n"
            "    ('ENC-05 Standalone Safe Infer',            [sys.executable, str(SRC_DIR / 'infer_enc05_only.py'), '--ckpt', str(WEIGHTS_DIR / 'enc05_best.pt'), '--out-dir', str(BEAMS_DIR), '--test-tta', '8', '--oof-tta', '6', '--bs', '16', '--top-k', '16']),\n"
            "    ('ENC-06 (Iterative Mask-Predict T=4)',     [sys.executable, str(SRC_DIR / 'train_enc06.py')]),\n"
            "]\n\n"
            "for name, cmd in stage1_commands:\n"
            "    print(f'[Stage 1] {name}')\n"
            "    if RUN_STAGE1_GPU_TRAINING:\n"
            "        subprocess.run(cmd, check=True)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Stage 2: Pelatihan 10-Fold Listwise Meta-Reranker v5 (FAQ #18, 126 Fitur, 50 Model)\n"
            "Menyimpan seluruh 50 model terlatih (`10× CatBoost-QuerySoftMax`, `10× LGBM`, `10× XGBoost`, `10× CatBoost-Binary`, `20× Bagged Neural MLP`) "
            "ke `./models/meta_reranker_v5_bundle.joblib`."
        ),
        nbf.v4.new_code_cell(
            "oofs = [str(BEAMS_DIR / fn) for fn in [\n"
            "    'enc01_val_oof.csv', 'enc02_val_oof.csv', 'enc04_final_val_oof.csv', 'enc05_val_oof.csv', 'enc06_val_oof.csv'\n"
            "]]\n"
            "tests = [str(BEAMS_DIR / fn) for fn in [\n"
            "    'enc01_test_beams.csv', 'enc02_test_beams.csv', 'enc04_final_test_beams.csv', 'enc05_test_beams.csv', 'enc06_test_beams.csv'\n"
            "]]\n\n"
            "cmd = [\n"
            "    sys.executable, str(SRC_DIR / 'meta_reranker_v5.py'),\n"
            "    '--oofs', *oofs, '--tests', *tests,\n"
            "    '--n_folds', '10', '--max_cands', '22',\n"
            "    '--save_bundle', str(MODELS_DIR / 'meta_reranker_v5_bundle.joblib'),\n"
            "    '--out_sub', './submission.csv',\n"
            "]\n"
            "subprocess.run(cmd, check=True)\n"
            "md5 = hashlib.md5(Path('./submission.csv').read_bytes()).hexdigest()\n"
            "print(f'Trained & verified MD5 = {md5} (Target: 8977c3c64a14b6f0d53cb19a0c803894)')\n"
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
            "Notebook ini **HANYA melakukan inferensi tanpa melatih ulang model** menggunakan:\n"
            "1. Bobot PyTorch Stage 1 (`.pt`) di `./models/weights/` (set `RUN_STAGE1_PT_INFERENCE = True` di GPU untuk inferensi langsung dari `.pt`, atau `False` untuk fast-path verifikasi ~25 detik menggunakan beam yang dihasilkan dari `.pt` tersebut).\n"
            "2. Bundle 50 model terlatih Stage 2 `./models/meta_reranker_v5_bundle.joblib`.\n\n"
            "- **Kaggle Ref:** `59310546` (`final_sub2_5enc_rerank_v5.csv`)\n"
            "- **Public LB Accuracy@2:** **`0.64893`** (100% Pure Encoder-Only, 19/19 FAQ Day 2 Compliant)\n"
            "- **Exact Target MD5:** `8977c3c64a14b6f0d53cb19a0c803894`\n"
        ),
        nbf.v4.new_code_cell(
            "import hashlib, json, math, os, subprocess, sys, time\n"
            "from collections import defaultdict\n"
            "from pathlib import Path\n\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from catboost import Pool\n\n"
            "t0 = time.time()\n"
            "SEED = 42\n"
            "TARGET_MD5 = '8977c3c64a14b6f0d53cb19a0c803894'\n"
            "RUN_STAGE1_PT_INFERENCE = False  # Set True on GPU to regenerate Stage-1 test beams directly from ./models/weights/*.pt\n\n"
            "SRC_DIR = Path('./src')\n"
            "MODELS_DIR = Path('./models')\n"
            "WEIGHTS_DIR = MODELS_DIR / 'weights'\n"
            "BEAMS_DIR = MODELS_DIR / 'oof_and_beams'\n"
            "sys.path.insert(0, str(SRC_DIR.resolve()))\n\n"
            "DATA_CANDIDATES = [\n"
            "    Path('./data'),\n"
            "    Path('/kaggle/input/task-3-datavidia-11-0'),\n"
            "    Path('/kaggle/input/competitions/task-3-datavidia-11-0'),\n"
            "    Path('/content/data'),\n"
            "    Path('/home/rasyaarya/lomba/datavidia/Datavidia_2026/task3/data'),\n"
            "]\n"
            "DATA_DIR = next((p for p in DATA_CANDIDATES if (p / 'test.csv').exists()), None)\n"
            "assert DATA_DIR is not None, 'Place train.csv and test.csv in ./data or /kaggle/input/task-3-datavidia-11-0!'\n"
            "print(f'DATA_DIR = {DATA_DIR}')\n"
            "print('Included .pt weights:', sorted(p.name for p in WEIGHTS_DIR.glob('*.pt')))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Stage 1 Inference dari Bobot `.pt` (Opsional GPU) & Muat Bundle Stage 2"
        ),
        nbf.v4.new_code_cell(
            "if RUN_STAGE1_PT_INFERENCE:\n"
            "    # Runs Stage-1 test inference directly from saved .pt checkpoints (NO training!)\n"
            "    if (WEIGHTS_DIR / 'enc04_cooled_best.pt').exists():\n"
            "        subprocess.run([\n"
            "            sys.executable, str(SRC_DIR / 'cooldown_and_infer_enc04.py'),\n"
            "            '--ckpt-dir', str(WEIGHTS_DIR), '--out-dir', str(BEAMS_DIR),\n"
            "            '--cooldown-epochs', '0', '--test-tta', '12', '--test-bs', '16', '--top-k', '16', '--skip-oof'\n"
            "        ], check=True)\n"
            "    if (WEIGHTS_DIR / 'enc05_best.pt').exists():\n"
            "        subprocess.run([\n"
            "            sys.executable, str(SRC_DIR / 'infer_enc05_only.py'),\n"
            "            '--ckpt', str(WEIGHTS_DIR / 'enc05_best.pt'), '--out-dir', str(BEAMS_DIR),\n"
            "            '--test-tta', '8', '--bs', '16', '--top-k', '16', '--skip-oof'\n"
            "        ], check=True)\n"
            "    if (WEIGHTS_DIR / 'enc06_best.pt').exists():\n"
            "        subprocess.run([\n"
            "            sys.executable, str(SRC_DIR / 'infer_enc06_only.py'),\n"
            "            '--ckpt', str(WEIGHTS_DIR / 'enc06_best.pt'), '--out-dir', str(BEAMS_DIR),\n"
            "            '--test-tta', '4', '--n-steps', '4', '--bs', '16', '--top-k', '16', '--skip-oof'\n"
            "        ], check=True)\n\n"
            "import meta_reranker_v5 as v5\n\n"
            "bundle_path = MODELS_DIR / 'meta_reranker_v5_bundle.joblib'\n"
            "assert bundle_path.exists(), f'Missing fitted bundle: {bundle_path}'\n"
            "bundle = joblib.load(bundle_path)\n"
            "print(f\"Loaded Stage-2 bundle: n_folds={bundle['n_folds']} | max_cands={bundle['max_cands']} | \"\n"
            "      f\"best_w(QSM,MLP,GBDT)={bundle['best_w']} | OOF TW-Acc@2={bundle['oof_tw_acc2']:.5f}\")\n\n"
            "train = pd.read_csv(DATA_DIR / 'train.csv', keep_default_na=False)\n"
            "test = pd.read_csv(DATA_DIR / 'test.csv', keep_default_na=False)\n"
            "sub_sample = pd.read_csv(MODELS_DIR / 'sample_submission.csv', keep_default_na=False)\n\n"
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
            "    'enc01_test_beams.csv', 'enc02_test_beams.csv', 'enc04_final_test_beams.csv',\n"
            "    'enc05_test_beams.csv', 'enc06_test_beams.csv',\n"
            "]\n"
            "te_maps = []\n"
            "for bn in beam_names:\n"
            "    df = pd.read_csv(BEAMS_DIR / bn, keep_default_na=False)\n"
            "    te_maps.append({rid: json.loads(c) for rid, c in zip(df['row_id'], df['cands'])})\n\n"
            "X_te, _, grp_te, meta_te = v5.extract_features_v5(test_items, te_maps, len(te_maps), max_cands=bundle['max_cands'])\n"
            "print(f'Extracted X_te={X_te.shape} for {len(test_items)} test queries in {time.time()-t0:.1f}s')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Stage 2 Inference (50 Model Terlatih) & Verifikasi Byte-Exact MD5"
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
- **Exact Target MD5:** `{TARGET_MD5}`  

## Struktur Paket (Memenuhi 5/5 Ketentuan Pengumpulan Panitia)
1. `01_Model_Training_Task3.ipynb` — Notebook 1: Pipeline pelatihan penuh (`SEED=42`, menggunakan `./src/` relatif).
2. `02_Submission_Inference_Task3.ipynb` — Notebook 2: Inferensi saja (**TANPA melatih ulang**), mendukung inferensi langsung dari `./models/weights/*.pt` (`RUN_STAGE1_PT_INFERENCE=True`) maupun fast-path (~25 detik di CPU) + `./models/meta_reranker_v5_bundle.joblib`, menghasilkan `submission.csv` dengan MD5 identik `{TARGET_MD5}`.
3. `submission.csv` — Salinan identik submission Kaggle ref `59310546`.
4. `src/` — Seluruh modul Python Stage 1 (5 Pure Encoders) & Stage 2 (Listwise Meta-Reranker v5).
5. `models/` — Bobot PyTorch `.pt` di `models/weights/`, bundle 50 model terlatih `meta_reranker_v5_bundle.joblib`, beam kandidat `oof_and_beams/`, `sample_submission.csv`, dan `metadata.json`.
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

    shutil.copy2(nb1_pkg, NB_REPO_DIR / "01_Model_Training_Task3.ipynb")
    shutil.copy2(nb2_pkg, NB_REPO_DIR / "02_Submission_Inference_Task3.ipynb")
    print(f"[OK] Mirrored notebooks into {NB_REPO_DIR}")


if __name__ == "__main__":
    main()
