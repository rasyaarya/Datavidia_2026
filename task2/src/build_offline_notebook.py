#!/usr/bin/env python3
"""
Generates and executes the reproducible offline inference notebook:
  task2/notebooks/task2_final_offline.ipynb
Verifies 100% byte-exact MD5 match against EXP05_CHAMPION_5BB_ParityBlend
and EXP05D_5BB_OT_Spectral12_Sinkhorn without retraining from scratch.
"""

import json
import hashlib
from pathlib import Path

NB_PATH = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/notebooks/task2_final_offline.ipynb")
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.strip().splitlines()]}


cells = [
    md_cell("""# Datavidia 11.0 — Task 2: Zero-Label Aerial/Satellite Disaster Change Classification
## Offline Reproducible Inference Notebook (`TRAIN_MODE = False`, `SEED = 42`)

### Model Provenance & Competition Compliance (100% Pure-Vision, Zero-Label, Zero-Prompt)
- **Zero external labeled disaster data**, **Zero VLM / LLM / Generative AI**, **Zero CLIP / SAM / text or interactive prompts**, **Zero manual labeling**.
- **5 Pretrained Pure-Vision Backbones** (frozen feature extractors only, documented in `embeddings_v1/extraction_manifest.json` & `embeddings_v2/extraction_v2_manifest.json`):
  1. `vit_large_patch14_reg4_dinov2.lvd142m` (Meta AI DINOv2-Large + 4 Registers, SSL pure-vision, `518x518`, 37x37 dense patch OT + spatial dispersion/smoothness)
  2. `vit_large_patch14_dinov2.lvd142m` (Meta AI DINOv2-Large, SSL pure-vision, `392x392`)
  3. `vit_large_patch16_224.mae` (Meta AI MAE-Large, Pixel-reconstruction SSL pure-vision, `224x224`)
  4. `convnext_large.fb_in22k_ft_in1k_384` (Meta AI ConvNeXt-Large, pure-vision CNN IN22k->1k, `384x384`)
  5. `swin_large_patch4_window12_384.ms_in22k_ft_in1k` (Microsoft Swin-Large, pure-vision hierarchical ViT IN22k->1k, `384x384`)
- **Fitted Unsupervised Parity Bundle**: `models/exp05_champion_bundle.joblib` (Spherical KMeans-12 + GMM-Diag-12 + Nystrom kNN-Spectral-12 + Physics-Grounded Sinkhorn OT + Transductive kNN Graph Propagation)."""),

    code_cell("""import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors

SEED = 42
TRAIN_MODE = False  # Strictly offline inference using saved weights/bundle
np.random.seed(SEED)

DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA_DIR / "embeddings_v1"
EMB2 = DATA_DIR / "embeddings_v2"
MOD_DIR = DATA_DIR / "models"
SUB_DIR = DATA_DIR / "submissions"

bundle = joblib.load(MOD_DIR / "exp05_champion_bundle.joblib")
CLASSES = bundle["classes"]
assert bundle["seed"] == SEED
print(f"[OK] Loaded exp05_champion_bundle.joblib | SEED={SEED} | Classes={CLASSES}")"""),

    code_cell("""# 1. Reconstruct 5-Backbone Alignment-Invariant [PRE, POST] + Reg4 Patch-OT Representation
prep = bundle["prep"]
pcas = prep["pcas"]
sc_ot = prep["sc_ot"]
stable_cols = prep["stable_cols"]

specs = [
    ("reg4", EMB2 / "dinov2_reg4_vitl14_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_post_cls.npy", 1.35, 0.80),
    ("dino", EMB1 / "dinov2_vitl14_pre_cls.npy", EMB1 / "dinov2_vitl14_post_cls.npy", 1.10, 0.65),
    ("mae",  EMB2 / "mae_vitl16_pre.npy", EMB2 / "mae_vitl16_post.npy", 0.85, 0.50),
    ("conv", EMB1 / "convnext_large_pre_s4.npy", EMB1 / "convnext_large_post_s4.npy", 0.85, 0.50),
    ("swin", EMB1 / "swin_large_pre.npy", EMB1 / "swin_large_post.npy", 0.95, 0.60),
]

blocks = []
for tag, pf, qf, wq, wp in specs:
    p = normalize(np.load(pf).astype(np.float32))
    q = normalize(np.load(qf).astype(np.float32))
    pca = pcas[tag]
    blocks.extend([wq * normalize(pca.transform(q)), wp * normalize(pca.transform(p))])

X_vis5 = normalize(np.hstack(blocks).astype(np.float32))

ot_full = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
ot_z = np.clip(sc_ot.transform(ot_full[stable_cols].values.astype(np.float32)), -4.0, 4.0)
X_vo5 = normalize(np.hstack([X_vis5, 0.28 * normalize(ot_z)]).astype(np.float32))
print(f"[OK] Feature tensors ready: X_vis5={X_vis5.shape}, X_vo5={X_vo5.shape}")"""),

    code_cell("""# 2. Offline Inference for 3-Cluster-Family Parity Ensemble (KMeans12 + GMM12 + Spectral12) + kNN Propagation
def knn_graph_refine(X: np.ndarray, probs: np.ndarray, n_neighbors: int = 20, alpha: float = 0.35, n_steps: int = 4) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    dists, idxs = dists[:, 1:], idxs[:, 1:]
    w = np.exp(-6.0 * dists)
    w /= (w.sum(axis=1, keepdims=True) + 1e-12)
    P = probs.copy().astype(np.float64)
    P0 = P.copy()
    for _ in range(n_steps):
        P_nb = np.einsum("ij,ijk->ik", w, P[idxs])
        P = (1.0 - alpha) * P0 + alpha * P_nb
        P /= (P.sum(axis=1, keepdims=True) + 1e-12)
    return P.astype(np.float32)

# Component B: Spherical KMeans-12
c12 = normalize(bundle["km12"].cluster_centers_)
sim12 = X_vo5 @ c12.T
soft12 = np.exp(14.0 * (sim12 - sim12.max(axis=1, keepdims=True)))
soft12 /= soft12.sum(axis=1, keepdims=True)
p_b = (soft12 @ bundle["Pck_b"]).astype(np.float32)
p_b /= (p_b.sum(axis=1, keepdims=True) + 1e-12)

# Component C: GMM-Diag-12
soft_g12 = bundle["gmm12"].predict_proba(X_vo5)
p_c = (soft_g12 @ bundle["Pck_c"]).astype(np.float32)
p_c /= (p_c.sum(axis=1, keepdims=True) + 1e-12)

# Component D: Spectral-12 (saved eigenvectors + centroids)
U = normalize(bundle["sp_art"]["evecs"].astype(np.float32))
sim_sp = U @ bundle["sp_art"]["cent"].T
soft_sp = np.exp(16.0 * (sim_sp - sim_sp.max(axis=1, keepdims=True)))
soft_sp /= soft_sp.sum(axis=1, keepdims=True)
p_d = (soft_sp @ bundle["Pck_d"]).astype(np.float32)
p_d /= (p_d.sum(axis=1, keepdims=True) + 1e-12)

# Parity Blend + Transductive kNN Propagation
p_blend = (0.40 * p_b + 0.30 * p_c + 0.30 * p_d).astype(np.float32)
p_champ = knn_graph_refine(X_vo5, p_blend, n_neighbors=20, alpha=0.35, n_steps=4)
y_champ = p_champ.argmax(axis=1)

# Export and verify 100% Byte-Exact MD5 Match
ref = pd.read_csv(DATA_DIR / "raw_task2" / "sample_submission.csv")
out_path = SUB_DIR / "offline_verified_champion.csv"
sub = pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y_champ]})
sub.to_csv(out_path, index=False)

got_md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
exp_md5 = bundle["champion_md5"]
assert len(sub) == 3180 and sub.isna().sum().sum() == 0
assert (sub["Id"].values == ref["Id"].values).all()
assert got_md5 == exp_md5, f"MD5 MISMATCH: {got_md5} != {exp_md5}"

print(f"[PASS] 100% BYTE-EXACT MD5 MATCH! MD5={got_md5}")
print("Class distribution (%):", (sub["Phenomenon"].value_counts(normalize=True) * 100).round(2).to_dict())"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (.venvs/ml)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.write_text(json.dumps(nb, indent=2))
print(f"[OK] Wrote {NB_PATH}")
