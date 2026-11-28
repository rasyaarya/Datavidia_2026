#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Branch A: Pure DINOv2-Large + Patch-OT Unsupervised Pipeline.
100% Zero-Label, Pure-Vision SSL + Physics-Grounded Optimal Transport Alignment.
Deterministic SEED = 42.

Exclusive Inputs:
  - DINOv2-ViT-L/14 embeddings (pre_cls, post_cls, patch_ot, tta300_* subset)
  - Cloud-masked physical/spectral/texture features (physics_v2.parquet)
  - sample_submission.csv (exact 3,180 ID order)

Outputs:
  - /mnt/windows/datavidia_task2_data/submissions/branch_a_dinov2.csv
  - /mnt/windows/datavidia_task2_data/branch_a_probs.npy           (3180, 6) float32 in CLASSES order
  - /mnt/windows/datavidia_task2_data/models/branch_a_dinov2.joblib
  - /mnt/windows/datavidia_task2_data/branch_a_summary.json
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]

DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB_DIR = DATA_DIR / "embeddings_v1"
SUB_DIR = DATA_DIR / "submissions"
MODEL_DIR = DATA_DIR / "models"

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audit_metrics import compute_independent_physical_scores  # noqa: E402

# Exclude 3 center-sensitive Patch-OT features (TTA corr < 0.50 due to crop/shift)
# Retain 11 shift/TTA-stable Patch-OT geometry & radiality features (TTA corr 0.79 - 0.94)
STABLE_PATCH_OT_COLS = [
    "dino_anom_mean",
    "dino_anom_std",
    "dino_anom_p90",
    "dino_anom_max",
    "dino_anom_peak_to_med",
    "dino_anom_r_gyr",
    "dino_anom_entropy",
    "dino_anom_gini",
    "dino_anom_border_ratio",
    "dino_anom_top10_spread",
    "dino_sym_chamfer",
]


def build_features(
    pre_cls: np.ndarray,
    post_cls: np.ndarray,
    pot_values: np.ndarray,
    pca_emb: PCA | None = None,
    scaler_pot: StandardScaler | None = None,
    pca_dim: int = 64,
    pot_weight: float = 0.30,
    diff_weight: float = 1.0,
) -> tuple[np.ndarray, PCA, StandardScaler]:
    """
    Construct alignment-invariant L2-normalized DINOv2 + Patch-OT change representation:
      1. L2-normalize pre_cls and post_cls -> p_norm, q_norm.
      2. Form [diff_weight * (q_norm - p_norm), q_norm, p_norm] (3072-D).
      3. Project via PCA(pca_dim) and L2-normalize.
      4. Standardize Patch-OT features, clip to [-4, 4], L2-normalize, scale by pot_weight.
      5. Concatenate and L2-normalize onto the unit hypersphere.
    """
    p_norm = normalize(pre_cls.astype(np.float32))
    q_norm = normalize(post_cls.astype(np.float32))
    emb_concat = np.hstack([diff_weight * (q_norm - p_norm), q_norm, p_norm])

    if pca_emb is None:
        pca_emb = PCA(n_components=pca_dim, whiten=False, random_state=SEED)
        z_emb = pca_emb.fit_transform(emb_concat)
    else:
        z_emb = pca_emb.transform(emb_concat)
    z_emb = normalize(z_emb)

    if scaler_pot is None:
        scaler_pot = StandardScaler()
        z_pot = scaler_pot.fit_transform(pot_values.astype(np.float32))
    else:
        z_pot = scaler_pot.transform(pot_values.astype(np.float32))
    z_pot = normalize(np.clip(z_pot, -4.0, 4.0))

    x_fused = normalize(np.hstack([z_emb, pot_weight * z_pot])).astype(np.float32)
    return x_fused, pca_emb, scaler_pot


def unbalanced_sinkhorn_ot(
    affinity_kc: np.ndarray,
    cluster_weights: np.ndarray,
    target_prior: np.ndarray | None = None,
    eps: float = 0.15,
    tau: float = 0.60,
    n_iter: int = 300,
) -> np.ndarray:
    """
    Deterministic Unbalanced Entropic Optimal Transport (Sinkhorn-Knopp) mapping K clusters -> 6 classes.
    Enforces exact row marginal (every cluster's mass sums to r_k) and KL-relaxed uniform
    column marginal (prevents minority-class collapse while allowing natural class imbalance).
    Returns P(class | cluster) of shape (K, 6) with rows summing to 1.
    """
    n_classes = affinity_kc.shape[1]
    if target_prior is None:
        target_prior = np.ones(n_classes, dtype=np.float64) / n_classes

    a_scaled = (affinity_kc - affinity_kc.mean()) / (affinity_kc.std() + 1e-8)
    kernel = np.exp(np.clip(a_scaled / eps, -40.0, 40.0))

    v = np.ones(n_classes, dtype=np.float64)
    p_exp = tau / (tau + eps)
    u = np.ones(affinity_kc.shape[0], dtype=np.float64)
    for _ in range(n_iter):
        u = cluster_weights / (kernel @ v + 1e-12)
        v = (target_prior / (kernel.T @ u + 1e-12)) ** p_exp

    plan = (u[:, None] * kernel) * v[None, :]
    p_c_given_k = plan / (plan.sum(axis=1, keepdims=True) + 1e-12)
    return p_c_given_k


def evaluate_candidate(
    name: str,
    model_type: str,
    k: int,
    x_full: np.ndarray,
    x_tta: np.ndarray,
    tta_idx: np.ndarray,
    phys_mat: np.ndarray,
    raw_emb_eval: np.ndarray,
    eps: float = 0.15,
    tau: float = 0.60,
) -> dict:
    """Fit a clustering candidate, align clusters to classes, and compute all objective metrics."""
    if model_type == "kmeans":
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(x_full)
        cl_full = model.labels_
        cl_tta = model.predict(x_tta)
        # Soft distances -> softmax probabilities for KMeans
        dists = model.transform(x_full)
        logits = -dists / (dists.std() + 1e-8)
        logits -= logits.max(axis=1, keepdims=True)
        soft_full = np.exp(logits)
        soft_full /= soft_full.sum(axis=1, keepdims=True)
        dists_t = model.transform(x_tta)
        logits_t = -dists_t / (dists.std() + 1e-8)
        logits_t -= logits_t.max(axis=1, keepdims=True)
        soft_tta = np.exp(logits_t)
        soft_tta /= soft_tta.sum(axis=1, keepdims=True)
    elif model_type == "gmm_full":
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-4,
            n_init=8,
            max_iter=300,
            random_state=SEED,
        ).fit(x_full)
        cl_full = model.predict(x_full)
        cl_tta = model.predict(x_tta)
        soft_full = model.predict_proba(x_full)
        soft_tta = model.predict_proba(x_tta)
    elif model_type == "agg_ward":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(x_full)
        cl_full = model.labels_
        centroids = normalize(
            np.vstack([x_full[cl_full == c].mean(axis=0) for c in range(k)])
        )
        cl_tta = (x_tta @ centroids.T).argmax(axis=1)
        sim_f = (x_full @ centroids.T) * 10.0
        sim_f -= sim_f.max(axis=1, keepdims=True)
        soft_full = np.exp(sim_f)
        soft_full /= soft_full.sum(axis=1, keepdims=True)
        sim_t = (x_tta @ centroids.T) * 10.0
        sim_t -= sim_t.max(axis=1, keepdims=True)
        soft_tta = np.exp(sim_t)
        soft_tta /= soft_tta.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Cluster -> Class Alignment (Hungarian for K=6, Unbalanced Sinkhorn OT for K>6)
    affinity_kc = np.zeros((k, 6), dtype=np.float64)
    r_weights = np.zeros(k, dtype=np.float64)
    for ki in range(k):
        mask = cl_full == ki
        r_weights[ki] = mask.mean()
        if mask.sum() > 0:
            affinity_kc[ki] = phys_mat[mask].mean(axis=0)

    if k == 6:
        row_ind, col_ind = linear_sum_assignment(-affinity_kc)
        p_ck = np.zeros((6, 6), dtype=np.float64)
        for r_i, c_i in zip(row_ind, col_ind):
            p_ck[r_i, c_i] = 1.0
        probs_full = soft_full @ p_ck
        probs_tta = soft_tta @ p_ck
        y_full = np.array([col_ind[list(row_ind).index(c)] for c in cl_full])
        y_tta = np.array([col_ind[list(row_ind).index(c)] for c in cl_tta])
    else:
        p_ck = unbalanced_sinkhorn_ot(affinity_kc, r_weights, eps=eps, tau=tau)
        probs_full = soft_full @ p_ck
        probs_tta = soft_tta @ p_ck
        y_full = probs_full.argmax(axis=1)
        y_tta = probs_tta.argmax(axis=1)

    probs_full = probs_full.astype(np.float32)
    probs_full /= probs_full.sum(axis=1, keepdims=True)

    # Geometry metrics (sub-cluster & 6-class, in engineered space + raw DINOv2 space)
    sub_sil_cos = float(silhouette_score(x_full, cl_full, metric="cosine", random_state=SEED))
    sub_dbi = float(davies_bouldin_score(x_full, cl_full))
    sub_tta_ari = float(adjusted_rand_score(cl_full[tta_idx], cl_tta))

    cls_sil_cos = float(silhouette_score(x_full, y_full, metric="cosine", random_state=SEED))
    cls_dbi = float(davies_bouldin_score(x_full, y_full))
    cls_raw_sil_cos = float(silhouette_score(raw_emb_eval, y_full, metric="cosine", random_state=SEED))
    cls_raw_dbi = float(davies_bouldin_score(raw_emb_eval, y_full))
    cls_tta_ari = float(adjusted_rand_score(y_full[tta_idx], y_tta))
    cls_tta_nmi = float(normalized_mutual_info_score(y_full[tta_idx], y_tta))
    cls_tta_agree = float((y_full[tta_idx] == y_tta).mean())

    # 6x6 Physical Signature Matrix
    phys_6x6 = np.zeros((6, 6), dtype=np.float64)
    for ci in range(6):
        mk = y_full == ci
        if mk.sum() > 0:
            phys_6x6[ci] = phys_mat[mk].mean(axis=0)

    diag = np.diag(phys_6x6)
    diag_ranks = []
    diag_margins = []
    for ci in range(6):
        row = phys_6x6[ci]
        diag_ranks.append(int((row > row[ci]).sum() + 1))
        diag_margins.append(round(float(row[ci] - np.delete(row, ci).max()), 4))

    counts = np.bincount(y_full, minlength=6)
    pcts = {CLASSES[i]: round(float(counts[i] / len(y_full) * 100.0), 2) for i in range(6)}
    emp_p = counts / len(y_full)
    entropy_norm = float(-(emp_p * np.log(emp_p + 1e-12)).sum() / np.log(6.0))

    return {
        "name": name,
        "model_type": model_type,
        "k": k,
        "model": model,
        "p_ck": p_ck,
        "affinity_kc": affinity_kc,
        "probs": probs_full,
        "y_pred": y_full,
        "metrics": {
            "name": name,
            "model_type": model_type,
            "k": k,
            "subcluster_sil_cos": round(sub_sil_cos, 4),
            "subcluster_dbi": round(sub_dbi, 4),
            "subcluster_tta300_ari": round(sub_tta_ari, 4),
            "class_sil_cos": round(cls_sil_cos, 4),
            "class_dbi": round(cls_dbi, 4),
            "class_raw_dinov2_sil_cos": round(cls_raw_sil_cos, 4),
            "class_raw_dinov2_dbi": round(cls_raw_dbi, 4),
            "tta300_class_ari": round(cls_tta_ari, 4),
            "tta300_class_nmi": round(cls_tta_nmi, 4),
            "tta300_class_agree": round(cls_tta_agree, 4),
            "phys_diag_mean": round(float(diag.mean()), 4),
            "phys_diag_top1_count": int(sum(r == 1 for r in diag_ranks)),
            "phys_diag_ranks": {CLASSES[i]: diag_ranks[i] for i in range(6)},
            "phys_diag_margins": {CLASSES[i]: diag_margins[i] for i in range(6)},
            "min_diag_margin": round(float(min(diag_margins)), 4),
            "class_pcts": pcts,
            "min_cls_pct": round(float(min(pcts.values())), 2),
            "earthquake_pct": pcts["Earthquake"],
            "entropy_norm": round(entropy_norm, 4),
            "phys_6x6": pd.DataFrame(
                phys_6x6, index=CLASSES, columns=[f"phys_{c}" for c in CLASSES]
            )
            .round(4)
            .to_dict(),
        },
    }


def main() -> None:
    t0 = time.time()
    np.random.seed(SEED)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load DINOv2-Large embeddings & physics_v2
    ref_sub = pd.read_csv(DATA_DIR / "raw_task2" / "sample_submission.csv")
    ids = ref_sub["Id"].astype(str).values

    pre_cls = np.load(EMB_DIR / "dinov2_vitl14_pre_cls.npy").astype(np.float32)
    post_cls = np.load(EMB_DIR / "dinov2_vitl14_post_cls.npy").astype(np.float32)
    tta_idx = np.load(EMB_DIR / "tta300_indices.npy")
    tta_pre = np.load(EMB_DIR / "dinov2_vitl14_tta300_pre_cls.npy").astype(np.float32)
    tta_post = np.load(EMB_DIR / "dinov2_vitl14_tta300_post_cls.npy").astype(np.float32)

    pot_df = pd.read_parquet(EMB_DIR / "dinov2_vitl14_patch_ot.parquet")
    tta_pot_df = pd.read_parquet(EMB_DIR / "dinov2_vitl14_tta300_patch_ot.parquet")
    phys_df = pd.read_parquet(DATA_DIR / "physics_v2.parquet")

    assert (pot_df["Id"].astype(str).values == ids).all(), "Patch-OT ID order mismatch!"
    assert (phys_df["Id"].astype(str).values == ids).all(), "Physics ID order mismatch!"
    assert len(pre_cls) == 3180 and len(post_cls) == 3180

    # Independent physical scores (z-scored across 3,180 samples)
    phys_scores_df = compute_independent_physical_scores(phys_df, pot_df)
    phys_mat = phys_scores_df[[f"phys_{c}" for c in CLASSES]].values

    # 2. Engineer alignment-invariant DINOv2 + stable Patch-OT features
    x_pot = pot_df[STABLE_PATCH_OT_COLS].values.astype(np.float32)
    x_tta_pot = tta_pot_df[STABLE_PATCH_OT_COLS].values.astype(np.float32)

    pca_dim = 64
    pot_weight = 0.30
    x_full, pca_emb, scaler_pot = build_features(
        pre_cls, post_cls, x_pot, pca_dim=pca_dim, pot_weight=pot_weight
    )
    x_tta, _, _ = build_features(
        tta_pre, tta_post, x_tta_pot, pca_emb=pca_emb, scaler_pot=scaler_pot,
        pca_dim=pca_dim, pot_weight=pot_weight,
    )

    # Raw L2-normalized [post - pre, post, pre] reference space for unbiased geometry evaluation
    p_n = normalize(pre_cls)
    q_n = normalize(post_cls)
    raw_emb_eval = normalize(np.hstack([q_n - p_n, q_n, p_n]))

    print(
        f"[INFO] Engineered DINOv2+PatchOT space: {x_full.shape} | "
        f"PCA64 explained_var={pca_emb.explained_variance_ratio_.sum():.4f}"
    )

    # 3. Compare clustering approaches
    specs = [
        ("KMeans_K6_Hungarian", "kmeans", 6),
        ("GMM_Full_K6_Hungarian", "gmm_full", 6),
        ("AggWard_K24_SinkhornOT", "agg_ward", 24),
        ("GMM_Full_K24_SinkhornOT", "gmm_full", 24),
        ("GMM_Full_K30_SinkhornOT", "gmm_full", 30),
    ]

    results = []
    for name, mtype, k in specs:
        res = evaluate_candidate(
            name=name,
            model_type=mtype,
            k=k,
            x_full=x_full,
            x_tta=x_tta,
            tta_idx=tta_idx,
            phys_mat=phys_mat,
            raw_emb_eval=raw_emb_eval,
            eps=0.15,
            tau=0.60,
        )
        results.append(res)
        mt = res["metrics"]
        print(
            f"  [{name:25s}] subSil={mt['subcluster_sil_cos']:.4f} subARI={mt['subcluster_tta300_ari']:.4f} | "
            f"clsSil={mt['class_sil_cos']:.4f} clsDBI={mt['class_dbi']:.2f} clsARI={mt['tta300_class_ari']:.4f} | "
            f"diag={mt['phys_diag_mean']:.4f} top1={mt['phys_diag_top1_count']}/6 minM={mt['min_diag_margin']:.4f} | "
            f"min%={mt['min_cls_pct']:.1f}% eq%={mt['earthquake_pct']:.1f}%"
        )

    # 4. Deterministic objective selection:
    # Require top1 == 6/6, min_cls_pct >= 8%, tta300_class_ari >= 0.80, then maximize
    # physical diagonal coherence + class silhouette + TTA stability.
    def selection_score(r: dict) -> float:
        m = r["metrics"]
        if m["phys_diag_top1_count"] < 6 or m["min_cls_pct"] < 8.0 or m["tta300_class_ari"] < 0.80:
            return -999.0 + m["phys_diag_mean"]
        return (
            2.0 * m["phys_diag_mean"]
            + 1.0 * m["class_sil_cos"]
            + 0.25 * m["tta300_class_ari"]
            + 0.5 * m["min_diag_margin"]
        )

    best = max(results, key=selection_score)
    bm = best["metrics"]
    print(f"\n[SELECTED] {best['name']} (score={selection_score(best):.4f})")
    print(f"  Class distribution %: {bm['class_pcts']}")
    print(f"  6x6 Physical Signature Matrix (rows=predicted, cols=phys_index):")
    print(pd.DataFrame(bm["phys_6x6"]).round(3))

    # 5. Save deliverables
    sub_out = pd.DataFrame({
        "Id": ids,
        "Phenomenon": [CLASSES[i] for i in best["y_pred"]],
    })
    sub_path = SUB_DIR / "branch_a_dinov2.csv"
    sub_out.to_csv(sub_path, index=False)

    probs_path = DATA_DIR / "branch_a_probs.npy"
    np.save(probs_path, best["probs"].astype(np.float32))

    artifact = {
        "branch": "branch_a_dinov2",
        "seed": SEED,
        "classes": CLASSES,
        "selected_name": best["name"],
        "model_type": best["model_type"],
        "k": best["k"],
        "pca_dim": pca_dim,
        "pot_weight": pot_weight,
        "stable_patch_ot_cols": STABLE_PATCH_OT_COLS,
        "pca_emb": pca_emb,
        "scaler_pot": scaler_pot,
        "cluster_model": best["model"],
        "p_c_given_k": best["p_ck"],
        "affinity_kc": best["affinity_kc"],
        "sinkhorn_eps": 0.15,
        "sinkhorn_tau": 0.60,
    }
    model_path = MODEL_DIR / "branch_a_dinov2.joblib"
    joblib.dump(artifact, model_path)

    summary = {
        "branch": "Branch A (DINOv2-Large + Patch-OT)",
        "seed": SEED,
        "n_samples": 3180,
        "n_tta": int(len(tta_idx)),
        "feature_config": {
            "embedding_source": "dinov2_vitl14_pre_cls + dinov2_vitl14_post_cls",
            "representation": "L2([post_norm - pre_norm, post_norm, pre_norm]) -> PCA64 -> L2 + 0.30 * L2(clip(Std(stable_PatchOT), -4, 4)) -> L2",
            "pca_dim": pca_dim,
            "pca_explained_variance": round(float(pca_emb.explained_variance_ratio_.sum()), 4),
            "pot_weight": pot_weight,
            "stable_patch_ot_cols": STABLE_PATCH_OT_COLS,
            "total_feature_dim": int(x_full.shape[1]),
        },
        "selected_model": bm,
        "candidate_comparison": [r["metrics"] for r in results],
        "artifacts": {
            "submission_csv": str(sub_path),
            "probs_npy": str(probs_path),
            "model_joblib": str(model_path),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    summary_path = DATA_DIR / "branch_a_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] Saved submission={sub_path}, probs={probs_path}, model={model_path}, summary={summary_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
