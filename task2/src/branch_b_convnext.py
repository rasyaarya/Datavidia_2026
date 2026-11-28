#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Branch B: ConvNeXt-Large Multi-Stage + Cloud-Masked Physics.

100% Zero-Label, Pure-Vision + Signal-Processing Pipeline (SEED = 42):
  - Exclusive Inputs:
      * ConvNeXt-Large Stage-3 (3180, 768) pre/post mid-level texture embeddings
      * ConvNeXt-Large Stage-4 (3180, 1536) pre/post global semantic embeddings
      * ConvNeXt-Large TTA-300 Stage-4 subset (300, 1536) for invariance audit
      * Cloud-masked physical/spectral/texture features physics_v2.parquet (3180, 100)
  - Strictly NO DINOv2, NO Swin, NO external labels, NO VLM/CLIP/SAM, NO manual labeling.

Key Engineering Design:
  1. Stage-3 Anisotropy Removal: ConvNeXt Stage-3 contains two extreme-magnitude
     channels (mean ~2200.66 and ~600.12 vs median ~1.21) that make raw pre/post
     cosine similarity ~0.998. Per-channel StandardScaler across [pre; post] before
     L2-normalization restores true mid-level texture sensitivity (median cos ~0.365).
  2. Alignment-Invariant Change Transitions: Because pre/post images are not
     pixel-aligned, each stage is represented by L2-normalized [1.3*(q-p), 0.9*q, 0.6*p]
     projected via PCA, with mild variance whitening (alpha=0.50) on Stage-4 to
     suppress orientation-sensitive top components.
  3. Cloud-Masked Physics Fusion: 96 surface/spectral/texture/Wasserstein-1 features
     (excluding raw cloud_frac nuisance columns) transformed via QuantileTransformer
     (normal output) + PCA + L2-norm, fused with Stage-4 and Stage-3 blocks.
  4. Multi-Method Clustering Benchmark: Compares Spherical KMeans, GMM (diag),
     Spectral Clustering (kNN cosine), and Agglomerative (Ward) at K=6 (Hungarian
     1-to-1 bijection) vs over-clustering K in {18, 24, 30} (Physics-Grounded Sinkhorn
     Optimal Transport).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer, StandardScaler, normalize

SEED = 42
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]

DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB_DIR = DATA_DIR / "embeddings_v1"
SAMPLE_SUB_PATH = DATA_DIR / "raw_task2" / "sample_submission.csv"
PHYSICS_PATH = DATA_DIR / "physics_v2.parquet"

OUT_SUB_PATH = DATA_DIR / "submissions" / "branch_b_convnext.csv"
OUT_PROBS_PATH = DATA_DIR / "branch_b_probs.npy"
OUT_MODEL_PATH = DATA_DIR / "models" / "branch_b_convnext.joblib"
OUT_SUMMARY_PATH = DATA_DIR / "branch_b_summary.json"


@dataclass
class BranchBConfig:
    seed: int = SEED
    s3_pca_dim: int = 48
    s4_pca_dim: int = 64
    s4_whiten_alpha: float = 0.50
    phys_pca_dim: int = 24
    joint_pca_dim: int = 48
    w_s4: float = 1.00
    w_s3: float = 0.65
    w_phys: float = 0.78
    sinkhorn_reg: float = 0.06
    sinkhorn_iters: int = 250
    soft_tau: float = 0.07
    # Informed by official all-Earthquake ~0.06 Macro F1 clue (~20-24% Earthquake)
    # and unweighted Macro F1 anti-collapse regularization.
    class_prior: tuple[float, ...] = (0.22, 0.11, 0.17, 0.18, 0.18, 0.14)


class BranchBFeatureExtractor:
    """Alignment-invariant ConvNeXt Stage-3/4 + cloud-masked physics transformer."""

    def __init__(self, cfg: BranchBConfig):
        self.cfg = cfg
        self.sc3 = StandardScaler()
        self.sc4 = StandardScaler()
        self.pca3 = PCA(n_components=cfg.s3_pca_dim, random_state=cfg.seed)
        self.pca4 = PCA(n_components=cfg.s4_pca_dim, random_state=cfg.seed)
        self.s4_scale_: np.ndarray | None = None
        self.phys_cols_: list[str] = []
        self.qt_phys = QuantileTransformer(
            n_quantiles=500, output_distribution="normal", random_state=cfg.seed
        )
        self.pca_phys = PCA(n_components=cfg.phys_pca_dim, random_state=cfg.seed)
        self.pca_joint = PCA(n_components=cfg.joint_pca_dim, random_state=cfg.seed)

    @staticmethod
    def _transition_block(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Build change-weighted alignment-invariant transition vector."""
        return np.hstack(
            [1.3 * normalize(q - p), 0.9 * q, 0.6 * p]
        ).astype(np.float32)

    def fit_transform(
        self,
        pre_s3: np.ndarray,
        post_s3: np.ndarray,
        pre_s4: np.ndarray,
        post_s4: np.ndarray,
        phys_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fit scalers/PCAs and return (X_joint, X_conv_only, p4_norm, q4_norm)."""
        self.sc3.fit(np.vstack([pre_s3, post_s3]))
        p3 = normalize(self.sc3.transform(pre_s3))
        q3 = normalize(self.sc3.transform(post_s3))
        z3 = normalize(self.pca3.fit_transform(self._transition_block(p3, q3)))

        self.sc4.fit(np.vstack([pre_s4, post_s4]))
        p4 = normalize(self.sc4.transform(pre_s4))
        q4 = normalize(self.sc4.transform(post_s4))
        s4_proj = self.pca4.fit_transform(self._transition_block(p4, q4))
        self.s4_scale_ = np.power(
            self.pca4.explained_variance_ + 1e-6, 0.5 * self.cfg.s4_whiten_alpha
        ).astype(np.float32)
        z4 = normalize(s4_proj / self.s4_scale_)

        self.phys_cols_ = [
            c for c in phys_df.columns if c != "Id" and "cloud_frac" not in c
        ]
        xp_raw = phys_df[self.phys_cols_].values.astype(np.float32)
        xp_norm = self.qt_phys.fit_transform(xp_raw)
        zp = normalize(self.pca_phys.fit_transform(xp_norm))

        x_conv = normalize(np.hstack([z4, self.cfg.w_s3 * z3])).astype(np.float32)
        x_raw_joint = np.hstack(
            [self.cfg.w_s4 * z4, self.cfg.w_s3 * z3, self.cfg.w_phys * zp]
        )
        x_joint = normalize(self.pca_joint.fit_transform(x_raw_joint)).astype(np.float32)
        return x_joint, x_conv, p4, q4

    def transform_with_tta_s4(
        self,
        tta_pre_s4: np.ndarray,
        tta_post_s4: np.ndarray,
        pre_s3_sub: np.ndarray,
        post_s3_sub: np.ndarray,
        phys_sub_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform subset substituting TTA Stage-4 embeddings for invariance audit."""
        p3 = normalize(self.sc3.transform(pre_s3_sub))
        q3 = normalize(self.sc3.transform(post_s3_sub))
        z3 = normalize(self.pca3.transform(self._transition_block(p3, q3)))

        tp4 = normalize(self.sc4.transform(tta_pre_s4))
        tq4 = normalize(self.sc4.transform(tta_post_s4))
        assert self.s4_scale_ is not None
        tz4 = normalize(
            self.pca4.transform(self._transition_block(tp4, tq4)) / self.s4_scale_
        )

        xp_raw = phys_sub_df[self.phys_cols_].values.astype(np.float32)
        zp = normalize(self.pca_phys.transform(self.qt_phys.transform(xp_raw)))

        x_conv_tta = normalize(np.hstack([tz4, self.cfg.w_s3 * z3])).astype(np.float32)
        x_raw_joint = np.hstack(
            [self.cfg.w_s4 * tz4, self.cfg.w_s3 * z3, self.cfg.w_phys * zp]
        )
        x_joint_tta = normalize(self.pca_joint.transform(x_raw_joint)).astype(
            np.float32
        )
        return x_joint_tta, x_conv_tta

    def transform_s4_only(
        self, pre_s4: np.ndarray, post_s4: np.ndarray
    ) -> np.ndarray:
        """Transform pure Stage-4 embeddings for standalone Stage-4 TTA audit."""
        p4 = normalize(self.sc4.transform(pre_s4))
        q4 = normalize(self.sc4.transform(post_s4))
        assert self.s4_scale_ is not None
        return normalize(
            self.pca4.transform(self._transition_block(p4, q4)) / self.s4_scale_
        ).astype(np.float32)


class BranchBPipeline:
    """Fitted Branch B model artifact combining feature extractor, centroids, and OT mapping."""

    def __init__(
        self,
        cfg: BranchBConfig,
        extractor: BranchBFeatureExtractor,
        centroids: np.ndarray,
        sinkhorn_plan: np.ndarray,
        hard_mapping: np.ndarray,
        method_name: str,
        n_clusters: int,
    ):
        self.cfg = cfg
        self.extractor = extractor
        self.centroids = centroids.astype(np.float32)
        self.sinkhorn_plan = sinkhorn_plan.astype(np.float64)
        self.hard_mapping = hard_mapping.astype(np.int64)
        self.method_name = method_name
        self.n_clusters = n_clusters
        self.classes = list(CLASSES)

    def predict_proba_from_features(self, x_joint: np.ndarray) -> np.ndarray:
        """Compute calibrated (N, 6) float32 probabilities in CLASSES order."""
        logits = (x_joint @ self.centroids.T) / self.cfg.soft_tau
        logits = logits - logits.max(axis=1, keepdims=True)
        q_cluster = np.exp(logits)
        q_cluster /= q_cluster.sum(axis=1, keepdims=True)
        p_cond = self.sinkhorn_plan / (
            self.sinkhorn_plan.sum(axis=1, keepdims=True) + 1e-12
        )
        probs = (q_cluster @ p_cond).astype(np.float32)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def predict_from_features(self, x_joint: np.ndarray) -> np.ndarray:
        return self.predict_proba_from_features(x_joint).argmax(axis=1)

    def to_portable_dict(self) -> dict[str, Any]:
        """Serialize pipeline using only standard sklearn/numpy types for cross-script loading."""
        return {
            "branch": "branch_b_convnext",
            "method_name": self.method_name,
            "n_clusters": self.n_clusters,
            "classes": list(self.classes),
            "config": asdict(self.cfg),
            "centroids": self.centroids,
            "sinkhorn_plan": self.sinkhorn_plan,
            "hard_mapping": self.hard_mapping,
            "transformers": {
                "sc3": self.extractor.sc3,
                "sc4": self.extractor.sc4,
                "pca3": self.extractor.pca3,
                "pca4": self.extractor.pca4,
                "s4_scale": self.extractor.s4_scale_,
                "phys_cols": self.extractor.phys_cols_,
                "qt_phys": self.extractor.qt_phys,
                "pca_phys": self.extractor.pca_phys,
                "pca_joint": self.extractor.pca_joint,
            },
        }


def load_branch_b_pipeline(model_path: str | Path = OUT_MODEL_PATH) -> BranchBPipeline:
    """Reconstruct BranchBPipeline from a portable joblib dictionary."""
    bundle = joblib.load(model_path)
    cfg = BranchBConfig(**bundle["config"])
    ext = BranchBFeatureExtractor(cfg)
    tr = bundle["transformers"]
    ext.sc3 = tr["sc3"]
    ext.sc4 = tr["sc4"]
    ext.pca3 = tr["pca3"]
    ext.pca4 = tr["pca4"]
    ext.s4_scale_ = tr["s4_scale"]
    ext.phys_cols_ = tr["phys_cols"]
    ext.qt_phys = tr["qt_phys"]
    ext.pca_phys = tr["pca_phys"]
    ext.pca_joint = tr["pca_joint"]
    return BranchBPipeline(
        cfg=cfg,
        extractor=ext,
        centroids=bundle["centroids"],
        sinkhorn_plan=bundle["sinkhorn_plan"],
        hard_mapping=bundle["hard_mapping"],
        method_name=bundle["method_name"],
        n_clusters=bundle["n_clusters"],
    )


def compute_branch_b_physics_scores(
    phys_df: pd.DataFrame, p4_norm: np.ndarray, q4_norm: np.ndarray
) -> np.ndarray:
    """
    Deterministic, physics-grounded 6-class affinity matrix S (N, 6) in CLASSES order:
      ['Earthquake', 'Explosion', 'Fire', 'Hurricane', 'Tsunami', 'Volcano']
    Uses exclusively cloud-masked physics_v2 features + ConvNeXt Stage-4 cosine shift.
    """

    def z(col: str) -> np.ndarray:
        v = phys_df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    w1_mean = (z("w1_r") + z("w1_g") + z("w1_b")) / 3.0
    s4_cos_shift = 1.0 - (p4_norm * q4_norm).sum(axis=1).astype(np.float64)
    s4_shift_z = (s4_cos_shift - s4_cos_shift.mean()) / (s4_cos_shift.std() + 1e-8)

    s_mat = np.zeros((len(phys_df), 6), dtype=np.float64)
    # 0: Earthquake — widespread urban structural rubble, loss of orthogonal building edges
    s_mat[:, 0] = (
        1.2 * z("pre_edge_mean")
        + 1.0 * z("pre_high_tex_frac")
        + 0.8 * z("post_high_tex_frac")
        - 0.8 * z("delta_ortho_coherence")
        + 0.6 * z("post_hf_energy")
        + 0.5 * w1_mean
        - 0.8 * z("pre_exg_mean")
        - 0.8 * z("pre_water_frac")
        - 0.5 * z("delta_char_frac")
    ) / 7.0

    # 1: Explosion — localized blast in built-up/industrial scene, lower global shift, edge std spike
    s_mat[:, 1] = (
        1.0 * z("pre_edge_mean")
        + 0.6 * z("pre_ortho_coherence")
        + 0.7 * z("post_red_excess_p99")
        + 0.6 * z("delta_edge_std")
        - 0.6 * s4_shift_z
        - 0.5 * w1_mean
        - 0.8 * z("pre_water_frac")
        - 0.6 * z("pre_veg_frac")
    ) / 5.4

    # 2: Fire — sharp vegetation loss + dark char increase + luminance drop, non-water
    s_mat[:, 2] = (
        -1.0 * z("delta_exg_mean")
        - 1.0 * z("delta_veg_frac")
        + 1.3 * z("delta_char_frac")
        + 0.8 * z("post_char_frac")
        - 1.0 * z("delta_L_mean")
        - 0.8 * z("pre_water_frac")
        - 0.8 * z("post_water_frac")
    ) / 6.7

    # 3: Hurricane — vegetated baseline + widespread foliage loss + moisture/cloud/mud, non-char/ash
    s_mat[:, 3] = (
        1.2 * z("pre_exg_mean")
        + 1.0 * z("pre_veg_frac")
        - 0.8 * z("delta_exg_mean")
        + 0.6 * z("post_cloud_frac")
        + 0.7 * z("delta_mud_water_frac")
        - 0.8 * z("delta_char_frac")
        - 0.8 * z("delta_ash_frac")
    ) / 5.9

    # 4: Tsunami — coastal water & border water presence + coastline edge + inundation
    s_mat[:, 4] = (
        1.2 * z("pre_water_frac")
        + 1.2 * z("pre_border_water_frac")
        + 1.0 * z("post_water_frac")
        + 0.8 * z("pre_coast_edge_frac")
        + 0.8 * z("delta_water_frac")
        + 0.5 * z("delta_mud_water_frac")
    ) / 5.5

    # 5: Volcano — desaturated grey ash blanket + veg burial + red/lava tail - black char
    s_mat[:, 5] = (
        1.2 * z("delta_ash_frac")
        + 0.7 * z("post_ash_frac")
        - 1.2 * z("delta_chroma_mean")
        - 0.8 * z("delta_sat_mean")
        - 0.6 * z("delta_exg_mean")
        + 0.9 * z("post_lava_frac")
        + 0.5 * z("post_red_excess_p99")
        - 0.6 * z("delta_char_frac")
    ) / 6.5
    return s_mat


def sinkhorn_optimal_transport(
    score_mat: np.ndarray,
    cluster_weights: np.ndarray,
    class_prior: np.ndarray,
    reg: float = 0.06,
    n_iters: int = 250,
) -> np.ndarray:
    """Entropic Optimal Transport mapping K clusters -> 6 classes."""
    k_mat = np.exp((score_mat - score_mat.max()) / reg)
    u = np.ones(score_mat.shape[0], dtype=np.float64) / score_mat.shape[0]
    v = np.ones(score_mat.shape[1], dtype=np.float64) / score_mat.shape[1]
    for _ in range(n_iters):
        u = cluster_weights / (k_mat @ v + 1e-12)
        v = class_prior / (k_mat.T @ u + 1e-12)
    return (u[:, None] * k_mat) * v[None, :]


def align_clusters_to_classes(
    labels: np.ndarray,
    s_mat: np.ndarray,
    class_prior: np.ndarray,
    reg: float,
    n_iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministic Hungarian (K=6) or Sinkhorn OT (K>6) mapping with
    anti-collapse guarantee (ensures every class receives >= 1 cluster).
    """
    k_count = int(labels.max() + 1)
    c_mat = np.zeros((k_count, 6), dtype=np.float64)
    sizes = np.zeros(k_count, dtype=np.float64)
    for k in range(k_count):
        mask = labels == k
        sizes[k] = float(mask.mean())
        c_mat[k] = s_mat[mask].mean(axis=0) if mask.any() else 0.0

    if k_count == 6:
        r_ind, c_ind = linear_sum_assignment(-c_mat)
        hard_map = np.zeros(6, dtype=np.int64)
        p_plan = np.zeros((6, 6), dtype=np.float64)
        for r, c in zip(r_ind, c_ind):
            hard_map[r] = c
            p_plan[r, c] = sizes[r]
        return hard_map, p_plan

    p_plan = sinkhorn_optimal_transport(c_mat, sizes, class_prior, reg=reg, n_iters=n_iters)
    hard_map = p_plan.argmax(axis=1).astype(np.int64)

    # Anti-collapse deterministic repair if any class received 0 clusters
    counts = np.bincount(hard_map, minlength=6)
    for missing_c in np.where(counts == 0)[0]:
        donors = [k for k in range(k_count) if counts[hard_map[k]] > 1]
        if donors:
            best_k = max(donors, key=lambda k: p_plan[k, missing_c] / (p_plan[k].max() + 1e-12))
            counts[hard_map[best_k]] -= 1
            hard_map[best_k] = missing_c
            counts[missing_c] += 1
            p_plan[best_k, missing_c] = max(p_plan[best_k, missing_c], p_plan[best_k].max() * 1.05)

    return hard_map, p_plan


def evaluate_predictions(
    name: str,
    x_joint: np.ndarray,
    x_conv: np.ndarray,
    raw_labels: np.ndarray,
    raw_labels_tta: np.ndarray,
    y_cls: np.ndarray,
    y_cls_tta: np.ndarray,
    tta_idx: np.ndarray,
    s_mat: np.ndarray,
    audit_phys_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute geometry, TTA-300 stability ARI, class distribution, and 6x6 physics alignment."""
    sil_raw = float(silhouette_score(x_joint, raw_labels, metric="cosine"))
    dbi_raw = float(davies_bouldin_score(x_joint, raw_labels))
    ari_raw = float(adjusted_rand_score(raw_labels[tta_idx], raw_labels_tta))

    sil_joint = float(silhouette_score(x_joint, y_cls, metric="cosine"))
    sil_conv = float(silhouette_score(x_conv, y_cls, metric="cosine"))
    dbi_joint = float(davies_bouldin_score(x_joint, y_cls))
    dbi_conv = float(davies_bouldin_score(x_conv, y_cls))
    tta_ari = float(adjusted_rand_score(y_cls[tta_idx], y_cls_tta))

    counts = np.bincount(y_cls, minlength=6)
    pcts = {CLASSES[c]: round(float(counts[c] / len(y_cls) * 100.0), 2) for c in range(6)}
    probs_emp = counts / len(y_cls)
    entropy_norm = float(-(probs_emp * np.log(probs_emp + 1e-12)).sum() / np.log(6))

    mat_s = np.zeros((6, 6), dtype=np.float64)
    mat_a = np.zeros((6, 6), dtype=np.float64)
    for i, cname in enumerate(CLASSES):
        m = y_cls == i
        if m.any():
            mat_s[i] = s_mat[m].mean(axis=0)
            for j, pc in enumerate(CLASSES):
                mat_a[i, j] = float(audit_phys_df.loc[m, f"phys_{pc}"].mean())

    s_top1 = int(sum((mat_s[i] > mat_s[i, i]).sum() == 0 for i in range(6)))
    a_top1 = int(sum((mat_a[i] > mat_a[i, i]).sum() == 0 for i in range(6)))

    return {
        "name": name,
        "sil_raw": round(sil_raw, 4),
        "dbi_raw": round(dbi_raw, 4),
        "ari_raw": round(ari_raw, 4),
        "sil_joint": round(sil_joint, 4),
        "sil_conv": round(sil_conv, 4),
        "dbi_joint": round(dbi_joint, 4),
        "dbi_conv": round(dbi_conv, 4),
        "tta300_ari": round(tta_ari, 4),
        "s_diag_top1": s_top1,
        "s_diag_mean": round(float(np.diag(mat_s).mean()), 4),
        "audit_phys_diag_top1": a_top1,
        "audit_phys_diag_mean": round(float(np.diag(mat_a).mean()), 4),
        "eq_pct": pcts["Earthquake"],
        "min_cls_pct": round(min(pcts.values()), 2),
        "entropy_norm": round(entropy_norm, 4),
        "class_pcts": pcts,
        "s_matrix_6x6": pd.DataFrame(mat_s, index=CLASSES, columns=CLASSES).round(3).to_dict(),
    }


def run_clustering_benchmark(
    cfg: BranchBConfig,
    x_joint: np.ndarray,
    x_conv: np.ndarray,
    x_joint_tta: np.ndarray,
    tta_idx: np.ndarray,
    s_mat: np.ndarray,
    audit_phys_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run and compare SphericalKMeans, GMM_diag, Spectral_kNN, Agglomerative_Ward."""
    prior = np.array(cfg.class_prior, dtype=np.float64)
    prior /= prior.sum()

    results: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {}

    for k_val in [6, 18, 24, 30]:
        # 1. Spherical K-Means (Euclidean KMeans on L2-normalized hypersphere)
        km = KMeans(n_clusters=k_val, n_init=30, random_state=cfg.seed).fit(x_joint)
        cents_km = normalize(km.cluster_centers_)
        lbl_km = km.labels_
        lbl_km_tta = (x_joint_tta @ cents_km.T).argmax(axis=1)
        hmap_km, pplan_km = align_clusters_to_classes(
            lbl_km, s_mat, prior, cfg.sinkhorn_reg, cfg.sinkhorn_iters
        )

        # Hard mapping evaluation
        name_km_h = f"SphKMeans_K{k_val}_hard"
        res_km_h = evaluate_predictions(
            name_km_h,
            x_joint,
            x_conv,
            lbl_km,
            lbl_km_tta,
            hmap_km[lbl_km],
            hmap_km[lbl_km_tta],
            tta_idx,
            s_mat,
            audit_phys_df,
        )
        results.append(res_km_h)
        artifacts[name_km_h] = (cents_km, pplan_km, hmap_km, "SphericalKMeans", k_val)

        # Soft Sinkhorn posterior evaluation (used for calibrated probabilities when K > 6)
        if k_val > 6:
            pipe_tmp = BranchBPipeline(
                cfg, None, cents_km, pplan_km, hmap_km, "SphericalKMeans", k_val
            )
            probs_km = pipe_tmp.predict_proba_from_features(x_joint)
            probs_km_tta = pipe_tmp.predict_proba_from_features(x_joint_tta)
            name_km_s = f"SphKMeans_K{k_val}_soft"
            res_km_s = evaluate_predictions(
                name_km_s,
                x_joint,
                x_conv,
                lbl_km,
                lbl_km_tta,
                probs_km.argmax(axis=1),
                probs_km_tta.argmax(axis=1),
                tta_idx,
                s_mat,
                audit_phys_df,
            )
            results.append(res_km_s)
            artifacts[name_km_s] = (cents_km, pplan_km, hmap_km, "SphericalKMeans", k_val)

        # 2. Gaussian Mixture Model (diagonal covariance)
        gmm = GaussianMixture(
            n_components=k_val,
            covariance_type="diag",
            reg_covar=1e-4,
            n_init=8,
            random_state=cfg.seed,
        ).fit(x_joint)
        lbl_gmm = gmm.predict(x_joint)
        lbl_gmm_tta = gmm.predict(x_joint_tta)
        cents_gmm = normalize(gmm.means_)
        hmap_gmm, pplan_gmm = align_clusters_to_classes(
            lbl_gmm, s_mat, prior, cfg.sinkhorn_reg, cfg.sinkhorn_iters
        )
        name_gmm = f"GMM_diag_K{k_val}"
        results.append(
            evaluate_predictions(
                name_gmm,
                x_joint,
                x_conv,
                lbl_gmm,
                lbl_gmm_tta,
                hmap_gmm[lbl_gmm],
                hmap_gmm[lbl_gmm_tta],
                tta_idx,
                s_mat,
                audit_phys_df,
            )
        )
        artifacts[name_gmm] = (cents_gmm, pplan_gmm, hmap_gmm, "GMM_diag", k_val)

        # 3. Spectral Clustering (kNN affinity) + nearest cosine centroid out-of-sample TTA
        sp = SpectralClustering(
            n_clusters=k_val,
            affinity="nearest_neighbors",
            n_neighbors=25,
            assign_labels="kmeans",
            random_state=cfg.seed,
        ).fit(x_joint)
        lbl_sp = sp.labels_
        cents_sp = normalize(
            np.vstack([x_joint[lbl_sp == k].mean(axis=0) for k in range(k_val)])
        )
        lbl_sp_tta = (x_joint_tta @ cents_sp.T).argmax(axis=1)
        hmap_sp, pplan_sp = align_clusters_to_classes(
            lbl_sp, s_mat, prior, cfg.sinkhorn_reg, cfg.sinkhorn_iters
        )
        name_sp = f"Spectral_kNN_K{k_val}"
        results.append(
            evaluate_predictions(
                name_sp,
                x_joint,
                x_conv,
                lbl_sp,
                lbl_sp_tta,
                hmap_sp[lbl_sp],
                hmap_sp[lbl_sp_tta],
                tta_idx,
                s_mat,
                audit_phys_df,
            )
        )
        artifacts[name_sp] = (cents_sp, pplan_sp, hmap_sp, "Spectral_kNN", k_val)

        # 4. Agglomerative Ward Clustering + nearest cosine centroid out-of-sample TTA
        ag = AgglomerativeClustering(
            n_clusters=k_val, metric="euclidean", linkage="ward"
        ).fit(x_joint)
        lbl_ag = ag.labels_
        cents_ag = normalize(
            np.vstack([x_joint[lbl_ag == k].mean(axis=0) for k in range(k_val)])
        )
        lbl_ag_tta = (x_joint_tta @ cents_ag.T).argmax(axis=1)
        hmap_ag, pplan_ag = align_clusters_to_classes(
            lbl_ag, s_mat, prior, cfg.sinkhorn_reg, cfg.sinkhorn_iters
        )
        name_ag = f"Agglom_Ward_K{k_val}"
        results.append(
            evaluate_predictions(
                name_ag,
                x_joint,
                x_conv,
                lbl_ag,
                lbl_ag_tta,
                hmap_ag[lbl_ag],
                hmap_ag[lbl_ag_tta],
                tta_idx,
                s_mat,
                audit_phys_df,
            )
        )
        artifacts[name_ag] = (cents_ag, pplan_ag, hmap_ag, "Agglom_Ward", k_val)

    return results, artifacts


def main() -> None:
    t0 = time.time()
    np.random.seed(SEED)
    cfg = BranchBConfig()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audit_metrics import compute_independent_physical_scores

    # Load exclusive Branch B inputs (ConvNeXt-Large Stage-3/4 + physics_v2 + sample_submission)
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    phys_df = pd.read_parquet(PHYSICS_PATH)
    assert len(sample_sub) == 3180 and len(phys_df) == 3180
    assert (
        sample_sub["Id"].astype(str).values == phys_df["Id"].astype(str).values
    ).all(), "ID order mismatch between sample_submission.csv and physics_v2.parquet"

    pre_s3 = np.load(EMB_DIR / "convnext_large_pre_s3.npy").astype(np.float32)
    post_s3 = np.load(EMB_DIR / "convnext_large_post_s3.npy").astype(np.float32)
    pre_s4 = np.load(EMB_DIR / "convnext_large_pre_s4.npy").astype(np.float32)
    post_s4 = np.load(EMB_DIR / "convnext_large_post_s4.npy").astype(np.float32)

    tta_idx = np.load(EMB_DIR / "tta300_indices.npy")
    tta_pre_s4 = np.load(EMB_DIR / "convnext_large_tta300_pre_s4.npy").astype(np.float32)
    tta_post_s4 = np.load(EMB_DIR / "convnext_large_tta300_post_s4.npy").astype(np.float32)

    # Fit alignment-invariant ConvNeXt multi-stage + cloud-masked physics representation
    extractor = BranchBFeatureExtractor(cfg)
    x_joint, x_conv, p4_norm, q4_norm = extractor.fit_transform(
        pre_s3, post_s3, pre_s4, post_s4, phys_df
    )
    x_joint_tta, x_conv_tta = extractor.transform_with_tta_s4(
        tta_pre_s4,
        tta_post_s4,
        pre_s3[tta_idx],
        post_s3[tta_idx],
        phys_df.iloc[tta_idx],
    )

    # Standalone pure Stage-4 TTA-300 invariance audit (K=18 Spherical KMeans on s4 alone)
    z4_all = extractor.transform_s4_only(pre_s4, post_s4)
    z4_tta = extractor.transform_s4_only(tta_pre_s4, tta_post_s4)
    km_s4_only = KMeans(n_clusters=18, n_init=20, random_state=SEED).fit(z4_all)
    pure_s4_tta_ari = float(
        adjusted_rand_score(
            km_s4_only.labels_[tta_idx], km_s4_only.predict(z4_tta)
        )
    )

    s_mat = compute_branch_b_physics_scores(phys_df, p4_norm, q4_norm)
    audit_phys_df = compute_independent_physical_scores(phys_df, ot_df=None)

    # Run full clustering & OT comparison
    print("[INFO] Running Branch B clustering benchmark (4 methods x K={6,18,24,30})...")
    bench_results, artifacts = run_clustering_benchmark(
        cfg, x_joint, x_conv, x_joint_tta, tta_idx, s_mat, audit_phys_df
    )

    for r in bench_results:
        print(
            f"  {r['name']:22s} | raw_sil={r['sil_raw']:+.4f} 6cls(sil_j={r['sil_joint']:+.4f}, "
            f"sil_c={r['sil_conv']:+.4f}, dbi={r['dbi_joint']:.2f}, TTA_ARI={r['tta300_ari']:.3f}) | "
            f"S_top1={r['s_diag_top1']}/6 diag={r['s_diag_mean']:.3f} | "
            f"eq={r['eq_pct']:.1f}% min={r['min_cls_pct']:.1f}%"
        )

    # Deterministic selection among models passing all unsupervised gates:
    # 1) 6/6 diagonal dominance on Branch-B physics matrix
    # 2) Positive Cosine Silhouette in BOTH fused (sil_joint > 0) and pure ConvNeXt (sil_conv > 0)
    # 3) No minority collapse (min_cls_pct >= 5.0%) & Earthquake prior [16%, 28%]
    # 4) TTA-300 Stability ARI >= 0.80
    eligible = [
        r
        for r in bench_results
        if r["s_diag_top1"] == 6
        and r["sil_joint"] > 0.0
        and r["sil_conv"] > 0.0
        and r["min_cls_pct"] >= 5.0
        and 16.0 <= r["eq_pct"] <= 28.0
        and r["tta300_ari"] >= 0.80
        and r["name"].endswith("_soft")
    ]
    if not eligible:
        eligible = [
            r
            for r in bench_results
            if r["s_diag_top1"] == 6 and r["min_cls_pct"] >= 3.0
        ]

    # Rank eligible models by composite geometry + physics + TTA stability score
    def rank_key(r: dict[str, Any]) -> float:
        return (
            r["s_diag_mean"]
            + 2.5 * r["sil_joint"]
            + 2.0 * r["sil_conv"]
            + 0.25 * r["tta300_ari"]
        )

    selected = max(eligible, key=rank_key)
    sel_name = selected["name"]
    cents, pplan, hmap, method_name, k_val = artifacts[sel_name]
    print(f"\n[SELECTED] {sel_name} (score={rank_key(selected):.4f})")

    pipeline = BranchBPipeline(
        cfg=cfg,
        extractor=extractor,
        centroids=cents,
        sinkhorn_plan=pplan,
        hard_mapping=hmap,
        method_name=method_name,
        n_clusters=k_val,
    )

    probs = pipeline.predict_proba_from_features(x_joint)
    assert probs.shape == (3180, 6) and probs.dtype == np.float32
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    y_pred_idx = probs.argmax(axis=1)
    pred_labels = [CLASSES[i] for i in y_pred_idx]

    # Save artifacts
    OUT_SUB_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    sub_out = pd.DataFrame({"Id": sample_sub["Id"].astype(str), "Phenomenon": pred_labels})
    sub_out.to_csv(OUT_SUB_PATH, index=False)
    np.save(OUT_PROBS_PATH, probs)
    joblib.dump(pipeline.to_portable_dict(), OUT_MODEL_PATH, compress=3)

    summary = {
        "branch": "Branch B (ConvNeXt-Large Multi-Stage + Cloud-Masked Physics)",
        "seed": SEED,
        "classes": CLASSES,
        "selected_model": sel_name,
        "config": asdict(cfg),
        "metrics_selected": selected,
        "pure_s4_tta300_ari_k18": round(pure_s4_tta_ari, 4),
        "tta300_audit_note": (
            "Pipeline TTA-300 ARI substitutes convnext_large_tta300_{pre,post}_s4.npy "
            "into the fitted Stage-4 block while holding Stage-3 and physics_v2 fixed "
            "(TTA arrays exist only for Stage-4 in embeddings_v1). Standalone pure Stage-4 "
            "K=18 TTA-300 ARI is reported separately as pure_s4_tta300_ari_k18."
        ),
        "benchmark_comparison": [
            {k: v for k, v in r.items() if k != "s_matrix_6x6"} for r in bench_results
        ],
        "artifacts": {
            "submission_csv": str(OUT_SUB_PATH),
            "probs_npy": str(OUT_PROBS_PATH),
            "model_joblib": str(OUT_MODEL_PATH),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(OUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] Saved submission: {OUT_SUB_PATH}")
    print(f"[DONE] Saved probs:      {OUT_PROBS_PATH} shape={probs.shape} dtype={probs.dtype}")
    print(f"[DONE] Saved model:      {OUT_MODEL_PATH}")
    print(f"[DONE] Saved summary:    {OUT_SUMMARY_PATH} in {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
