#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Branch C: Swin-Large Hierarchical ViT + Graph/Spectral Clustering.
100% Zero-Label Unsupervised Disaster Change Classification (SEED = 42).

Exclusive Inputs:
  - sample_submission.csv
  - swin_large_pre.npy, swin_large_post.npy (3180, 1536)
  - tta300_indices.npy, swin_large_tta300_pre.npy, swin_large_tta300_post.npy (300, 1536)
  - physics_v2.parquet (3180, 100)

Methodology:
  1. Alignment-invariant Swin-Large change representation:
     - Global mean-centering + L2 normalization of pre & post Swin-Large embeddings.
     - Shared PCA (48 components) fitted on stacked [pre_c, post_c], followed by L2 norm.
     - Cloud-nuisance orthogonalization via Ridge regression predicting cloud_frac from Zp/Zq
       (purely Swin-parameterized so TTA-300 / test inference requires only Swin embeddings).
     - Orthogonal change residual Zorth = norm(Zq - <Zq, Zp> Zp) concatenated with
       pre-disaster scene context 0.65 * Zp, then L2-normalized (X in R^{3180 x 96}).
  2. Multi-approach clustering benchmark across K in {6, 18, 24, 30}:
     - kNN-Graph Nystrom Spectral Clustering (cosine-exponential affinity, D^-1/2 W D^-1/2)
     - Agglomerative Clustering (Ward on L2-normed X, and Cosine-Average)
     - Gaussian Mixture Model (diag covariance)
     Evaluated via Cosine Silhouette, DBI, Cluster & Class TTA-300 Stability ARI.
  3. Deterministic Physics-Grounded Cluster-to-Class Alignment:
     - Hungarian (for K=6) and Sinkhorn Optimal Transport (for K=18, 24, 30) mapping
       clusters to CLASSES using cloud-masked physics_v2 domain signatures.
  4. Calibrated soft probability matrix (3180, 6) float32 in alphabetical CLASSES order.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

SEED = 42
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]

DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB_DIR = DATA_DIR / "embeddings_v1"
SUB_PATH = DATA_DIR / "submissions" / "branch_c_swin.csv"
PROBS_PATH = DATA_DIR / "branch_c_probs.npy"
MODEL_PATH = DATA_DIR / "models" / "branch_c_swin.joblib"
SUMMARY_PATH = DATA_DIR / "branch_c_summary.json"
SAMPLE_SUB_PATH = DATA_DIR / "raw_task2" / "sample_submission.csv"
PHYSICS_PATH = DATA_DIR / "physics_v2.parquet"

TASK2_SRC = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
TASK2_TESTS = Path("/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
sys.path.insert(0, str(TASK2_SRC))
sys.path.insert(0, str(TASK2_TESTS))

from audit_metrics import audit_prediction, compute_independent_physical_scores  # noqa: E402
from verify_submission import verify_submission  # noqa: E402


class SwinChangeFeaturizer:
    """Alignment-invariant & cloud-deconfounded Swin-Large change representation."""

    def __init__(self, n_components: int = 48, w_pre: float = 0.65, ridge_alpha: float = 50.0, seed: int = SEED):
        self.n_components = n_components
        self.w_pre = w_pre
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.mu_: np.ndarray | None = None
        self.pca_: PCA | None = None
        self.w_cloud_pre_: np.ndarray | None = None
        self.w_cloud_post_: np.ndarray | None = None

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / (np.linalg.norm(v) + 1e-12)

    @staticmethod
    def _project_out(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
        return normalize(Z - (Z @ w)[:, None] * w[None, :])

    def fit(self, pre: np.ndarray, post: np.ndarray, pre_cloud: np.ndarray, post_cloud: np.ndarray) -> "SwinChangeFeaturizer":
        pre64 = pre.astype(np.float64)
        post64 = post.astype(np.float64)
        self.mu_ = np.vstack([pre64, post64]).mean(axis=0)
        pre_c = normalize(pre64 - self.mu_)
        post_c = normalize(post64 - self.mu_)

        self.pca_ = PCA(n_components=self.n_components, random_state=self.seed)
        self.pca_.fit(np.vstack([pre_c, post_c]))

        Zp = normalize(self.pca_.transform(pre_c))
        Zq = normalize(self.pca_.transform(post_c))

        reg_p = Ridge(alpha=self.ridge_alpha).fit(Zp, pre_cloud)
        reg_q = Ridge(alpha=self.ridge_alpha).fit(Zq, post_cloud)
        self.w_cloud_pre_ = self._unit(reg_p.coef_)
        self.w_cloud_post_ = self._unit(reg_q.coef_)
        return self

    def transform(self, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
        pre_c = normalize(pre.astype(np.float64) - self.mu_)
        post_c = normalize(post.astype(np.float64) - self.mu_)
        Zp = self._project_out(normalize(self.pca_.transform(pre_c)), self.w_cloud_pre_)
        Zq = self._project_out(normalize(self.pca_.transform(post_c)), self.w_cloud_post_)
        Zorth = normalize(Zq - (Zq * Zp).sum(axis=1, keepdims=True) * Zp)
        return normalize(np.hstack([self.w_pre * Zp, 1.0 * Zorth]))


class NystromSpectralClusterer:
    """Cosine-kNN Graph Spectral Clustering with Nystrom out-of-sample projection."""

    def __init__(self, n_clusters: int = 30, n_neighbors: int = 25, gamma: float = 8.0, temp_clust: float = 22.0, seed: int = SEED):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.gamma = gamma
        self.temp_clust = temp_clust
        self.seed = seed

    def fit(self, X: np.ndarray) -> "NystromSpectralClusterer":
        n = len(X)
        self.nn_ = NearestNeighbors(n_neighbors=self.n_neighbors + 1, metric="cosine").fit(X)
        dists, neigh = self.nn_.kneighbors(X)
        dists, neigh = dists[:, 1:], neigh[:, 1:]
        sims = np.exp(-self.gamma * dists)

        W = csr_matrix(
            (sims.ravel(), (np.repeat(np.arange(n), self.n_neighbors), neigh.ravel())),
            shape=(n, n),
        )
        W = 0.5 * (W + W.T)
        deg = np.asarray(W.sum(axis=1)).ravel()
        self.d_inv_sqrt_ = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        D_mat = csr_matrix((self.d_inv_sqrt_, (np.arange(n), np.arange(n))), shape=(n, n))
        evals, evecs = eigsh(D_mat @ W @ D_mat, k=self.n_clusters, which="LA")
        order = np.argsort(evals)[::-1]
        self.evals_ = evals[order]
        self.U_ = evecs[:, order]
        self.U_norm_ = normalize(self.U_)

        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=30, random_state=self.seed).fit(self.U_norm_)
        self.labels_ = self.kmeans_.labels_
        self.centroids_norm_ = normalize(self.kmeans_.cluster_centers_)
        return self

    def embed_oos(self, X_new: np.ndarray) -> np.ndarray:
        dists, neigh = self.nn_.kneighbors(X_new, n_neighbors=self.n_neighbors)
        sims = np.exp(-self.gamma * dists)
        m = len(X_new)
        n = len(self.U_)
        W_t = csr_matrix((sims.ravel(), (np.repeat(np.arange(m), self.n_neighbors), neigh.ravel())), shape=(m, n))
        tdeg = np.asarray(W_t.sum(axis=1)).ravel()
        td_inv_sqrt = 1.0 / np.sqrt(np.maximum(tdeg, 1e-12))
        U_t = (td_inv_sqrt[:, None] * (W_t @ (self.d_inv_sqrt_[:, None] * self.U_))) / np.maximum(self.evals_[None, :], 1e-6)
        return normalize(U_t)

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        return self.kmeans_.predict(self.embed_oos(X_new))

    def predict_proba_train(self) -> np.ndarray:
        logits = self.temp_clust * (self.U_norm_ @ self.centroids_norm_.T)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

    def predict_proba(self, X_new: np.ndarray) -> np.ndarray:
        U_t = self.embed_oos(X_new)
        logits = self.temp_clust * (U_t @ self.centroids_norm_.T)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)


def build_alignment_physics_matrix(phys_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Construct deterministic 6-class physical signature matrix (3180, 6) in CLASSES order.
    Uses audit_metrics base physical indices plus structural rubble vs localized blast
    discriminators from physics_v2.parquet (ortho_coherence, hf_energy, edge, L_std, red_excess).
    """
    ps_audit = compute_independent_physical_scores(phys_df)
    P_audit = ps_audit[[f"phys_{c}" for c in CLASSES]].values.copy()

    def z(col: str) -> np.ndarray:
        v = phys_df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    P_align = P_audit.copy()
    # Earthquake: widespread rubble -> high pre_high_tex_frac, isotropic collapse (delta_ortho_coherence < 0), +hf_energy, +edge
    P_align[:, 0] = (
        0.70 * P_audit[:, 0]
        + 0.35 * z("pre_high_tex_frac")
        - 0.35 * z("delta_ortho_coherence")
        + 0.30 * z("delta_hf_energy")
        + 0.25 * z("delta_edge_mean")
    )
    # Explosion: localized blast in structured industrial/port scene -> +pre_ortho_coherence, +delta_L_std, +red_excess, -hf_energy
    P_align[:, 1] = (
        0.70 * P_audit[:, 1]
        + 0.35 * z("pre_ortho_coherence")
        + 0.30 * z("delta_L_std")
        + 0.25 * z("post_red_excess_p99")
        - 0.25 * z("delta_hf_energy")
    )
    return P_align, ps_audit


def sinkhorn_ot(cost: np.ndarray, a: np.ndarray, b: np.ndarray, reg: float = 0.035, n_iter: int = 300) -> np.ndarray:
    """Entropically regularized Optimal Transport plan T (K, 6) with row marginal a, col marginal b."""
    K_mat = np.exp(-(cost - cost.min()) / reg)
    u = np.ones_like(a)
    for _ in range(n_iter):
        v = b / (K_mat.T @ u + 1e-12)
        u = a / (K_mat @ v + 1e-12)
    return u[:, None] * K_mat * v[None, :]


def align_clusters_to_classes(
    y_clust: np.ndarray,
    P_align: np.ndarray,
    K: int,
    reg: float = 0.035,
    soft_reg: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic Hungarian (K=6) or Sinkhorn OT (K>6) cluster-to-class alignment.
    Returns:
      cmap: (K,) int hard mapping cluster -> class index [0..5]
      A_soft: (K, 6) float cluster-to-class transition probability matrix
      C_phys: (K, 6) cluster-mean physical signature matrix
    """
    C_phys = np.array([P_align[y_clust == k].mean(axis=0) if (y_clust == k).any() else np.zeros(6) for k in range(K)])
    if K == 6:
        r, c = linear_sum_assignment(-C_phys)
        cmap = np.zeros(6, dtype=int)
        for ri, ci in zip(r, c):
            cmap[ri] = ci
        logits = C_phys / soft_reg
        logits -= logits.max(axis=1, keepdims=True)
        soft_rows = np.exp(logits)
        soft_rows /= soft_rows.sum(axis=1, keepdims=True)
        one_hot = np.eye(6)[cmap]
        A_soft = 0.85 * one_hot + 0.15 * soft_rows
    else:
        a = np.array([(y_clust == k).mean() for k in range(K)], dtype=np.float64)
        # Prior informed by official Earthquake ~20-24% clue and balanced minority protection
        b = np.array([0.22, 0.13, 0.16, 0.17, 0.16, 0.16], dtype=np.float64)
        T = sinkhorn_ot(-C_phys, a, b, reg=reg, n_iter=300)
        cmap = T.argmax(axis=1)

        T_soft = sinkhorn_ot(-C_phys, a, b, reg=soft_reg, n_iter=300)
        row_soft = T_soft / np.maximum(T_soft.sum(axis=1, keepdims=True), 1e-12)
        one_hot = np.eye(6)[cmap]
        A_soft = 0.82 * one_hot + 0.18 * row_soft

    return cmap, A_soft, C_phys


def knn_predict_oos(X_train: np.ndarray, labels_train: np.ndarray, X_new: np.ndarray, k: int = 15) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X_train)
    _, neigh = nn.kneighbors(X_new)
    return np.array([np.bincount(labels_train[n], minlength=int(labels_train.max() + 1)).argmax() for n in neigh])


def evaluate_candidate(
    method_name: str,
    K: int,
    X: np.ndarray,
    tX: np.ndarray,
    idx_tta: np.ndarray,
    y_clust: np.ndarray,
    t_clust: np.ndarray,
    P_align: np.ndarray,
    P_audit: np.ndarray,
) -> dict:
    cmap, _, _ = align_clusters_to_classes(y_clust, P_align, K)
    y_cls = cmap[y_clust]
    t_cls = cmap[t_clust]

    sil_clust = float(silhouette_score(X, y_clust, metric="cosine"))
    dbi_clust = float(davies_bouldin_score(X, y_clust))
    sil_cls = float(silhouette_score(X, y_cls, metric="cosine"))
    dbi_cls = float(davies_bouldin_score(X, y_cls))
    ari_clust = float(adjusted_rand_score(y_clust[idx_tta], t_clust))
    ari_cls = float(adjusted_rand_score(y_cls[idx_tta], t_cls))

    mat = np.array([P_audit[y_cls == i].mean(axis=0) if (y_cls == i).any() else np.zeros(6) for i in range(6)])
    diag_mean = float(np.diag(mat).mean())
    top1_count = int(sum((mat[i] > mat[i, i]).sum() == 0 for i in range(6)))
    pcts = {CLASSES[i]: round(float((y_cls == i).mean() * 100.0), 2) for i in range(6)}

    return {
        "method": method_name,
        "K": K,
        "sil_clust_cos": round(sil_clust, 4),
        "dbi_clust": round(dbi_clust, 4),
        "sil_cls_cos": round(sil_cls, 4),
        "dbi_cls": round(dbi_cls, 4),
        "tta300_ari_clust": round(ari_clust, 4),
        "tta300_ari_cls": round(ari_cls, 4),
        "phys_diag_mean": round(diag_mean, 4),
        "phys_diag_top1_count": top1_count,
        "min_cls_pct": round(min(pcts.values()), 2),
        "class_pcts": pcts,
    }


def main():
    np.random.seed(SEED)
    for p in [SUB_PATH.parent, MODEL_PATH.parent]:
        p.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(SAMPLE_SUB_PATH)
    phys_df = pd.read_parquet(PHYSICS_PATH)
    assert (ref["Id"].astype(str).values == phys_df["Id"].astype(str).values).all(), "ID order mismatch!"

    pre = np.load(EMB_DIR / "swin_large_pre.npy")
    post = np.load(EMB_DIR / "swin_large_post.npy")
    idx_tta = np.load(EMB_DIR / "tta300_indices.npy")
    t_pre = np.load(EMB_DIR / "swin_large_tta300_pre.npy")
    t_post = np.load(EMB_DIR / "swin_large_tta300_post.npy")

    # 1. Engineer alignment-invariant Swin-Large change representation
    featurizer = SwinChangeFeaturizer(n_components=48, w_pre=0.65, ridge_alpha=50.0, seed=SEED)
    featurizer.fit(pre, post, phys_df["pre_cloud_frac"].values, phys_df["post_cloud_frac"].values)
    X = featurizer.transform(pre, post)
    tX = featurizer.transform(t_pre, t_post)

    P_align, ps_audit = build_alignment_physics_matrix(phys_df)
    P_audit = ps_audit[[f"phys_{c}" for c in CLASSES]].values

    # 2. Benchmark 4 clustering families across K in {6, 18, 24, 30}
    benchmark_rows = []
    fitted_spectral_30 = None
    for K in [6, 18, 24, 30]:
        # (A) kNN-Graph Nystrom Spectral Clustering
        spec = NystromSpectralClusterer(n_clusters=K, n_neighbors=25, gamma=8.0, temp_clust=22.0, seed=SEED).fit(X)
        y_spec = spec.labels_
        t_spec = spec.predict(tX)
        benchmark_rows.append(evaluate_candidate("Spectral_kNN_Nystrom", K, X, tX, idx_tta, y_spec, t_spec, P_align, P_audit))
        if K == 30:
            fitted_spectral_30 = spec

        # (B) Agglomerative Ward (on L2-normed X -> Euclidean^2 proportional to cosine distance)
        y_ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)
        t_ward = knn_predict_oos(X, y_ward, tX, k=15)
        benchmark_rows.append(evaluate_candidate("Agglomerative_Ward", K, X, tX, idx_tta, y_ward, t_ward, P_align, P_audit))

        # (C) Agglomerative Cosine Average
        y_cos = AgglomerativeClustering(n_clusters=K, metric="cosine", linkage="average").fit_predict(X)
        t_cos = knn_predict_oos(X, y_cos, tX, k=15)
        benchmark_rows.append(evaluate_candidate("Agglomerative_CosineAvg", K, X, tX, idx_tta, y_cos, t_cos, P_align, P_audit))

        # (D) Gaussian Mixture Model (diagonal covariance)
        gmm = GaussianMixture(n_components=K, covariance_type="diag", n_init=5, max_iter=300, random_state=SEED).fit(X)
        y_gmm = gmm.predict(X)
        t_gmm = gmm.predict(tX)
        benchmark_rows.append(evaluate_candidate("GMM_Diag", K, X, tX, idx_tta, y_gmm, t_gmm, P_align, P_audit))

    bench_df = pd.DataFrame(benchmark_rows)
    print("\n=== Branch C Clustering Benchmark (Swin-Large PCA48-Orth + Decloud) ===")
    print(bench_df[["method", "K", "sil_clust_cos", "dbi_clust", "tta300_ari_clust", "tta300_ari_cls", "phys_diag_mean", "phys_diag_top1_count", "min_cls_pct"]].to_string(index=False))

    # 3. Final Model: Nystrom Spectral Over-Clustering (K=30) + Sinkhorn OT Physics Alignment
    K_final = 30
    y_clust_final = fitted_spectral_30.labels_
    t_clust_final = fitted_spectral_30.predict(tX)
    cmap, A_soft, C_phys = align_clusters_to_classes(y_clust_final, P_align, K_final)

    p_clust = fitted_spectral_30.predict_proba_train()  # (3180, 30)
    probs = (p_clust @ A_soft).astype(np.float32)       # (3180, 6) in CLASSES order
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Hard label aligned with OT cluster assignment (verify argmax agreement with probs)
    y_cls_hard = cmap[y_clust_final]
    y_cls_prob = probs.argmax(axis=1)
    prob_hard_agree = float((y_cls_hard == y_cls_prob).mean())

    # Use probs.argmax so submission & probs are 100% consistent
    final_preds = [CLASSES[i] for i in y_cls_prob]
    sub_df = pd.DataFrame({"Id": ref["Id"].astype(str), "Phenomenon": final_preds})
    sub_df.to_csv(SUB_PATH, index=False)
    np.save(PROBS_PATH, probs)

    # Save fitted pipeline artifact using pure numpy/sklearn primitives (portable across any script)
    artifact = {
        "seed": SEED,
        "classes": CLASSES,
        "featurizer_params": {
            "n_components": featurizer.n_components,
            "w_pre": featurizer.w_pre,
            "ridge_alpha": featurizer.ridge_alpha,
            "mu": featurizer.mu_,
            "pca": featurizer.pca_,
            "w_cloud_pre": featurizer.w_cloud_pre_,
            "w_cloud_post": featurizer.w_cloud_post_,
        },
        "clusterer_params": {
            "n_clusters": fitted_spectral_30.n_clusters,
            "n_neighbors": fitted_spectral_30.n_neighbors,
            "gamma": fitted_spectral_30.gamma,
            "temp_clust": fitted_spectral_30.temp_clust,
            "nn": fitted_spectral_30.nn_,
            "d_inv_sqrt": fitted_spectral_30.d_inv_sqrt_,
            "evals": fitted_spectral_30.evals_,
            "U": fitted_spectral_30.U_,
            "kmeans": fitted_spectral_30.kmeans_,
            "centroids_norm": fitted_spectral_30.centroids_norm_,
        },
        "K": K_final,
        "cluster_to_class_map": cmap,
        "cluster_to_class_soft": A_soft,
        "cluster_physics_means": C_phys,
    }
    joblib.dump(artifact, MODEL_PATH)

    # 4. Run Hard Verification Gate & Coordinator Audit Suite
    ver_res = verify_submission(SUB_PATH)
    audit_res = audit_prediction(SUB_PATH, {"Swin_Change_Rep": X, "Swin_Post_Raw": normalize(post.astype(np.float64))}, ps_audit)

    # Final TTA-300 Stability ARI on exact final predictions
    t_p_clust = fitted_spectral_30.predict_proba(tX)
    t_probs = t_p_clust @ A_soft
    t_cls_prob = t_probs.argmax(axis=1)

    final_metrics = {
        "selected_method": "NystromSpectral_K30_SinkhornOT",
        "K": K_final,
        "prob_argmax_vs_hard_ot_agreement": round(prob_hard_agree, 4),
        "sil_clust_cos": round(float(silhouette_score(X, y_clust_final, metric="cosine")), 4),
        "dbi_clust": round(float(davies_bouldin_score(X, y_clust_final)), 4),
        "sil_cls_cos": round(float(silhouette_score(X, y_cls_prob, metric="cosine")), 4),
        "dbi_cls": round(float(davies_bouldin_score(X, y_cls_prob)), 4),
        "tta300_ari_clust": round(float(adjusted_rand_score(y_clust_final[idx_tta], t_clust_final)), 4),
        "tta300_ari_cls": round(float(adjusted_rand_score(y_cls_prob[idx_tta], t_cls_prob)), 4),
        "mean_max_prob": round(float(probs.max(axis=1).mean()), 4),
        "submission_md5": ver_res["md5"],
        "class_pcts": audit_res["pcts"],
        "min_cls_pct": audit_res["min_cls_pct"],
        "entropy_norm": audit_res["entropy_norm"],
        "audit_phys_diag_mean": audit_res["phys_diag_mean"],
        "audit_phys_diag_top1_count": audit_res["phys_diag_top1_count"],
        "audit_phys_diag_ranks": audit_res["phys_diag_ranks"],
        "audit_phys_matrix": audit_res["phys_matrix"],
        "audit_geometry": audit_res["geometry"],
        "alignment_details": {
            "ot_method": "Sinkhorn_OT",
            "ot_reg": 0.035,
            "ot_soft_reg": 0.14,
            "target_marginal": [0.22, 0.13, 0.16, 0.17, 0.16, 0.16],
            "cluster_counts_per_class": {CLASSES[c]: int((cmap == c).sum()) for c in range(6)},
            "cluster_to_class_map": {int(k): CLASSES[int(cmap[k])] for k in range(K_final)},
        },
        "benchmark_comparison": benchmark_rows,
    }

    with open(SUMMARY_PATH, "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\n[DONE] Branch C Summary saved to {SUMMARY_PATH}")
    print(f"       Selected: {final_metrics['selected_method']} | MD5={final_metrics['submission_md5']}")
    print(f"       Cluster Geom: Sil_cos={final_metrics['sil_clust_cos']}, DBI={final_metrics['dbi_clust']}, TTA-ARI={final_metrics['tta300_ari_clust']}")
    print(f"       Class Geom:   Sil_cos={final_metrics['sil_cls_cos']}, DBI={final_metrics['dbi_cls']}, TTA-ARI={final_metrics['tta300_ari_cls']}")
    print(f"       Prob/Hard agree={prob_hard_agree:.4f}, MeanMaxProb={final_metrics['mean_max_prob']}")
    print(f"       Audit Phys:   diag_mean={final_metrics['audit_phys_diag_mean']}, top1={final_metrics['audit_phys_diag_top1_count']}/6, ranks={final_metrics['audit_phys_diag_ranks']}")


if __name__ == "__main__":
    main()
