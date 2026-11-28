#!/usr/bin/env python3
"""
EXP-09 — Multi-View Similarity Network Fusion (SNF) across 5 Pure-Vision Views:
  View 1: DINOv3-SAT (512px, 493M satellite SSL)
  View 2: DINOv2-Reg4 (518px, artifact-free dense SSL)
  View 3: Swin-Large (384px, hierarchical shifted-window ViT)
  View 4: ConvNeXt-Large (384px, pure CNN)
  View 5: Change-Attended Impact (DINOv3-SAT + DINOv2-Reg4 top-20% Patch-OT impact, biome-debiased)

Iterative cross-diffusion (SNF) reinforces edges agreed upon by all 5 independent views
while suppressing view-specific confounders (lighting, clouds, orientation).
Evaluated strictly on HELD-OUT TTA-300 (zero leakage), Silhouette, Cluster Cohesion,
and Physical Alignment.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from exp05_five_backbone_parity import compute_physical_scores_v2, sinkhorn_knopp, CLASSES

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB2 = DATA / "embeddings_v2"
EMB3 = DATA / "embeddings_v3"
EMB4 = DATA / "embeddings_v4"
SUB_DIR = DATA / "submissions"
MOD_DIR = DATA / "models"


def build_view_matrices(X: np.ndarray, k_local: int = 20, gamma: float = 8.0):
    """Build full transition matrix P (dense, 3180x3180) and sparse kNN local kernel S."""
    # Cosine similarity matrix
    sim = np.clip(X @ X.T, -1.0, 1.0)
    dist = 1.0 - sim
    W = np.exp(-gamma * dist).astype(np.float32)
    np.fill_diagonal(W, 0.0)
    # Full normalized status matrix P
    row_sum = W.sum(axis=1, keepdims=True) + 1e-12
    P = 0.5 * (W / row_sum)
    np.fill_diagonal(P, 0.5)

    # Sparse kNN local affinity S (only top-k neighbors per row)
    N = len(X)
    S = np.zeros_like(W)
    top_idx = np.argpartition(W, -k_local, axis=1)[:, -k_local:]
    rows = np.repeat(np.arange(N), k_local)
    cols = top_idx.ravel()
    S[rows, cols] = W[rows, cols]
    S = S / (S.sum(axis=1, keepdims=True) + 1e-12)
    return P, S


def run_snf(views: list[np.ndarray], k_local: int = 20, gamma: float = 8.0, n_iter: int = 8) -> np.ndarray:
    """Similarity Network Fusion (Wang et al., Nature Methods 2014)."""
    M = len(views)
    Ps, Ss = [], []
    for X in views:
        P, S = build_view_matrices(X, k_local=k_local, gamma=gamma)
        Ps.append(P)
        Ss.append(S)

    for _ in range(n_iter):
        new_Ps = []
        for m in range(M):
            avg_other = sum(Ps[j] for j in range(M) if j != m) / (M - 1)
            P_next = Ss[m] @ avg_other @ Ss[m].T
            # Symmetrize & re-normalize
            P_next = 0.5 * (P_next + P_next.T)
            rs = P_next.sum(axis=1, keepdims=True) + 1e-12
            P_next = P_next / rs
            new_Ps.append(P_next.astype(np.float32))
        Ps = new_Ps

    W_fused = sum(Ps) / M
    W_fused = 0.5 * (W_fused + W_fused.T)
    np.fill_diagonal(W_fused, 0.0)
    return W_fused


def spectral_from_affinity(W: np.ndarray, K: int, k_keep: int = 25):
    """Sparsify fused affinity to top-k_keep per row and extract top-K normalized spectral eigenvectors."""
    N = W.shape[0]
    top_idx = np.argpartition(W, -k_keep, axis=1)[:, -k_keep:]
    rows = np.repeat(np.arange(N), k_keep)
    cols = top_idx.ravel()
    vals = W[rows, cols]
    Ws = csr_matrix((vals, (rows, cols)), shape=(N, N))
    Ws = 0.5 * (Ws + Ws.T)
    deg = np.asarray(Ws.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))
    Sn = D_inv @ Ws @ D_inv

    evals, evecs = eigsh(Sn, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))
    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    return lab, U, evals, evecs, inv_sd, km


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    tta_idx = np.load(EMB1 / "tta300_indices.npy")

    def prep_pair(pf, qf, tpf, tqf, n_c=48, wp=0.6):
        p = normalize(np.load(pf).astype(np.float32))
        q = normalize(np.load(qf).astype(np.float32))
        tp = normalize(np.load(tpf).astype(np.float32))
        tq = normalize(np.load(tqf).astype(np.float32))
        pca = PCA(n_components=n_c, random_state=SEED).fit(np.vstack([p, q]))
        X = normalize(np.hstack([normalize(pca.transform(q)), wp * normalize(pca.transform(p))]))
        Xt = normalize(np.hstack([normalize(pca.transform(tq)), wp * normalize(pca.transform(tp))]))
        return X, Xt, pca

    X_sat, Xt_sat, _ = prep_pair(EMB4 / "sat_pre_cls.npy", EMB4 / "sat_post_cls.npy",
                                 EMB4 / "sat_tta300_pre_cls.npy", EMB4 / "sat_tta300_post_cls.npy")
    X_reg, Xt_reg, _ = prep_pair(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_post_cls.npy",
                                 EMB2 / "dinov2_reg4_vitl14_tta300_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_tta300_post_cls.npy")
    X_swin, Xt_swin, _ = prep_pair(EMB1 / "swin_large_pre.npy", EMB1 / "swin_large_post.npy",
                                   EMB1 / "swin_large_tta300_pre.npy", EMB1 / "swin_large_tta300_post.npy")
    X_conv, Xt_conv, _ = prep_pair(EMB1 / "convnext_large_pre_s4.npy", EMB1 / "convnext_large_post_s4.npy",
                                   EMB1 / "convnext_large_tta300_pre_s4.npy", EMB1 / "convnext_large_tta300_post_s4.npy")

    # View 5: Combined Change-Attended Impact (DINOv3-SAT + DINOv2-Reg4)
    si = normalize(np.load(EMB4 / "sat_impact_top20.npy").astype(np.float32))
    tsi = normalize(np.load(EMB4 / "sat_tta300_impact_top20.npy").astype(np.float32))
    ri = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32))
    tri = normalize(np.load(EMB3 / "v3_tta300_impact_top20.npy").astype(np.float32))
    p_si = PCA(n_components=32, random_state=SEED).fit(si)
    p_ri = PCA(n_components=32, random_state=SEED).fit(ri)
    X_imp = normalize(np.hstack([normalize(p_si.transform(si)), normalize(p_ri.transform(ri))]))
    Xt_imp = normalize(np.hstack([normalize(p_si.transform(tsi)), normalize(p_ri.transform(tri))]))

    views = [X_sat, X_reg, X_swin, X_conv, X_imp]
    views_t = [Xt_sat, Xt_reg, Xt_swin, Xt_conv, Xt_imp]
    X_concat = normalize(np.hstack([1.2 * X_sat, 1.2 * X_reg, 0.9 * X_swin, 0.8 * X_conv, 0.8 * X_imp]))
    Xt_concat = normalize(np.hstack([1.2 * Xt_sat, 1.2 * Xt_reg, 0.9 * Xt_swin, 0.8 * Xt_conv, 0.8 * Xt_imp]))

    print("[INFO] Running 5-View Similarity Network Fusion (SNF, 8 iterations)...")
    W_snf = run_snf(views, k_local=20, gamma=8.0, n_iter=8)

    # Check eigenvalue spectrum of SNF graph
    _, _, evals30, _, _, _ = spectral_from_affinity(W_snf, K=30, k_keep=25)
    gaps = -np.diff(evals30)
    print("Top-10 SNF eigengap positions:", [int(i + 1) for i in np.argsort(gaps)[::-1][:10]])
    print(f"SNF evals[0..11]: {np.round(evals30[:12], 4)}")
    print(f"SNF evals[12..25]: {np.round(evals30[12:26], 4)}")

    # Evaluate K=12, 20, 24 on SNF graph using out-of-sample kNN transfer for HELD-OUT TTA-300
    nn_concat = NearestNeighbors(n_neighbors=15, metric="cosine").fit(X_concat)
    d_t, i_t = nn_concat.kneighbors(Xt_concat)
    w_t = np.exp(-8.0 * d_t)
    w_t /= (w_t.sum(axis=1, keepdims=True) + 1e-12)

    # Compare vs EXP-08 CCA24 labels
    exp08_lab = pd.read_parquet(DATA / "exp08_cca24_clusters.parquet")["cluster"].values

    for K in [12, 20, 24]:
        lab, U, _, _, _, _ = spectral_from_affinity(W_snf, K=K, k_keep=25)
        # Held-out TTA-300 cluster prediction via kNN in joint multi-view space
        U_tta = normalize(np.einsum("ij,ijk->ik", w_t, U[i_t]))
        cent_u = np.array([normalize(U[lab == k].mean(axis=0, keepdims=True))[0] for k in range(K)])
        lab_t = (U_tta @ cent_u.T).argmax(axis=1)

        tta_ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
        tta_acc = float((lab[tta_idx] == lab_t).mean() * 100)
        sil_u = float(silhouette_score(U, lab, metric="cosine"))
        sil_cat = float(silhouette_score(X_concat, lab, metric="cosine"))
        sil_sat = float(silhouette_score(X_sat, lab, metric="cosine"))
        sil_reg = float(silhouette_score(X_reg, lab, metric="cosine"))

        # Cluster cohesion in X_concat (min, median, max)
        cohs = []
        for k in range(K):
            sub = X_concat[lab == k]
            c = normalize(sub.mean(axis=0, keepdims=True))
            cohs.append(float((sub @ c.T).mean()))
        ari_vs_08 = float(adjusted_rand_score(lab, exp08_lab))

        print(f"  SNF K={K:2d} | Sil(U)={sil_u:.4f} | Sil(Concat)={sil_cat:+.4f} (SAT={sil_sat:+.4f}, Reg4={sil_reg:+.4f}) | "
              f"HeldOut TTA-ARI={tta_ari:.4f} ({tta_acc:.1f}%) | Coh min/med/max={min(cohs):.3f}/{np.median(cohs):.3f}/{max(cohs):.3f} | vs EXP08 ARI={ari_vs_08:.3f}")

    # Also build EXP-09 automated balanced-prior candidate on SNF K=12 using V2+Reg4 physics (which gave 0.30322)
    phys_v2 = pd.read_parquet(DATA / "physics_v2.parquet")
    reg4_v2 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    ps_v2 = compute_physical_scores_v2(phys_v2, reg4_v2)
    phys_mat = ps_v2[[f"phys_{c}" for c in CLASSES]].values.astype(np.float64)

    lab12, U12, _, _, _, _ = spectral_from_affinity(W_snf, K=12, k_keep=25)
    cent12 = np.array([normalize(U12[lab12 == k].mean(axis=0, keepdims=True))[0] for k in range(12)])
    sim12 = U12 @ cent12.T
    soft12 = np.exp(16.0 * (sim12 - sim12.max(axis=1, keepdims=True)))
    soft12 /= soft12.sum(axis=1, keepdims=True)

    C12 = np.zeros((12, 6))
    r12 = np.zeros(12)
    for k in range(12):
        m = lab12 == k
        r12[k] = max(m.mean(), 1e-6)
        C12[k] = phys_mat[m].mean(axis=0)
    r12 /= r12.sum()
    C12_std = (C12 - C12.mean(axis=0, keepdims=True)) / (C12.std(axis=0, keepdims=True) + 1e-8)
    prior_bal = np.array([0.22, 0.11, 0.16, 0.18, 0.18, 0.15], dtype=np.float64)
    P_ot = sinkhorn_knopp(-C12_std, r12, prior_bal, reg=0.06)
    Pck = P_ot / (P_ot.sum(axis=1, keepdims=True) + 1e-12)
    probs = (soft12 @ Pck).astype(np.float32)
    y6 = probs.argmax(axis=1)

    out_csv = SUB_DIR / "exp09_snf5view_k12_balanced.csv"
    pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y6]}).to_csv(out_csv, index=False)
    md5_h = hashlib.md5(out_csv.read_bytes()).hexdigest()
    y_exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values
    agr_05 = float((np.array([CLASSES[i] for i in y6]) == y_exp05).mean() * 100)
    pcts = {CLASSES[i]: round(float((y6 == i).mean() * 100), 2) for i in range(6)}
    print(f"\n[EXP-09 SNF-5View K=12 Balanced] Saved {out_csv.name} | MD5={md5_h} | vs EXP05 Exact={agr_05:.1f}%")
    print(f"  Class %: {pcts}")

    # Save SNF K=24 frozen clusters too for comparison
    lab24, U24, _, _, _, _ = spectral_from_affinity(W_snf, K=24, k_keep=25)
    pd.DataFrame({"Id": ref["Id"], "cluster": lab24}).to_parquet(DATA / "exp09_snf24_clusters.parquet", index=False)


if __name__ == "__main__":
    main()
