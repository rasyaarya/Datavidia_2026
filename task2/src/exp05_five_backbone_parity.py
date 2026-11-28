#!/usr/bin/env python3
"""
EXP-05 — 5-Backbone Pure-Vision Multi-Cluster Parity & Confounder-Free Synthesis.
Datavidia 11.0 Task 2 (Zero-Label Unsupervised Disaster Change Classification).

100% COMPLIANT:
  - 5 Pure-Vision Pretrained Backbones (ZERO CLIP, ZERO VLM, ZERO SAM, ZERO text prompts, ZERO labels):
    1. vit_large_patch14_reg4_dinov2.lvd142m (518x518, 37x37=1369 patches + dispersion/smoothness)
    2. vit_large_patch14_dinov2.lvd142m (392x392)
    3. vit_large_patch16_224.mae (Pixel-reconstruction SSL)
    4. convnext_large.fb_in22k_ft_in1k_384 (Pure CNN)
    5. swin_large_patch4_window12_384.ms_in22k_ft_in1k (Hierarchical Shifted-Window ViT)
  - Confounder-free visual representation ([PRE, POST] concat, ZERO raw q-p noise, ZERO delta_L_mean in clustering).
  - Multi-Cluster Parity on the SAME 5-backbone representation: Spherical KMeans + GMM-Diag + Nystrom kNN-Spectral.
  - 100% HONEST Simultaneous 5-Backbone TTA-300 Stability Audit.
  - Deterministic SEED = 42, full model bundle saved for 100% byte-exact MD5 offline inference.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score

SEED = 42
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]
DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA_DIR / "embeddings_v1"
EMB2 = DATA_DIR / "embeddings_v2"
SUB_DIR = DATA_DIR / "submissions"
MOD_DIR = DATA_DIR / "models"


def verify_v2_manifest():
    manifest = json.loads((EMB2 / "extraction_v2_manifest.json").read_text())
    for fname, info in manifest["files"].items():
        p = EMB2 / fname
        assert p.exists(), f"Missing {fname}"
        h = hashlib.md5(p.read_bytes()).hexdigest()
        assert h == info["md5"], f"MD5 mismatch on {fname}"
        if fname.endswith(".npy"):
            assert np.isfinite(np.load(p)).all(), f"Non-finite in {fname}"
    idx1 = np.load(EMB1 / "tta300_indices.npy")
    idx2 = np.load(EMB2 / "tta300_indices.npy")
    assert (idx1 == idx2).all(), "TTA-300 indices mismatch between V1 and V2!"
    print(f"[PASS] All {len(manifest['files'])} V2 files verified 100% MD5 + finite + exact TTA-300 alignment!")


def compute_physical_scores_v2(phys_df: pd.DataFrame, reg4_df: pd.DataFrame) -> pd.DataFrame:
    """
    Upgraded 6-class physical signature indices using artifact-free 518px DINOv2-Reg4 37x37 patches:
      - Adds reg4_delta_patch_disp & reg4_delta_local_smooth to cleanly separate:
          * Volcano (uniform grey ash/pyroclastic blanket -> dispersion drops, local smoothness rises)
          * Earthquake (heterogeneous jagged urban rubble -> dispersion high, smoothness low)
          * Fire (scorched dark charred vegetation/land -> char rises, ExG drops, L* drops)
      - Uses sharper 37x37 reg4 radiality for Explosion vs Earthquake/Tsunami.
    """
    df = phys_df.merge(reg4_df, on="Id", how="left")

    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    out = pd.DataFrame({"Id": df["Id"]})
    # 1. Fire: veg drop + char darkening + L* drop - water - smooth ash
    out["phys_Fire"] = (
        -1.1 * z("delta_exg_mean") - 1.0 * z("delta_veg_frac")
        + 1.3 * z("delta_char_frac") - 1.0 * z("delta_L_mean")
        - 0.8 * z("pre_water_frac") - 0.8 * z("post_water_frac")
        - 0.5 * z("delta_ash_frac")
    ) / 6.5

    # 2. Tsunami: coastal water presence + border water + coastline edge + water/mud inundation
    out["phys_Tsunami"] = (
        1.3 * z("pre_water_frac") + 1.3 * z("pre_border_water_frac")
        + 1.1 * z("post_water_frac") + 0.9 * z("pre_coast_edge_frac")
        + 0.8 * z("delta_water_frac") + 0.5 * z("delta_mud_water_frac")
        + 0.4 * z("reg4_anom_border_ratio")
    ) / 6.3

    # 3. Volcano: desaturation/ash blanket + spatial homogenization (smoothness up, dispersion down) + lava/red - char
    out["phys_Volcano"] = (
        1.2 * z("delta_ash_frac") - 1.1 * z("delta_chroma_mean")
        - 0.8 * z("delta_sat_mean") - 0.6 * z("delta_exg_mean")
        + 0.9 * z("reg4_delta_local_smooth") - 0.9 * z("reg4_delta_patch_disp")
        + 0.8 * z("post_lava_frac") + 0.5 * z("post_red_excess_p99")
        - 0.7 * z("delta_char_frac")
    ) / 7.5

    # 4. Explosion: 37x37 artifact-free localized radial anomaly in built-up/non-water scene
    out["phys_Explosion"] = (
        1.3 * z("reg4_anom_core25_frac") + 1.2 * z("reg4_anom_peak_to_med")
        - 1.2 * z("reg4_anom_r_gyr") - 1.0 * z("reg4_anom_radial_corr")
        + 0.9 * z("reg4_anom_gini") - 0.9 * z("reg4_anom_top10_spread")
        + 0.5 * z("pre_edge_mean") - 0.8 * z("pre_border_water_frac")
    ) / 7.8

    # 5. Earthquake: widespread urban structural damage + high rubble dispersion (non-radial, dry)
    out["phys_Earthquake"] = (
        1.2 * z("pre_edge_mean") + 0.8 * z("pre_high_tex_frac")
        + 0.8 * z("reg4_anom_mean") + 0.8 * z("reg4_anom_r_gyr")
        + 0.7 * z("reg4_post_patch_disp") - 0.6 * z("reg4_post_local_smooth")
        - 0.8 * z("reg4_anom_core25_frac") - 0.7 * z("pre_exg_mean")
        - 0.8 * z("pre_water_frac") - 0.5 * z("delta_char_frac")
    ) / 7.7

    # 6. Hurricane: high pre-vegetation + widespread foliage loss + moisture/cloud/flood - char - ash
    out["phys_Hurricane"] = (
        1.2 * z("pre_exg_mean") + 1.0 * z("pre_veg_frac")
        - 0.9 * z("delta_exg_mean") + 0.6 * z("post_cloud_frac")
        + 0.6 * z("delta_mud_water_frac") + 0.5 * z("reg4_anom_r_gyr")
        - 0.8 * z("delta_char_frac") - 0.8 * z("delta_ash_frac")
    ) / 6.4

    return out


def sinkhorn_knopp(cost_matrix: np.ndarray, r: np.ndarray, c: np.ndarray, reg: float = 0.06, n_iter: int = 300) -> np.ndarray:
    K = np.maximum(np.exp(-cost_matrix / reg), 1e-300)
    u = np.ones(len(r), dtype=np.float64)
    for _ in range(n_iter):
        v = c / (K.T @ u + 1e-300)
        u = r / (K @ v + 1e-300)
    return (u[:, None] * K) * v[None, :]


def map_clusters_hungarian(labels: np.ndarray, phys_mat: np.ndarray):
    C = np.zeros((6, 6), dtype=np.float64)
    for k in range(6):
        m = labels == k
        C[k] = phys_mat[m].mean(axis=0) if m.sum() > 0 else -10.0
    r_ind, c_ind = linear_sum_assignment(-C)
    k_to_cls = {int(r): int(c) for r, c in zip(r_ind, c_ind)}
    y_cls = np.array([k_to_cls[int(k)] for k in labels], dtype=np.int64)
    return y_cls, k_to_cls


def map_clusters_sinkhorn(labels: np.ndarray, soft_k: np.ndarray, phys_mat: np.ndarray,
                          class_prior: np.ndarray, reg: float = 0.06):
    K = soft_k.shape[1]
    C = np.zeros((K, 6), dtype=np.float64)
    r = np.zeros(K, dtype=np.float64)
    for k in range(K):
        m = labels == k
        r[k] = max(m.mean(), 1e-6)
        C[k] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
    r /= r.sum()
    C_std = (C - C.mean(axis=0, keepdims=True)) / (C.std(axis=0, keepdims=True) + 1e-8)
    P = sinkhorn_knopp(-C_std, r, class_prior, reg=reg)
    P_ck = P / (P.sum(axis=1, keepdims=True) + 1e-12)
    probs = soft_k @ P_ck
    probs /= (probs.sum(axis=1, keepdims=True) + 1e-12)
    return probs.argmax(axis=1), probs.astype(np.float32), P_ck


def knn_graph_refine(X: np.ndarray, probs: np.ndarray, n_neighbors: int = 20, alpha: float = 0.40, n_steps: int = 5) -> np.ndarray:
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


def fit_nystrom_spectral(X: np.ndarray, X_tta: np.ndarray, K: int = 12, n_neighbors: int = 25, gamma: float = 8.0):
    """Symmetric normalized kNN spectral embedding with exact Nystrom OOS projection for TTA-300."""
    N = len(X)
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = np.repeat(np.arange(N), n_neighbors)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = csr_matrix((inv_sqrt_d, (np.arange(N), np.arange(N))), shape=(N, N))
    S = D_inv @ W @ D_inv

    evals, evecs = eigsh(S, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))

    # Nystrom projection for TTA-300
    d_t, i_t = nn.kneighbors(X_tta, n_neighbors=n_neighbors)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12
    U_tta_raw = np.zeros((len(X_tta), K), dtype=np.float64)
    for m in range(len(X_tta)):
        nb = i_t[m]
        weights = w_t[m] * inv_sqrt_d[nb] / np.sqrt(deg_t[m, 0])
        U_tta_raw[m] = (weights[:, None] * evecs[nb]).sum(axis=0) / np.maximum(evals, 1e-6)
    U_tta = normalize(U_tta_raw.astype(np.float32))

    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    cent = normalize(km.cluster_centers_)
    sim = U @ cent.T
    soft = np.exp(16.0 * (sim - sim.max(axis=1, keepdims=True)))
    soft /= soft.sum(axis=1, keepdims=True)

    sim_t = U_tta @ cent.T
    soft_t = np.exp(16.0 * (sim_t - sim_t.max(axis=1, keepdims=True)))
    soft_t /= soft_t.sum(axis=1, keepdims=True)
    return lab, soft, soft_t, {"km": km, "cent": cent, "evals": evals, "evecs": evecs, "inv_sqrt_d": inv_sqrt_d}


def build_5backbone_representation():
    """
    Build clean confounder-free 5-backbone [PRE, POST] representation + exact TTA-300 transform.
    """
    tta_idx = np.load(EMB1 / "tta300_indices.npy")
    specs = [
        ("reg4", EMB2 / "dinov2_reg4_vitl14_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_post_cls.npy",
                 EMB2 / "dinov2_reg4_vitl14_tta300_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_tta300_post_cls.npy", 32, 1.35, 0.80),
        ("dino", EMB1 / "dinov2_vitl14_pre_cls.npy", EMB1 / "dinov2_vitl14_post_cls.npy",
                 EMB1 / "dinov2_vitl14_tta300_pre_cls.npy", EMB1 / "dinov2_vitl14_tta300_post_cls.npy", 32, 1.10, 0.65),
        ("mae",  EMB2 / "mae_vitl16_pre.npy", EMB2 / "mae_vitl16_post.npy",
                 EMB2 / "mae_vitl16_tta300_pre.npy", EMB2 / "mae_vitl16_tta300_post.npy", 32, 0.85, 0.50),
        ("conv", EMB1 / "convnext_large_pre_s4.npy", EMB1 / "convnext_large_post_s4.npy",
                 EMB1 / "convnext_large_tta300_pre_s4.npy", EMB1 / "convnext_large_tta300_post_s4.npy", 32, 0.85, 0.50),
        ("swin", EMB1 / "swin_large_pre.npy", EMB1 / "swin_large_post.npy",
                 EMB1 / "swin_large_tta300_pre.npy", EMB1 / "swin_large_tta300_post.npy", 32, 0.95, 0.60),
    ]

    pcas = {}
    blocks, blocks_tta = [], []
    raw_spaces = {}
    for tag, pf, qf, tpf, tqf, n_comp, wq, wp in specs:
        p = normalize(np.load(pf).astype(np.float32))
        q = normalize(np.load(qf).astype(np.float32))
        tp = normalize(np.load(tpf).astype(np.float32))
        tq = normalize(np.load(tqf).astype(np.float32))
        raw_spaces[tag] = normalize(np.hstack([q, 0.5 * p]))

        pca = PCA(n_components=n_comp, random_state=SEED).fit(np.vstack([p, q]))
        pcas[tag] = pca
        blocks.extend([wq * normalize(pca.transform(q)), wp * normalize(pca.transform(p))])
        blocks_tta.extend([wq * normalize(pca.transform(tq)), wp * normalize(pca.transform(tp))])

    X_vis5 = normalize(np.hstack(blocks).astype(np.float32))
    X_vis5_tta = normalize(np.hstack(blocks_tta).astype(np.float32))

    # Stable Reg4 Patch-OT + Dispersion/Smoothness features (excluding 3 center-sensitive columns)
    ot_full = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    ot_tta = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_tta300_patch_v2.parquet")
    stable_cols = [
        c for c in ot_full.columns
        if c not in ("Id", "reg4_anom_core25_frac", "reg4_anom_core15_frac", "reg4_anom_radial_corr")
    ]
    sc_ot = StandardScaler()
    ot_z = np.clip(sc_ot.fit_transform(ot_full[stable_cols].values.astype(np.float32)), -4.0, 4.0)
    ot_z_tta = np.clip(sc_ot.transform(ot_tta[stable_cols].values.astype(np.float32)), -4.0, 4.0)

    X_vis5_ot = normalize(np.hstack([X_vis5, 0.28 * normalize(ot_z)]).astype(np.float32))
    X_vis5_ot_tta = normalize(np.hstack([X_vis5_tta, 0.28 * normalize(ot_z_tta)]).astype(np.float32))

    prep = {"pcas": pcas, "sc_ot": sc_ot, "stable_cols": stable_cols, "tta_idx": tta_idx}
    return X_vis5, X_vis5_tta, X_vis5_ot, X_vis5_ot_tta, raw_spaces, tta_idx, prep


def main():
    verify_v2_manifest()
    ref = pd.read_csv(DATA_DIR / "raw_task2" / "sample_submission.csv")
    phys = pd.read_parquet(DATA_DIR / "physics_v2.parquet")
    reg4 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    ps_v2 = compute_physical_scores_v2(phys, reg4)
    pcols = [f"phys_{c}" for c in CLASSES]
    phys_mat = ps_v2[pcols].values.astype(np.float64)

    X_vis5, X_vis5_tta, X_vo5, X_vo5_tta, raw_spaces, tta_idx, prep = build_5backbone_representation()
    class_prior = np.array([0.22, 0.12, 0.16, 0.17, 0.18, 0.15], dtype=np.float64)

    candidates = {}

    # 1. EXP05A: Pure 5-Backbone Visual KMeans (K=6) + Exact Hungarian (High-Geometry Shield)
    km6 = KMeans(n_clusters=6, n_init=50, random_state=SEED)
    k6_f = km6.fit_predict(X_vis5)
    k6_t = km6.predict(X_vis5_tta)
    y_a, map_a = map_clusters_hungarian(k6_f, phys_mat)
    y_a_tta = np.array([map_a[int(k)] for k in k6_t])
    c6 = normalize(km6.cluster_centers_)
    s6 = X_vis5 @ c6.T
    s6_cls = np.zeros_like(s6)
    for k, c in map_a.items():
        s6_cls[:, c] = s6[:, k]
    p_a = np.exp(12.0 * (s6_cls - s6_cls.max(axis=1, keepdims=True)))
    p_a /= p_a.sum(axis=1, keepdims=True)
    candidates["EXP05A_5BB_Vis_KMeans6_Hung"] = (y_a, p_a.astype(np.float32), y_a_tta)

    # 2. EXP05B: 5-Backbone + Reg4-PatchOT Spherical KMeans (K=12) + Sinkhorn OT
    km12 = KMeans(n_clusters=12, n_init=50, random_state=SEED)
    k12_f = km12.fit_predict(X_vo5)
    c12 = normalize(km12.cluster_centers_)
    sim12 = X_vo5 @ c12.T
    soft12 = np.exp(14.0 * (sim12 - sim12.max(axis=1, keepdims=True)))
    soft12 /= soft12.sum(axis=1, keepdims=True)
    sim12_t = X_vo5_tta @ c12.T
    soft12_t = np.exp(14.0 * (sim12_t - sim12_t.max(axis=1, keepdims=True)))
    soft12_t /= soft12_t.sum(axis=1, keepdims=True)
    y_b, p_b, Pck_b = map_clusters_sinkhorn(k12_f, soft12, phys_mat, class_prior, reg=0.06)
    p_b_tta = soft12_t @ Pck_b
    candidates["EXP05B_5BB_OT_KMeans12_Sinkhorn"] = (y_b, p_b, p_b_tta.argmax(axis=1))

    # 3. EXP05C: 5-Backbone + Reg4-PatchOT GMM-Diag (K=12) + Sinkhorn OT
    gmm12 = GaussianMixture(n_components=12, covariance_type="diag", n_init=10, random_state=SEED)
    g12_f = gmm12.fit_predict(X_vo5)
    soft_g12 = gmm12.predict_proba(X_vo5)
    soft_g12_t = gmm12.predict_proba(X_vo5_tta)
    y_c, p_c, Pck_c = map_clusters_sinkhorn(g12_f, soft_g12, phys_mat, class_prior, reg=0.06)
    p_c_tta = soft_g12_t @ Pck_c
    candidates["EXP05C_5BB_OT_GMM12_Sinkhorn"] = (y_c, p_c, p_c_tta.argmax(axis=1))

    # 4. EXP05D: 5-Backbone + Reg4-PatchOT Nystrom kNN-Spectral (K=12) + Sinkhorn OT
    sp_lab, soft_sp, soft_sp_t, sp_art = fit_nystrom_spectral(X_vo5, X_vo5_tta, K=12, n_neighbors=25, gamma=8.0)
    y_d, p_d, Pck_d = map_clusters_sinkhorn(sp_lab, soft_sp, phys_mat, class_prior, reg=0.06)
    p_d_tta = soft_sp_t @ Pck_d
    candidates["EXP05D_5BB_OT_Spectral12_Sinkhorn"] = (y_d, p_d, p_d_tta.argmax(axis=1))

    # 5. EXP05_CHAMPION: 3-Cluster-Family Parity Blend (KMeans12 + GMM12 + Spectral12) + kNN Graph Propagation
    p_blend = (0.40 * p_b + 0.30 * p_c + 0.30 * p_d).astype(np.float32)
    p_champ = knn_graph_refine(X_vo5, p_blend, n_neighbors=20, alpha=0.35, n_steps=4)
    y_champ = p_champ.argmax(axis=1)
    p_champ_tta = 0.40 * p_b_tta + 0.30 * p_c_tta + 0.30 * p_d_tta
    candidates["EXP05_CHAMPION_5BB_ParityBlend"] = (y_champ, p_champ, p_champ_tta.argmax(axis=1))

    print("=" * 105)
    print("EXP-05 5-BACKBONE PURE-VISION MULTI-CLUSTER PARITY AUDIT (SIMULTANEOUS 5-BACKBONE TTA-300)")
    print("=" * 105)
    # Pairwise parity agreement among B, C, D
    print(f"Parity Agreement: KMeans12 vs GMM12 ARI={adjusted_rand_score(y_b, y_c):.4f} | KMeans12 vs Spectral12 ARI={adjusted_rand_score(y_b, y_d):.4f} | GMM12 vs Spectral12 ARI={adjusted_rand_score(y_c, y_d):.4f}")

    summary_rows = []
    for cname, (y_int, pr, y_tta) in candidates.items():
        csv_p = SUB_DIR / f"{cname.lower()}.csv"
        pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y_int]}).to_csv(csv_p, index=False)
        file_md5 = hashlib.md5(csv_p.read_bytes()).hexdigest()

        # Geometry across all 5 raw backbones + joint
        sil_j = float(silhouette_score(X_vis5, y_int, metric="cosine"))
        sils = {t: round(float(silhouette_score(sp, y_int, metric="cosine")), 4) for t, sp in raw_spaces.items()}

        # Honest 5-backbone simultaneous TTA-300
        tta_ari = float(adjusted_rand_score(y_int[tta_idx], y_tta))
        tta_acc = float((y_int[tta_idx] == y_tta).mean() * 100)

        # Full Physical + Reg4 6x6 matrix
        mat = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            m = y_int == i
            mat[i] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
        diag = np.diag(mat)
        ranks = [int((mat[i] > mat[i, i]).sum() + 1) for i in range(6)]
        margins = [round(float(mat[i, i] - np.delete(mat[i], i).max()), 3) for i in range(6)]

        # Confounder check
        tmp = phys[["delta_L_mean", "post_cloud_frac"]].copy()
        tmp["c"] = y_int
        dl_rng = float(tmp.groupby("c")["delta_L_mean"].mean().max() - tmp.groupby("c")["delta_L_mean"].mean().min())
        cl_max = float(tmp.groupby("c")["post_cloud_frac"].mean().max())

        vc = pd.Series(y_int).value_counts()
        pcts = {CLASSES[i]: round(float(vc.get(i, 0) / len(y_int) * 100), 2) for i in range(6)}
        min_pct = min(pcts.values())

        print(f"\n>>> {cname} | MD5={file_md5[:12]}")
        print(f"  Joint5 Sil={sil_j:+.4f} | 5-BB Sils={sils}")
        print(f"  HONEST 5-BB TTA-300: ARI={tta_ari:.4f} | Exact={tta_acc:.1f}%")
        print(f"  Phys+Reg4 Diag: mean={diag.mean():+.4f} | Top-1={sum(r==1 for r in ranks)}/6 | Ranks={dict(zip(CLASSES, ranks))}")
        print(f"    Margins: {dict(zip(CLASSES, margins))}")
        print(f"  Confounder: delta_L_range={dl_rng:.2f} | max_cloud={cl_max:.3f}")
        print(f"  Class %: {pcts} | Min={min_pct}%")

        summary_rows.append({
            "name": cname, "md5": file_md5, "sil_joint5": round(sil_j, 4), "sils_5bb": sils,
            "tta300_ari_5bb": round(tta_ari, 4), "tta300_acc_pct": round(tta_acc, 2),
            "phys_diag_mean": round(float(diag.mean()), 4), "phys_top1": int(sum(r == 1 for r in ranks)),
            "ranks": dict(zip(CLASSES, ranks)), "margins": dict(zip(CLASSES, margins)),
            "delta_L_range": round(dl_rng, 2), "min_cls_pct": min_pct, "pcts": pcts,
        })

    # Save fitted bundle for 100% deterministic offline notebook inference
    bundle = {
        "seed": SEED,
        "classes": CLASSES,
        "prep": prep,
        "km6": km6, "map_a": map_a,
        "km12": km12, "Pck_b": Pck_b,
        "gmm12": gmm12, "Pck_c": Pck_c,
        "sp_art": sp_art, "Pck_d": Pck_d,
        "X_vo5_train": X_vo5,
        "champion_md5": [r["md5"] for r in summary_rows if r["name"] == "EXP05_CHAMPION_5BB_ParityBlend"][0],
        "shield_md5": [r["md5"] for r in summary_rows if r["name"] == "EXP05A_5BB_Vis_KMeans6_Hung"][0],
    }
    joblib.dump(bundle, MOD_DIR / "exp05_champion_bundle.joblib")
    np.save(DATA_DIR / "exp05_champion_probs.npy", p_champ)
    np.save(DATA_DIR / "exp05_shield_probs.npy", p_a.astype(np.float32))
    (DATA_DIR / "exp05_benchmark.json").write_text(json.dumps(summary_rows, indent=2))
    print(f"\n[SAVED] {MOD_DIR / 'exp05_champion_bundle.joblib'} & exp05_benchmark.json")


if __name__ == "__main__":
    main()
