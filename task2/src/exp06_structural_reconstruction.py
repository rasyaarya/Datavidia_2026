#!/usr/bin/env python3
"""
EXP-06 — Structural Reconstruction:
  1. 4 Clean Pure-Vision Backbones (DROPPING MAE-Large which had negative Silhouette)
     + Change-Attended Patch Pooling (v3_impact_top20, v3_impact - v3_bg, v3_impact - v3_pre_matched)
  2. Same-Image Anomaly-Masked Physics (Inside vs Outside on the EXACT SAME post.jpg -> ZERO cross-time lighting shift!)
  3. K=20 Event-Community Discovery (matching the spectral eigengap!) + Unbalanced / Natural-Prior Alignment
     (killing the fake uniform Sinkhorn prior that hurt EXP-05!)
  4. 100% Honest Simultaneous Multi-Backbone + V3 Change-Attended TTA-300 Stability Audit.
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
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

SEED = 42
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]
DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA_DIR / "embeddings_v1"
EMB2 = DATA_DIR / "embeddings_v2"
EMB3 = DATA_DIR / "embeddings_v3"
SUB_DIR = DATA_DIR / "submissions"
MOD_DIR = DATA_DIR / "models"


def compute_same_image_physical_scores(phys_v2: pd.DataFrame, reg4_v2: pd.DataFrame, v3_phys: pd.DataFrame) -> pd.DataFrame:
    """
    Zero-cross-time-lighting-shift 6-class physical signature indices built from
    V3 Same-Image Anomaly-Masked Contrast (Inside top-20% impact vs Outside bottom-50% on SAME post.jpg)
    + 37x37 Reg4 spatial dispersion/smoothness + connected-component blob compactness.
    """
    df = phys_v2.merge(reg4_v2, on="Id").merge(v3_phys, on="Id")

    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    out = pd.DataFrame({"Id": df["Id"]})
    # 1. Fire: INSIDE impact zone is darker (L_contrast < 0), charred (char_contrast > 0, char_in > 0),
    #    lost vegetation (exg_contrast < 0, delta_exg_mean < 0), NOT water, NOT smooth grey ash
    out["phys_Fire"] = (
        1.5 * z("char_contrast") + 1.2 * z("char_in")
        - 1.3 * z("L_contrast") - 1.0 * z("exg_contrast") - 0.8 * z("veg_contrast")
        - 0.7 * z("delta_exg_mean") - 0.9 * z("water_in") - 0.8 * z("border_water_post")
        - 0.6 * z("ash_contrast")
    ) / 8.8

    # 2. Tsunami: coastal border water + water/mud inundation INSIDE impact zone
    out["phys_Tsunami"] = (
        1.4 * z("border_water_post") + 1.2 * z("pre_border_water_frac")
        + 1.3 * z("water_in") + 1.2 * z("water_contrast")
        + 1.0 * z("mud_in") + 1.0 * z("mud_contrast")
        + 0.8 * z("pre_coast_edge_frac") + 0.5 * z("reg4_anom_border_ratio")
    ) / 8.4

    # 3. Volcano: neutral grey ash blanket INSIDE impact zone (ash_contrast > 0, chroma_contrast < 0)
    #    + spatial homogenization (smoothness up, dispersion down) + lava/red hot spots - dark char
    out["phys_Volcano"] = (
        1.4 * z("ash_contrast") + 1.1 * z("ash_in")
        - 1.2 * z("chroma_contrast") + 1.1 * z("reg4_delta_local_smooth")
        - 1.0 * z("reg4_delta_patch_disp") + 1.2 * z("lava_in") + 0.8 * z("red_contrast")
        - 0.8 * z("char_contrast") - 0.6 * z("water_in")
    ) / 9.2

    # 4. Explosion: ULTRA-LOCALIZED single compact radial blast core (high core15/core25, high peak_to_med,
    #    high largest_comp_frac, LOW n_comp15, LOW r_gyr) in built-up/non-water area — STRICTLY EXCLUDING CLOUDS!
    out["phys_Explosion"] = (
        1.4 * z("anom_core15") + 1.3 * z("anom_core25")
        + 1.1 * z("anom_peak_to_med") + 1.0 * z("anom_largest_comp_frac")
        - 1.1 * z("anom_n_comp15") - 1.2 * z("anom_r_gyr")
        + 1.1 * z("edge_in") + 0.9 * z("pre_edge_mean")
        - 0.8 * z("border_water_post") - 2.5 * z("cloud_in_frac") - 1.8 * z("post_cloud_frac")
    ) / 14.2

    # 5. Earthquake: WIDESPREAD urban structural rubble (high pre_edge, high edge_in, high rubble dispersion,
    #    high n_comp15 / wide r_gyr, NON-radial, dry, low vegetation)
    out["phys_Earthquake"] = (
        1.4 * z("pre_edge_mean") + 1.1 * z("edge_in") + 0.9 * z("lstd_in")
        + 1.0 * z("reg4_post_patch_disp") - 0.8 * z("reg4_post_local_smooth")
        + 0.9 * z("anom_r_gyr") + 0.8 * z("anom_n_comp15")
        - 1.0 * z("anom_core15") - 0.8 * z("pre_exg_mean")
        - 0.9 * z("border_water_post") - 0.7 * z("char_contrast")
    ) / 10.3

    # 6. Hurricane: high pre-vegetation + widespread scattered foliage/roof damage + moisture/mud
    #    (non-char, non-ash, non-lava, widespread)
    out["phys_Hurricane"] = (
        1.4 * z("pre_exg_mean") + 1.2 * z("pre_veg_frac")
        - 0.9 * z("exg_contrast") - 0.7 * z("delta_exg_mean")
        + 0.8 * z("anom_r_gyr") + 0.6 * z("mud_contrast") + 0.5 * z("post_cloud_frac")
        - 1.0 * z("char_contrast") - 1.0 * z("ash_contrast") - 0.7 * z("lava_in")
    ) / 8.8

    return out


def unbalanced_sinkhorn(cost: np.ndarray, r: np.ndarray, c: np.ndarray, reg: float = 0.08, tau_c: float = 0.35, n_iter: int = 300) -> np.ndarray:
    """
    Unbalanced Entropic OT: exact row marginal r (each cluster sums to its true size),
    KL-relaxed column marginal c with weight tau_c (allows rare classes like Explosion/Volcano
    to naturally shrink to 3-8% instead of being forced to 12-15%!).
    """
    K = np.maximum(np.exp(-cost / reg), 1e-300)
    u = np.ones(len(r), dtype=np.float64)
    v = np.ones(len(c), dtype=np.float64)
    exp_c = tau_c / (tau_c + reg)
    for _ in range(n_iter):
        u = r / (K @ v + 1e-300)
        v = np.power(c / (K.T @ u + 1e-300), exp_c)
    return (u[:, None] * K) * v[None, :]


def constrained_argmax_assignment(C_std: np.ndarray, soft_k: np.ndarray, temp: float = 0.45):
    """
    Natural-prior cluster-to-class assignment:
      1. First guarantee every class gets its single best-matching cluster (Hungarian on top-6 anchors)
         so 0 classes ever collapse.
      2. All remaining K-6 clusters freely map to their highest-scoring physical class (zero prior distortion!).
    """
    K = C_std.shape[0]
    # Find best 6 distinct clusters covering all 6 classes via Hungarian on C_std
    # Pad or solve rectangular linear_sum_assignment on -C_std.T (6 x K)
    cls_idx, clu_idx = linear_sum_assignment(-C_std.T)
    anchor_map = {int(k): int(c) for c, k in zip(cls_idx, clu_idx)}

    P_ck = np.zeros((K, 6), dtype=np.float64)
    hard_map = {}
    for k in range(K):
        if k in anchor_map:
            c_best = anchor_map[k]
        else:
            c_best = int(np.argmax(C_std[k]))
        hard_map[k] = c_best
        # Soft probability centered on C_std[k] boosted at c_best
        logits = C_std[k] / temp
        logits[c_best] += 1.5
        e = np.exp(logits - logits.max())
        P_ck[k] = e / e.sum()

    probs = soft_k @ P_ck
    probs /= (probs.sum(axis=1, keepdims=True) + 1e-12)
    return probs.argmax(axis=1), probs.astype(np.float32), P_ck, hard_map


def fit_nystrom_spectral(X: np.ndarray, X_tta: np.ndarray, K: int = 20, n_neighbors: int = 20, gamma: float = 10.0):
    N = len(X)
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = np.repeat(np.arange(N), n_neighbors)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))
    S = D_inv @ W @ D_inv

    evals, evecs = eigsh(S, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))

    # Nystrom projection for TTA-300
    d_t, i_t = nn.kneighbors(X_tta, n_neighbors=n_neighbors)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12
    U_tta = np.zeros((len(X_tta), K), dtype=np.float64)
    for m in range(len(X_tta)):
        nb = i_t[m]
        weights = w_t[m] * inv_sd[nb] / np.sqrt(deg_t[m, 0])
        U_tta[m] = (weights[:, None] * evecs[nb]).sum(axis=0) / np.maximum(evals, 1e-6)
    U_tta = normalize(U_tta.astype(np.float32))

    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    cent = normalize(km.cluster_centers_)
    sim = U @ cent.T
    soft = np.exp(16.0 * (sim - sim.max(axis=1, keepdims=True)))
    soft /= soft.sum(axis=1, keepdims=True)

    sim_t = U_tta @ cent.T
    soft_t = np.exp(16.0 * (sim_t - sim_t.max(axis=1, keepdims=True)))
    soft_t /= soft_t.sum(axis=1, keepdims=True)
    return lab, soft, soft_t, {"km": km, "cent": cent, "evals": evals, "evecs": evecs, "inv_sd": inv_sd}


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


def build_representations():
    tta_idx = np.load(EMB1 / "tta300_indices.npy")

    # 1. 4 clean global backbones (NO MAE!)
    specs = [
        ("reg4", EMB2 / "dinov2_reg4_vitl14_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_post_cls.npy",
                 EMB2 / "dinov2_reg4_vitl14_tta300_pre_cls.npy", EMB2 / "dinov2_reg4_vitl14_tta300_post_cls.npy", 32, 1.35, 0.85),
        ("dino", EMB1 / "dinov2_vitl14_pre_cls.npy", EMB1 / "dinov2_vitl14_post_cls.npy",
                 EMB1 / "dinov2_vitl14_tta300_pre_cls.npy", EMB1 / "dinov2_vitl14_tta300_post_cls.npy", 32, 1.05, 0.65),
        ("swin", EMB1 / "swin_large_pre.npy", EMB1 / "swin_large_post.npy",
                 EMB1 / "swin_large_tta300_pre.npy", EMB1 / "swin_large_tta300_post.npy", 32, 0.95, 0.60),
        ("conv", EMB1 / "convnext_large_pre_s4.npy", EMB1 / "convnext_large_post_s4.npy",
                 EMB1 / "convnext_large_tta300_pre_s4.npy", EMB1 / "convnext_large_tta300_post_s4.npy", 32, 0.85, 0.50),
    ]
    pcas = {}
    ev_blocks, ev_blocks_tta = [], []
    raw_spaces = {}
    for tag, pf, qf, tpf, tqf, n_c, wq, wp in specs:
        p = normalize(np.load(pf).astype(np.float32))
        q = normalize(np.load(qf).astype(np.float32))
        tp = normalize(np.load(tpf).astype(np.float32))
        tq = normalize(np.load(tqf).astype(np.float32))
        raw_spaces[tag] = normalize(np.hstack([q, 0.5 * p]))
        pca = PCA(n_components=n_c, random_state=SEED).fit(np.vstack([p, q]))
        pcas[tag] = pca
        ev_blocks.extend([wq * normalize(pca.transform(q)), wp * normalize(pca.transform(p))])
        ev_blocks_tta.extend([wq * normalize(pca.transform(tq)), wp * normalize(pca.transform(tp))])

    X_event4 = normalize(np.hstack(ev_blocks).astype(np.float32))
    X_event4_tta = normalize(np.hstack(ev_blocks_tta).astype(np.float32))

    # 2. V3 Change-Attended Patch Pooling (biome-free impact!)
    e20 = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32))
    t20 = normalize(np.load(EMB3 / "v3_tta300_impact_top20.npy").astype(np.float32))
    ebg = normalize(np.load(EMB3 / "v3_bg_bot50.npy").astype(np.float32))
    tbg = normalize(np.load(EMB3 / "v3_tta300_bg_bot50.npy").astype(np.float32))
    epm = normalize(np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    tpm = normalize(np.load(EMB3 / "v3_tta300_pre_matched20.npy").astype(np.float32))

    # Biome-debiased impact: project out background component from impact_top20
    proj_bg = (e20 * ebg).sum(axis=1, keepdims=True) * ebg
    e_debiased = normalize(e20 - 0.85 * proj_bg)
    proj_bg_t = (t20 * tbg).sum(axis=1, keepdims=True) * tbg
    t_debiased = normalize(t20 - 0.85 * proj_bg_t)

    e_trans = normalize(e20 - epm)
    t_trans = normalize(t20 - tpm)

    pca_imp = PCA(n_components=48, random_state=SEED).fit(e20)
    pca_deb = PCA(n_components=32, random_state=SEED).fit(e_debiased)
    pca_trn = PCA(n_components=32, random_state=SEED).fit(e_trans)
    pcas["v3_imp"] = pca_imp; pcas["v3_deb"] = pca_deb; pcas["v3_trn"] = pca_trn

    X_impact = normalize(np.hstack([
        1.2 * normalize(pca_imp.transform(e20)),
        1.0 * normalize(pca_deb.transform(e_debiased)),
        0.7 * normalize(pca_trn.transform(e_trans)),
    ]).astype(np.float32))
    X_impact_tta = normalize(np.hstack([
        1.2 * normalize(pca_imp.transform(t20)),
        1.0 * normalize(pca_deb.transform(t_debiased)),
        0.7 * normalize(pca_trn.transform(t_trans)),
    ]).astype(np.float32))

    raw_spaces["v3_impact"] = e20

    # 3. Hybrid Event + Change-Attended Impact space
    X_hybrid = normalize(np.hstack([1.0 * X_event4, 0.9 * X_impact]).astype(np.float32))
    X_hybrid_tta = normalize(np.hstack([1.0 * X_event4_tta, 0.9 * X_impact_tta]).astype(np.float32))

    return X_event4, X_event4_tta, X_impact, X_impact_tta, X_hybrid, X_hybrid_tta, raw_spaces, tta_idx, pcas


def main():
    ref = pd.read_csv(DATA_DIR / "raw_task2" / "sample_submission.csv")
    phys_v2 = pd.read_parquet(DATA_DIR / "physics_v2.parquet")
    reg4_v2 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    v3_phys = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    ps_v3 = compute_same_image_physical_scores(phys_v2, reg4_v2, v3_phys)
    pcols = [f"phys_{c}" for c in CLASSES]
    phys_mat = ps_v3[pcols].values.astype(np.float64)

    X_ev4, X_ev4_t, X_imp, X_imp_t, X_hyb, X_hyb_t, raw_spaces, tta_idx, pcas = build_representations()
    y_exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values

    # Fit Stage-1 Spectral Event Communities (K=20) on Hybrid (Event4 + Change-Attended Impact)
    lab20, soft20, soft20_t, sp20_art = fit_nystrom_spectral(X_hyb, X_hyb_t, K=20, n_neighbors=20, gamma=10.0)
    # Build K=20 physical matrix (z-scored per class column)
    C20 = np.zeros((20, 6), dtype=np.float64)
    r20 = np.zeros(20, dtype=np.float64)
    for k in range(20):
        m = lab20 == k
        r20[k] = max(m.mean(), 1e-6)
        C20[k] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
    r20 /= r20.sum()
    C20_std = (C20 - C20.mean(axis=0, keepdims=True)) / (C20.std(axis=0, keepdims=True) + 1e-8)

    # Fit Pure Change-Attended Spectral (K=15) on X_imp ONLY (100% biome-free!)
    lab15_imp, soft15_imp, soft15_imp_t, sp15_art = fit_nystrom_spectral(X_imp, X_imp_t, K=15, n_neighbors=20, gamma=10.0)
    C15 = np.zeros((15, 6), dtype=np.float64)
    r15 = np.zeros(15, dtype=np.float64)
    for k in range(15):
        m = lab15_imp == k
        r15[k] = max(m.mean(), 1e-6)
        C15[k] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
    r15 /= r15.sum()
    C15_std = (C15 - C15.mean(axis=0, keepdims=True)) / (C15.std(axis=0, keepdims=True) + 1e-8)

    candidates = {}

    # EXP06A: K=20 Hybrid Event Communities + Constrained Argmax (ZERO fake prior!)
    y_a, p_a, Pck_a, map_a = constrained_argmax_assignment(C20_std, soft20, temp=0.45)
    p_a_t = soft20_t @ Pck_a
    candidates["EXP06A_HybridK20_NaturalArgmax"] = (y_a, p_a, p_a_t.argmax(axis=1))

    # EXP06B: K=20 Hybrid Event Communities + Unbalanced OT (soft natural prior, tau_c=0.35)
    prior_soft = np.array([0.22, 0.08, 0.18, 0.20, 0.18, 0.14], dtype=np.float64)
    P_ub20 = unbalanced_sinkhorn(-C20_std, r20, prior_soft, reg=0.08, tau_c=0.35)
    Pck_b = P_ub20 / (P_ub20.sum(axis=1, keepdims=True) + 1e-12)
    p_b = (soft20 @ Pck_b).astype(np.float32)
    p_b /= (p_b.sum(axis=1, keepdims=True) + 1e-12)
    p_b_t = soft20_t @ Pck_b
    candidates["EXP06B_HybridK20_UnbalancedOT"] = (p_b.argmax(axis=1), p_b, p_b_t.argmax(axis=1))

    # EXP06C: Pure Change-Attended Impact K=15 (100% biome-free!) + Unbalanced OT
    P_ub15 = unbalanced_sinkhorn(-C15_std, r15, prior_soft, reg=0.08, tau_c=0.35)
    Pck_c = P_ub15 / (P_ub15.sum(axis=1, keepdims=True) + 1e-12)
    p_c = (soft15_imp @ Pck_c).astype(np.float32)
    p_c /= (p_c.sum(axis=1, keepdims=True) + 1e-12)
    p_c_t = soft15_imp_t @ Pck_c
    candidates["EXP06C_PureImpactK15_UnbalancedOT"] = (p_c.argmax(axis=1), p_c, p_c_t.argmax(axis=1))

    # EXP06D: Structural Consensus (06B Hybrid K=20 Unbalanced + 06C Pure Impact K=15 Unbalanced) + kNN Graph Refine
    p_d0 = (0.55 * p_b + 0.45 * p_c).astype(np.float32)
    p_d = knn_graph_refine(X_hyb, p_d0, n_neighbors=20, alpha=0.35, n_steps=4)
    p_d_t = 0.55 * p_b_t + 0.45 * p_c_t
    candidates["EXP06D_StructConsensus_Hyb20_Imp15"] = (p_d.argmax(axis=1), p_d, p_d_t.argmax(axis=1))

    print("=" * 105)
    print("EXP-06 STRUCTURAL RECONSTRUCTION AUDIT (4-CLEAN-BB + CHANGE-ATTENDED PATCH POOLING + SAME-IMAGE PHYSICS)")
    print("=" * 105)
    print(f"Agreement 06B (Hybrid K20) vs 06C (Pure Impact K15): Exact={(p_b.argmax(1)==p_c.argmax(1)).mean()*100:.1f}% | ARI={adjusted_rand_score(p_b.argmax(1), p_c.argmax(1)):.4f}")

    rows = []
    for cname, (y_int, pr, y_tta) in candidates.items():
        csv_p = SUB_DIR / f"{cname.lower()}.csv"
        y_str = np.array([CLASSES[i] for i in y_int])
        pd.DataFrame({"Id": ref["Id"], "Phenomenon": y_str}).to_csv(csv_p, index=False)
        md5_h = hashlib.md5(csv_p.read_bytes()).hexdigest()

        sil_hyb = float(silhouette_score(X_hyb, y_int, metric="cosine"))
        sils = {t: round(float(silhouette_score(sp, y_int, metric="cosine")), 4) for t, sp in raw_spaces.items()}
        tta_ari = float(adjusted_rand_score(y_int[tta_idx], y_tta))
        tta_acc = float((y_int[tta_idx] == y_tta).mean() * 100)

        # Same-image physical 6x6 matrix
        mat = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            m = y_int == i
            mat[i] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
        diag = np.diag(mat)
        ranks = [int((mat[i] > mat[i, i]).sum() + 1) for i in range(6)]
        margins = [round(float(mat[i, i] - np.delete(mat[i], i).max()), 3) for i in range(6)]

        # Confounder check
        tmp = phys_v2[["delta_L_mean", "post_cloud_frac"]].copy()
        tmp["c"] = y_int
        dl_rng = float(tmp.groupby("c")["delta_L_mean"].mean().max() - tmp.groupby("c")["delta_L_mean"].mean().min())
        cl_max = float(tmp.groupby("c")["post_cloud_frac"].mean().max())

        # Diff vs EXP-05 (0.30322)
        agr_05 = float((y_str == y_exp05).mean() * 100)
        ari_05 = float(adjusted_rand_score(y_str, y_exp05))

        vc = pd.Series(y_int).value_counts()
        pcts = {CLASSES[i]: round(float(vc.get(i, 0) / len(y_int) * 100), 2) for i in range(6)}
        min_pct = min(pcts.values())

        print(f"\n>>> {cname} | MD5={md5_h[:12]}")
        print(f"  Hybrid Sil={sil_hyb:+.4f} | Raw Sils={sils}")
        print(f"  HONEST Multi-BB+V3 TTA-300: ARI={tta_ari:.4f} | Exact={tta_acc:.1f}%")
        print(f"  Same-Img Phys V3 Diag: mean={diag.mean():+.4f} | Top-1={sum(r==1 for r in ranks)}/6 | Ranks={dict(zip(CLASSES, ranks))}")
        print(f"    Margins: {dict(zip(CLASSES, margins))}")
        print(f"  Confounder: delta_L_range={dl_rng:.2f} | max_cloud={cl_max:.3f} | vs EXP05: Exact={agr_05:.1f}% ARI={ari_05:.3f}")
        print(f"  Class %: {pcts} | Min={min_pct}%")

        rows.append({
            "name": cname, "md5": md5_h, "sil_hyb": round(sil_hyb, 4), "sils": sils,
            "tta_ari": round(tta_ari, 4), "tta_acc": round(tta_acc, 2),
            "phys_diag_mean": round(float(diag.mean()), 4), "phys_top1": int(sum(r == 1 for r in ranks)),
            "margins": dict(zip(CLASSES, margins)), "delta_L_range": round(dl_rng, 2),
            "vs_exp05_exact": round(agr_05, 1), "min_cls_pct": min_pct, "pcts": pcts,
        })

    # Save bundle for offline reproducible inference
    bundle = {
        "seed": SEED, "classes": CLASSES, "pcas": pcas,
        "sp20_art": sp20_art, "Pck_b": Pck_b,
        "sp15_art": sp15_art, "Pck_c": Pck_c,
        "exp06d_md5": [r["md5"] for r in rows if r["name"] == "EXP06D_StructConsensus_Hyb20_Imp15"][0],
        "exp06c_md5": [r["md5"] for r in rows if r["name"] == "EXP06C_PureImpactK15_UnbalancedOT"][0],
    }
    joblib.dump(bundle, MOD_DIR / "exp06_structural_bundle.joblib")
    (DATA_DIR / "exp06_benchmark.json").write_text(json.dumps(rows, indent=2))
    print(f"\n[SAVED] {MOD_DIR / 'exp06_structural_bundle.joblib'} & exp06_benchmark.json")


if __name__ == "__main__":
    main()
