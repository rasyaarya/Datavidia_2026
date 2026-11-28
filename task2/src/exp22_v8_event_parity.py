#!/usr/bin/env python3
"""
EXP-22 — V8 Full-24-Block LoRA Event/Region Multi-Backbone Parity Pipeline.
Datavidia 11.0 Task 2 (Zero-Label Bi-Temporal Disaster Classification).

Key breakthroughs over EXP-05 (0.30322 LB) and EXP-21 (0.17146 LB):
  1. KEEPS PRE+POST geographic/event context (proven essential by EXP-05=0.30322 vs EXP-21=0.17146).
  2. Powered by V8 Full-24-Block LoRA VICReg (DINOv3-SAT) which eliminates synthetic noise at the
     pixel/representation level (noise eta2 = 0.0003 vs EXP-05 0.0023, 9x cleaner).
  3. Gentle OOF-Ridge deconfounding ONLY of synthetic corruptions (noise, cloud, clip, delta_L)
     on non-V8 backbones (Reg4, Swin, ConvNeXt) — NEVER stripping biome/PRE or biome-confounded blur.
  4. 3-Family Multi-Cluster Parity (Spherical KMeans-12 + GMM-Diag-12 + Nystrom kNN-Spectral-12)
     + kNN Graph Propagation.
  5. Fixes EXP-05's two major class-alignment bugs:
     (a) Penalizes coastal/ocean water in Volcano (EXP-05 dumped 112 ocean tiles into Volcano).
     (b) Anchors Explosion to built-up/non-water/localized-core blast (EXP-05 scattered Explosion
         into forest and ocean).
  6. 100% pure-vision, zero CLIP/VLM/SAM/labels, deterministic SEED=42, full checkpoint saved.
"""

import json
import hashlib
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_pre_only_blindness, eval_lobo_change_lift,
)
from verify_submission import verify_submission

EMB6 = DATA / "embeddings_v6"
EMB8 = DATA / "embeddings_v8"
SUB_DIR = DATA / "submissions"
CKPT_DIR = DATA / "models" / "exp22_v8_event_parity_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def sinkhorn_knopp(cost_matrix: np.ndarray, r: np.ndarray, c: np.ndarray, reg: float = 0.06, n_iter: int = 300) -> np.ndarray:
    K = np.maximum(np.exp(-cost_matrix / reg), 1e-300)
    u = np.ones(len(r), dtype=np.float64)
    for _ in range(n_iter):
        v = c / (K.T @ u + 1e-300)
        u = r / (K @ v + 1e-300)
    return (u[:, None] * K) * v[None, :]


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


def fit_spectral_k12(X: np.ndarray, K: int = 12, n_neighbors: int = 25, gamma: float = 8.0):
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
    evals, evecs = eigsh(D_inv @ W @ D_inv, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order]
    U = normalize(evecs.astype(np.float32))
    km = KMeans(n_clusters=K, n_init=60, random_state=SEED)
    lab = km.fit_predict(U)
    cent = normalize(km.cluster_centers_)
    sim = U @ cent.T
    soft = np.exp(16.0 * (sim - sim.max(axis=1, keepdims=True)))
    soft /= soft.sum(axis=1, keepdims=True)
    return lab, soft.astype(np.float32), {"km": km, "cent": cent}


def compute_phys_v2(df: pd.DataFrame) -> np.ndarray:
    """Exact EXP-05 physical score matrix (baseline anchor)."""
    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    s_fire = (-1.1 * z("delta_exg_mean") - 1.0 * z("delta_veg_frac") + 1.3 * z("delta_char_frac")
              - 1.0 * z("delta_L_mean") - 0.8 * z("pre_water_frac") - 0.8 * z("post_water_frac")
              - 0.5 * z("delta_ash_frac")) / 6.5
    s_tsun = (1.3 * z("pre_water_frac") + 1.3 * z("pre_border_water_frac") + 1.1 * z("post_water_frac")
              + 0.9 * z("pre_coast_edge_frac") + 0.8 * z("delta_water_frac") + 0.5 * z("delta_mud_water_frac")
              + 0.4 * z("reg4_anom_border_ratio")) / 6.3
    s_volc = (1.2 * z("delta_ash_frac") - 1.1 * z("delta_chroma_mean") - 0.8 * z("delta_sat_mean")
              - 0.6 * z("delta_exg_mean") + 0.9 * z("reg4_delta_local_smooth") - 0.9 * z("reg4_delta_patch_disp")
              + 0.8 * z("post_lava_frac") + 0.5 * z("post_red_excess_p99") - 0.7 * z("delta_char_frac")) / 7.5
    s_expl = (1.3 * z("reg4_anom_core25_frac") + 1.2 * z("reg4_anom_peak_to_med") - 1.2 * z("reg4_anom_r_gyr")
              - 1.0 * z("reg4_anom_radial_corr") + 0.9 * z("reg4_anom_gini") - 0.9 * z("reg4_anom_top10_spread")
              + 0.5 * z("pre_edge_mean") - 0.8 * z("pre_border_water_frac")) / 7.8
    s_eq   = (1.2 * z("pre_edge_mean") + 0.8 * z("pre_high_tex_frac") + 0.8 * z("reg4_anom_mean")
              + 0.8 * z("reg4_anom_r_gyr") + 0.7 * z("reg4_post_patch_disp") - 0.6 * z("reg4_post_local_smooth")
              - 0.8 * z("reg4_anom_core25_frac") - 0.7 * z("pre_exg_mean") - 0.8 * z("pre_water_frac")
              - 0.5 * z("delta_char_frac")) / 7.7
    s_hurr = (1.2 * z("pre_exg_mean") + 1.0 * z("pre_veg_frac") - 0.9 * z("delta_exg_mean")
              + 0.6 * z("post_cloud_frac") + 0.6 * z("delta_mud_water_frac") + 0.5 * z("reg4_anom_r_gyr")
              - 0.8 * z("delta_char_frac") - 0.8 * z("delta_ash_frac")) / 6.4
    return np.column_stack([s_eq, s_expl, s_fire, s_hurr, s_tsun, s_volc])


def compute_phys_v3_fixed(df: pd.DataFrame) -> np.ndarray:
    """
    Fixed multi-evidence disaster score matrix:
      - Adds same-image contrast (char_contrast, ash_contrast, water_contrast, exg_contrast)
        so synthetic delta_L / cloud don't bias class assignment.
      - Fixes EXP-05 Bug #1: strongly penalizes pre_water_frac / pre_border_water_frac in Volcano
        so smooth ocean tiles never get dumped into Volcano.
      - Fixes EXP-05 Bug #2: anchors Explosion to built-up/non-veg/non-water localized blast
        (pre_edge_mean + char_contrast + reg4_anom_core25_frac - pre_veg_frac - pre_water_frac).
      - Removes post_cloud_frac from Hurricane (avoiding synthetic cloud confounding).
    """
    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    s_eq = (
        1.4 * z("pre_edge_mean") + 0.9 * z("pre_high_tex_frac")
        + 0.8 * z("d4_anom_r_gyr") + 0.7 * z("reg4_post_patch_disp")
        - 0.6 * z("reg4_anom_core25_frac") - 0.6 * z("pre_water_frac")
        - 0.5 * z("pre_veg_frac")
    ) / 5.5

    s_expl = (
        1.2 * z("pre_edge_mean") + 1.1 * z("reg4_anom_core25_frac")
        + 1.0 * z("char_contrast") + 0.9 * z("reg4_anom_peak_to_med")
        - 1.0 * z("pre_veg_frac") - 1.2 * z("pre_water_frac")
        - 1.0 * z("pre_border_water_frac") - 0.8 * z("ash_contrast")
    ) / 8.2

    s_fire = (
        1.2 * z("post_lava_frac") + 1.0 * z("post_red_excess_p99")
        + 1.0 * z("delta_char_frac") + 0.8 * z("char_contrast")
        - 1.1 * z("delta_exg_mean") - 1.0 * z("pre_water_frac")
        - 0.9 * z("pre_border_water_frac") - 0.6 * z("delta_ash_frac")
    ) / 7.6

    s_hurr = (
        1.3 * z("pre_veg_frac") + 1.1 * z("pre_exg_mean")
        - 1.2 * z("exg_contrast") - 0.7 * z("delta_exg_mean")
        + 0.7 * z("water_contrast") + 0.6 * z("delta_water_frac")
        - 0.8 * z("delta_char_frac") - 0.7 * z("pre_edge_mean")
    ) / 7.1

    s_tsun = (
        1.4 * z("pre_water_frac") + 1.4 * z("pre_border_water_frac")
        + 1.1 * z("post_water_frac") + 0.9 * z("pre_coast_edge_frac")
        + 1.0 * z("delta_water_frac") + 0.9 * z("water_contrast")
        + 0.6 * z("reg4_post_patch_disp")
    ) / 7.3

    s_volc = (
        1.4 * z("delta_ash_frac") + 1.1 * z("ash_contrast")
        + 1.0 * z("d4_anom_mean") - 1.2 * z("reg4_post_patch_disp")
        + 0.8 * z("reg4_delta_local_smooth") - 0.8 * z("pre_veg_frac")
        - 1.2 * z("pre_water_frac") - 1.2 * z("pre_border_water_frac")
        - 0.8 * z("char_contrast")
    ) / 9.5

    return np.column_stack([s_eq, s_expl, s_fire, s_hurr, s_tsun, s_volc])


def eval_bootstrap_10(X: np.ndarray, full_labels: np.ndarray, K: int = 12, n_runs: int = 10) -> dict:
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris = []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=30, random_state=SEED + r + 1).fit_predict(X[sub_idx])
        aris.append(float(adjusted_rand_score(full_labels[sub_idx], sub_lab)))
    return {"mean_ari": round(float(np.mean(aris)), 4), "min_ari": round(float(np.min(aris)), 4)}


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    r4p = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id").merge(r4p, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values
    exp05_int = np.array([CLASSES.index(c) for c in exp05])

    # Synthetic-only OOF-Ridge deconfounding (NEVER touches blur or PRE)
    C_syn = StandardScaler().fit_transform(
        df[["post_noise_med", "pre_noise_med", "post_cloud_frac", "post_clip_low", "delta_L_mean"]].fillna(0.0).values
    )

    def deconf_syn(X, alpha=15.0):
        kf = KFold(5, shuffle=True, random_state=SEED)
        Xh = np.zeros_like(X, dtype=np.float64)
        for tr, va in kf.split(X):
            Xh[va] = Ridge(alpha=alpha).fit(C_syn[tr], X[tr]).predict(C_syn[va])
        return normalize(X - Xh).astype(np.float32)

    def pca_pair(p, q, n_comp=32, wq=1.15, wp=0.85, deconf_q=False):
        p = normalize(p.astype(np.float32))
        q = normalize(q.astype(np.float32))
        pca = PCA(n_comp, random_state=SEED).fit(np.vstack([p, q]))
        zp = normalize(pca.transform(p))
        zq = normalize(pca.transform(q))
        if deconf_q:
            zq = deconf_syn(zq, alpha=15.0)
        return normalize(np.hstack([wq * zq, wp * zp])).astype(np.float32), pca

    v8_p, v8_q = np.load(EMB8 / "sat_v8_pre_cls.npy"), np.load(EMB8 / "sat_v8_post_cls.npy")
    v8_chg = normalize(np.load(EMB8 / "sat_v8_impact_top20.npy").astype(np.float32) - np.load(EMB8 / "sat_v8_pre_matched20.npy").astype(np.float32))
    r4_p, r4_q = np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy"), np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy")
    sw_p, sw_q = np.load(EMB1 / "swin_large_pre.npy"), np.load(EMB1 / "swin_large_post.npy")
    cn_p, cn_q = np.load(EMB1 / "convnext_large_pre_s4.npy"), np.load(EMB1 / "convnext_large_post_s4.npy")

    b_v8, pca_v8 = pca_pair(v8_p, v8_q, 48, 1.15, 0.85, deconf_q=False)
    pca_v8c = PCA(24, random_state=SEED).fit(v8_chg)
    b_v8c = deconf_syn(normalize(pca_v8c.transform(v8_chg)), alpha=15.0)
    b_r4, pca_r4 = pca_pair(r4_p, r4_q, 32, 1.15, 0.85, deconf_q=True)
    b_sw, pca_sw = pca_pair(sw_p, sw_q, 32, 1.05, 0.80, deconf_q=True)
    b_cn, pca_cn = pca_pair(cn_p, cn_q, 32, 1.05, 0.80, deconf_q=True)

    # Stable Reg4 Patch-OT (same 15 cols as EXP-05)
    stable_cols = [c for c in r4p.columns if c not in ("Id", "reg4_anom_core25_frac", "reg4_anom_core15_frac", "reg4_anom_radial_corr")]
    sc_ot = StandardScaler()
    ot_z = np.clip(sc_ot.fit_transform(r4p[stable_cols].values.astype(np.float32)), -4.0, 4.0)
    ot_z = deconf_syn(normalize(ot_z), alpha=15.0)

    X_exp22 = normalize(np.hstack([
        1.80 * b_v8,
        0.35 * b_v8c,
        1.00 * b_r4,
        0.75 * b_sw,
        0.65 * b_cn,
        0.22 * ot_z,
    ]).astype(np.float32))

    # Reference spaces for LOBO & PRE_ONLY audit
    bb_spaces = {"V8": b_v8, "Reg4": b_r4, "Swin": b_sw, "ConvNeXt": b_cn}
    X_pre_ref = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(v8_p.astype(np.float32)))),
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(r4_p.astype(np.float32)))),
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(sw_p.astype(np.float32)))),
    ])).astype(np.float32)

    # 3-Family Multi-Cluster Parity at K=12
    K = 12
    km12 = KMeans(n_clusters=K, n_init=80, random_state=SEED).fit(X_exp22)
    k_lab = km12.labels_
    c12 = normalize(km12.cluster_centers_)
    sim12 = X_exp22 @ c12.T
    soft_km = np.exp(14.0 * (sim12 - sim12.max(axis=1, keepdims=True)))
    soft_km = (soft_km / soft_km.sum(axis=1, keepdims=True)).astype(np.float32)

    gmm12 = GaussianMixture(n_components=K, covariance_type="diag", n_init=12, random_state=SEED).fit(X_exp22)
    g_lab = gmm12.predict(X_exp22)
    soft_gm = gmm12.predict_proba(X_exp22).astype(np.float32)

    sp_lab, soft_sp, sp_art = fit_spectral_k12(X_exp22, K=K, n_neighbors=25, gamma=8.0)

    print("=== 3-FAMILY PARITY AT K=12 (RAW CLUSTERS) ===")
    print(f"  KMeans12 vs GMM12 ARI={adjusted_rand_score(k_lab, g_lab):.4f} | KMeans12 vs Spectral12 ARI={adjusted_rand_score(k_lab, sp_lab):.4f} | GMM12 vs Spectral12 ARI={adjusted_rand_score(g_lab, sp_lab):.4f}")
    boot10 = eval_bootstrap_10(X_exp22, k_lab, K=12, n_runs=10)
    print(f"  KMeans12 Bootstrap-10: {boot10}")

    # Compare 3 Class-Alignment Rules: A (PhysV2=EXP05), B (PhysV3_Fixed), C (50/50 Blend)
    phys_a = compute_phys_v2(df)
    phys_b = compute_phys_v3_fixed(df)
    # Standardize columns before blending
    pa_z = (phys_a - phys_a.mean(0)) / (phys_a.std(0) + 1e-8)
    pb_z = (phys_b - phys_b.mean(0)) / (phys_b.std(0) + 1e-8)
    phys_c = 0.35 * pa_z + 0.65 * pb_z
    class_prior = np.array([0.22, 0.12, 0.16, 0.17, 0.18, 0.15], dtype=np.float64)

    audit_cols = ["pre_edge_mean", "pre_veg_frac", "pre_water_frac", "char_contrast", "ash_contrast", "water_contrast", "exg_contrast", "post_lava_frac", "reg4_anom_core25_frac", "reg4_post_patch_disp"]
    Z_aud = (df[audit_cols] - df[audit_cols].mean()) / (df[audit_cols].std() + 1e-8)
    clean_mask = (df["post_noise_med"].values <= 4.5) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)
    nonclean_mask = ~clean_mask

    results = {}
    for tag, pmat in [("A_PhysV2_EXP05Rule", phys_a), ("B_PhysV3_FixedRule", phys_b), ("C_Blend35A65B", phys_c)]:
        _, pk, Pck_k = map_clusters_sinkhorn(k_lab, soft_km, pmat, class_prior, reg=0.06)
        _, pg, Pck_g = map_clusters_sinkhorn(g_lab, soft_gm, pmat, class_prior, reg=0.06)
        _, ps, Pck_s = map_clusters_sinkhorn(sp_lab, soft_sp, pmat, class_prior, reg=0.06)

        p_blend = (0.40 * pk + 0.30 * pg + 0.30 * ps).astype(np.float32)
        p_final = knn_graph_refine(X_exp22, p_blend, n_neighbors=20, alpha=0.35, n_steps=4)
        y_final = p_final.argmax(axis=1)

        # Metrics
        vc = pd.Series(y_final).value_counts(normalize=True)
        pcts = {CLASSES[i]: round(float(vc.get(i, 0.0) * 100), 2) for i in range(6)}
        ent = -sum(p * np.log(p + 1e-12) for p in vc.values) / np.log(6.0)
        sil = float(silhouette_score(X_exp22, y_final, metric="cosine"))
        pre_ari = eval_pre_only_blindness(y_final, X_pre_ref)["pre_only_ari"]
        lobo = eval_lobo_change_lift(y_final, bb_spaces, k=15)
        ari_e05 = float(adjusted_rand_score(exp05_int, y_final))
        fam_ari = round(float(np.mean([
            adjusted_rand_score(pk.argmax(1), pg.argmax(1)),
            adjusted_rand_score(pk.argmax(1), ps.argmax(1)),
            adjusted_rand_score(pg.argmax(1), ps.argmax(1)),
        ])), 4)
        etas = {c: round(anova_eta2(df[c].fillna(0).values, y_final), 4)
                for c in ["post_noise_med", "post_cloud_frac", "post_clip_low", "delta_L_mean", "blur_post_low_hf"]}

        # Clean vs NonClean non-inversion check across audit_cols
        Z_c = Z_aud.loc[clean_mask].groupby(y_final[clean_mask]).mean()
        Z_nc = Z_aud.loc[nonclean_mask].groupby(y_final[nonclean_mask]).mean()
        common_cls = sorted(set(Z_c.index).intersection(Z_nc.index))
        inv_corr = float(np.corrcoef(Z_c.loc[common_cls].values.ravel(), Z_nc.loc[common_cls].values.ravel())[0, 1])

        print(f"\n==================== {tag} ====================")
        print(f"  Sil={sil:+.4f} | FamParityARI={fam_ari:.4f} | LOBO_Lift={lobo['mean_lift']:.3f} {lobo}")
        print(f"  PRE_ARI={pre_ari:.4f} | ARI_vs_EXP05={ari_e05:.4f} | NormEnt={ent:.4f} | CleanVsNonClean_r={inv_corr:+.4f}")
        print(f"  Corrupt eta2: {etas}")
        print(f"  Class %: {pcts}")
        Z_tmp = Z_aud.copy()
        Z_tmp["cls"] = [CLASSES[i] for i in y_final]
        print(Z_tmp.groupby("cls")[audit_cols].mean().round(2).to_string())
        print("  Crosstab vs EXP-05:")
        print(pd.crosstab(pd.Series([CLASSES[i] for i in y_final], name=tag), pd.Series(exp05, name="EXP05")).to_string())

        results[tag] = {
            "y": y_final, "probs": p_final, "Pck": (Pck_k, Pck_g, Pck_s),
            "metrics": {
                "sil": round(sil, 4), "fam_parity_ari": fam_ari, "lobo": lobo,
                "pre_ari": pre_ari, "ari_vs_exp05": round(ari_e05, 4),
                "norm_ent": round(float(ent), 4), "clean_vs_nonclean_r": round(inv_corr, 4),
                "etas": etas, "pcts": pcts, "boot10": boot10,
            }
        }

    # Save B_PhysV3_FixedRule and C_Blend35A65B submissions + verify both (default primary = C_Blend35A65B or B)
    for tag, fname in [("B_PhysV3_FixedRule", "exp22b_v8_event_physv3.csv"), ("C_Blend35A65B", "exp22c_v8_event_blend.csv")]:
        sub_p = SUB_DIR / fname
        pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in results[tag]["y"]]}).to_csv(sub_p, index=False)
        v = verify_submission(sub_p)
        results[tag]["metrics"]["md5"] = v["md5"]
        results[tag]["metrics"]["sub_path"] = str(sub_p)

    # Save reproducible checkpoint bundle
    bundle = {
        "seed": SEED, "classes": CLASSES,
        "pcas": {"v8": pca_v8, "v8c": pca_v8c, "r4": pca_r4, "sw": pca_sw, "cn": pca_cn},
        "sc_ot": sc_ot, "stable_cols": stable_cols,
        "km12": km12, "gmm12": gmm12, "sp_art": sp_art,
        "Pck_B": results["B_PhysV3_FixedRule"]["Pck"],
        "Pck_C": results["C_Blend35A65B"]["Pck"],
        "X_exp22": X_exp22,
    }
    joblib.dump(bundle, CKPT_DIR / "exp22_model.joblib")
    meta = {k: v["metrics"] for k, v in results.items()}
    (CKPT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[SAVED] {CKPT_DIR / 'exp22_model.joblib'} & meta.json")


if __name__ == "__main__":
    main()
