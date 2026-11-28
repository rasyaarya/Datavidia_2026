#!/usr/bin/env python3
"""
EXP-23 — Geographic Event-Community Mutual-kNN Louvain Graph + Cloud-Masked Epicenter-Only Attribution.
Synthesized directly from the unanimous 3-agent fresh-context audit.

Core architectural pivot over EXP-05 / EXP-22C-v2:
  1. Drops frozen corrupted POST backbones & double-PCA; builds a mutual-kNN cosine event graph on
     clean V8 LoRA-24 [PRE, POST] + clean Reg4_pre to discover ~15-35 natural geographic event communities
     via exact Louvain modularity optimization (NO forced K=6 bijection!).
  2. Eliminates Intact-Tile Dilution: classifies each event community STRICTLY from its cleanest
     top-15% high-change "epicenter" tiles (cloud < 0.08, |delta_L| < 15) minus its bottom-50%
     intact baseline (C_epi - C_bottom50).
  3. Fixes PhysV4 bugs: removes post_lava_frac from Fire, uses cloud-masked V8/V5 anomaly topology
     instead of unmasked Reg4 peak_to_med.
  4. Runs ALL 4 strict offline falsification gates:
     (1) 50/50 Epicenter Split Agreement (>85% target),
     (2) Epicenter-vs-Intact SNR Lift,
     (3) Zero Synthetic Corruption Leak (noise/clip/dL eta2 < 0.005),
     (4) Biome-Ablation Invariance (stripping pre_* biome cols from C_epi).
"""

import json
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, silhouette_score

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import SEED, DATA, EMB1, EMB2, EMB3, EMB5, anova_eta2, eval_pre_only_blindness, eval_lobo_change_lift
from exp22_v8_event_parity import EMB6, EMB8, SUB_DIR, CLASSES, sinkhorn_knopp
from verify_submission import verify_submission

CKPT_DIR = DATA / "models" / "exp23_event_graph_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def build_mutual_knn_graph(X: np.ndarray, k: int = 20, gamma: float = 6.0) -> csr_matrix:
    """Symmetric mutual-kNN graph with weak fallback edge for isolated nodes so graph is connected."""
    N = len(X)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = np.repeat(np.arange(N), k)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    A = csr_matrix((vals, (rows, cols)), shape=(N, N))
    # Mutual-kNN: geometric mean of directed edges where both exist, plus 0.15x union for connectivity
    A_mut = A.minimum(A.T)
    W = 0.85 * A_mut + 0.15 * (0.5 * (A + A.T))
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W.tocsr()


def louvain_modularity(W: csr_matrix, resolution: float = 1.5, max_iter: int = 25, seed: int = SEED) -> tuple[np.ndarray, float]:
    """Fast exact greedy Louvain Phase-1 + Phase-2 modularity maximization in pure NumPy/SciPy."""
    rng = np.random.RandomState(seed)
    N = W.shape[0]
    W_cur = W.tocsr().astype(np.float64)
    node_to_orig = [[i] for i in range(N)]
    total_w = float(W_cur.sum())
    if total_w <= 0:
        return np.zeros(N, dtype=np.int64), 0.0

    for _level in range(6):
        n = W_cur.shape[0]
        deg = np.asarray(W_cur.sum(axis=1)).ravel()
        self_loops = W_cur.diagonal().copy()
        W_no_diag = W_cur.copy()
        W_no_diag.setdiag(0.0)
        W_no_diag.eliminate_zeros()
        comm = np.arange(n, dtype=np.int64)
        comm_deg = deg.copy()
        indptr, indices, data = W_no_diag.indptr, W_no_diag.indices, W_no_diag.data

        improved_level = False
        for _it in range(max_iter):
            moved = 0
            order = rng.permutation(n)
            for u in order:
                c_old = comm[u]
                ku = deg[u]
                start, end = indptr[u], indptr[u + 1]
                if start == end:
                    continue
                nbrs = indices[start:end]
                wts = data[start:end]
                nbr_comms = comm[nbrs]
                uniq_c, inv = np.unique(nbr_comms, return_inverse=True)
                w_to_c = np.bincount(inv, weights=wts)

                comm_deg[c_old] -= ku
                k_u_in_old = 0.0
                pos_old = np.searchsorted(uniq_c, c_old)
                if pos_old < len(uniq_c) and uniq_c[pos_old] == c_old:
                    k_u_in_old = w_to_c[pos_old]

                gains = (w_to_c - k_u_in_old) - resolution * ku * (comm_deg[uniq_c] - comm_deg[c_old]) / total_w
                best_idx = int(np.argmax(gains))
                best_c = int(uniq_c[best_idx])
                if gains[best_idx] > 1e-10 and best_c != c_old:
                    comm[u] = best_c
                    comm_deg[best_c] += ku
                    moved += 1
                    improved_level = True
                else:
                    comm_deg[c_old] += ku
            if moved == 0:
                break

        if not improved_level:
            break

        _, inv_c = np.unique(comm, return_inverse=True)
        n_new = int(inv_c.max()) + 1
        new_orig = [[] for _ in range(n_new)]
        for i, cid in enumerate(inv_c):
            new_orig[cid].extend(node_to_orig[i])
        node_to_orig = new_orig

        P = csr_matrix((np.ones(n), (np.arange(n), inv_c)), shape=(n, n_new))
        W_cur = (P.T @ W_cur @ P).tocsr()

    labels = np.zeros(N, dtype=np.int64)
    for cid, members in enumerate(node_to_orig):
        labels[members] = cid

    # Compute exact modularity Q on original W
    deg0 = np.asarray(W.sum(axis=1)).ravel()
    m2 = float(W.sum()) + 1e-12
    Q = 0.0
    for cid in np.unique(labels):
        idx = np.where(labels == cid)[0]
        sub = W[idx][:, idx].sum()
        dc = deg0[idx].sum()
        Q += (sub / m2) - resolution * ((dc / m2) ** 2)
    return labels, float(Q)


def compute_phys_v5_epicenter(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns TWO 6-class score matrices (N x 6):
      1. S_damage_only: ZERO pre_* biome features (pure change/damage contrasts & cloud-masked V8 topology)
      2. S_full: Damage contrasts + gentle geographic priors (coast, urban edge, veg)
    Fixes Agent 2's PhysV4 bugs:
      - Removes post_lava_frac & post_red_excess_p99 from Fire (triggers terracotta roofs / Volcano lava!)
      - Uses V8 cloud-free / denoised patch anomaly stats instead of unmasked Reg4 peak_to_med
    """
    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    v8_p2m = df["v8_anom_max"].values / (df["v8_anom_mean"].values + 1e-4)
    z_v8_p2m = (v8_p2m - v8_p2m.mean()) / (v8_p2m.std() + 1e-8)

    # Pure damage-only signatures (ZERO pre_* biome cols!)
    d_eq   = (1.1 * z("v8_anom_r_gyr") + 1.0 * z("reg4_post_patch_disp") + 0.7 * z("v8_anom_mean")
              - 0.9 * z_v8_p2m - 0.8 * z("v8_anom_core15") - 0.8 * z("water_contrast") - 0.6 * z("char_contrast")) / 5.9
    d_expl = (1.3 * z_v8_p2m + 1.2 * z("v8_anom_core15") - 1.1 * z("v8_anom_r_gyr")
              + 0.9 * z("char_contrast") - 0.7 * z("water_contrast") - 0.7 * z("ash_contrast")) / 5.9
    d_fire = (1.4 * z("char_contrast") + 1.1 * z("delta_char_frac") - 1.2 * z("exg_contrast")
              - 1.0 * z("delta_exg_mean") - 0.8 * z("delta_L_mean") - 0.8 * z("ash_contrast") - 0.7 * z("water_contrast")) / 7.0
    d_hurr = (-1.3 * z("exg_contrast") - 1.0 * z("delta_exg_mean") + 1.0 * z("water_contrast")
              + 0.9 * z("delta_mud_water_frac") + 0.7 * z("v8_anom_r_gyr") - 0.9 * z("char_contrast") - 0.7 * z("ash_contrast")) / 6.5
    d_tsun = (1.3 * z("water_contrast") + 1.2 * z("delta_water_frac") + 1.0 * z("reg4_post_patch_disp")
              + 0.8 * z("delta_mud_water_frac") + 0.6 * z("v8_anom_mean") - 0.7 * z("ash_contrast")) / 5.6
    d_volc = (1.4 * z("ash_contrast") + 1.2 * z("delta_ash_frac") - 1.1 * z("delta_chroma_mean")
              - 0.9 * z("delta_sat_mean") + 1.0 * z("reg4_delta_local_smooth") - 1.1 * z("reg4_post_patch_disp")
              - 0.8 * z("char_contrast")) / 7.5
    S_dmg = np.column_stack([d_eq, d_expl, d_fire, d_hurr, d_tsun, d_volc])

    # Gentle geographic context (only 35% weight when fused with epicenter damage!)
    g_eq   = (1.4 * z("pre_edge_mean") + 0.8 * z("pre_high_tex_frac") - 0.8 * z("pre_water_frac") - 0.8 * z("pre_coast_edge_frac") - 0.5 * z("pre_veg_frac")) / 4.3
    g_expl = (1.1 * z("pre_edge_mean") - 0.9 * z("pre_veg_frac") - 1.0 * z("pre_water_frac") - 0.8 * z("pre_border_water_frac")) / 3.8
    g_fire = (0.7 * z("pre_veg_frac") - 1.0 * z("pre_water_frac") - 1.0 * z("pre_border_water_frac") - 0.6 * z("pre_edge_mean")) / 3.3
    g_hurr = (1.2 * z("pre_veg_frac") + 1.0 * z("pre_exg_mean") - 0.7 * z("pre_edge_mean")) / 2.9
    g_tsun = (1.2 * z("pre_water_frac") + 1.2 * z("pre_border_water_frac") + 1.2 * z("pre_coast_edge_frac")) / 3.6
    g_volc = (-0.8 * z("pre_veg_frac") - 1.1 * z("pre_water_frac") - 1.1 * z("pre_border_water_frac")) / 3.0
    S_geo = np.column_stack([g_eq, g_expl, g_fire, g_hurr, g_tsun, g_volc])

    S_dmg = (S_dmg - S_dmg.mean(0)) / (S_dmg.std(0) + 1e-8)
    S_geo = (S_geo - S_geo.mean(0)) / (S_geo.std(0) + 1e-8)
    return S_dmg, 0.65 * S_dmg + 0.35 * S_geo


def score_communities_epicenter(comm_labels: np.ndarray, saliency: np.ndarray, clean_mask: np.ndarray,
                                S_mat: np.ndarray, top_frac: float = 0.15):
    """
    For each community c:
      C_epi[c]    = mean S_mat on cleanest top-15% high-change epicenter tiles in c
      C_intact[c] = mean S_mat on bottom-50% intact tiles in c
      Delta[c]    = C_epi[c] - C_intact[c]  (pure epicenter-vs-intact SNR lift!)
    """
    comms = np.unique(comm_labels)
    K = len(comms)
    C_epi = np.zeros((K, 6), dtype=np.float64)
    C_bot = np.zeros((K, 6), dtype=np.float64)
    epi_indices = {}
    r_w = np.zeros(K, dtype=np.float64)

    for ci, c in enumerate(comms):
        idx = np.where(comm_labels == c)[0]
        r_w[ci] = len(idx) / len(comm_labels)
        # Prefer clean tiles; fallback to all tiles in c if fewer than 8 clean tiles
        idx_cln = idx[clean_mask[idx]]
        pool = idx_cln if len(idx_cln) >= 8 else idx
        n_epi = max(5, int(np.ceil(len(pool) * top_frac)))
        order = np.argsort(saliency[pool])[::-1]
        epi_idx = pool[order[:n_epi]]
        bot_idx = idx[np.argsort(saliency[idx])[:max(5, len(idx) // 2)]]
        epi_indices[ci] = epi_idx
        C_epi[ci] = S_mat[epi_idx].mean(axis=0)
        C_bot[ci] = S_mat[bot_idx].mean(axis=0)

    r_w /= r_w.sum()
    return comms, r_w, C_epi, C_bot, epi_indices


def main():
    ref = pd.read_csv(DATA / "raw_task2/sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    st8 = pd.read_parquet(EMB8 / "sat_v8_patch_stats.parquet")
    r4p = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id").merge(st8, on="Id").merge(r4p, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values
    exp05_int = np.array([CLASSES.index(c) for c in exp05])
    exp22_k6v = pd.read_csv(SUB_DIR / "exp22c_v2_k6_volcsplit.csv")["Phenomenon"].values
    exp22_int = np.array([CLASSES.index(c) for c in exp22_k6v])

    # Load PURE clean representations: V8 LoRA-24 [pre, post] + Reg4_pre (ZERO corrupted frozen post!)
    v8_p = normalize(np.load(EMB8 / "sat_v8_pre_cls.npy").astype(np.float32))
    v8_q = normalize(np.load(EMB8 / "sat_v8_post_cls.npy").astype(np.float32))
    v8_imp = normalize(np.load(EMB8 / "sat_v8_impact_top20.npy").astype(np.float32))
    v8_pm = normalize(np.load(EMB8 / "sat_v8_pre_matched20.npy").astype(np.float32))
    r4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    sw_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))

    # Event-graph embedding (NO double-PCA, direct L2-concat of V8 pre/post + clean Reg4_pre)
    X_event = normalize(np.hstack([1.2 * v8_p, 1.2 * v8_q, 0.9 * r4_p])).astype(np.float32)

    # Damage saliency per tile (for Epicenter-Only selection)
    v8_chg_norm = np.linalg.norm(v8_imp - v8_pm, axis=1)
    z_chg = (v8_chg_norm - v8_chg_norm.mean()) / (v8_chg_norm.std() + 1e-8)
    z_am = (df["v8_anom_mean"].values - df["v8_anom_mean"].values.mean()) / (df["v8_anom_mean"].values.std() + 1e-8)
    saliency = 0.65 * z_chg + 0.35 * z_am
    clean_mask = (df["post_cloud_frac"].values < 0.08) & (np.abs(df["delta_L_mean"].values) < 15.0) & (df["post_clip_low"].values < 0.05)
    print(f"Clean epicenter pool: {clean_mask.sum()}/3180 ({clean_mask.mean()*100:.1f}%)")

    # Build mutual-kNN graph & sweep Louvain resolution gamma to find natural ~15-35 event communities
    W = build_mutual_knn_graph(X_event, k=20, gamma=6.0)
    print("\n=== STAGE 1: LOUVAIN EVENT-COMMUNITY DISCOVERY ===")
    best_res, best_comm = None, None
    for res in [1.0, 1.5, 2.0, 2.5, 3.0]:
        comm, Q = louvain_modularity(W, resolution=res, seed=SEED)
        vc = np.bincount(comm)
        n_big = int((vc >= 20).sum())
        eta_n = anova_eta2(df["post_noise_med"].values, comm)
        eta_cl = anova_eta2(df["post_cloud_frac"].values, comm)
        eta_dl = anova_eta2(df["delta_L_mean"].values, comm)
        print(f"  res={res:.1f} | K_total={len(vc):2d} (K>=20: {n_big:2d}) | Q={Q:.4f} | top8 sizes={sorted(vc.tolist(), reverse=True)[:8]} | eta2(n/cl/dL)={eta_n:.4f}/{eta_cl:.4f}/{eta_dl:.4f}")
        if 14 <= n_big <= 35 and best_comm is None:
            best_res, best_comm = res, comm

    if best_comm is None:
        best_res = 2.0
        best_comm, _ = louvain_modularity(W, resolution=best_res, seed=SEED)

    # Merge tiny communities (<15 tiles) into their nearest large community centroid in X_event
    vc = np.bincount(best_comm)
    big_ids = np.where(vc >= 15)[0]
    cents = normalize(np.vstack([X_event[best_comm == c].mean(0) for c in big_ids]))
    comm_clean = best_comm.copy()
    for c in np.where(vc < 15)[0]:
        m = best_comm == c
        nearest = big_ids[np.argmax(X_event[m] @ cents.T, axis=1)]
        comm_clean[m] = nearest
    _, comm_clean = np.unique(comm_clean, return_inverse=True)
    K_ev = int(comm_clean.max()) + 1
    print(f"\n[SELECTED] res={best_res:.1f} -> K_events={K_ev} clean geographic event communities | sizes={sorted(np.bincount(comm_clean).tolist(), reverse=True)}")

    # STAGE 2: Epicenter-Only Attribution (C_epi vs C_epi - C_bot) & Biome-Ablation Test
    S_dmg, S_full = compute_phys_v5_epicenter(df)
    _, r_w, C_epi_full, C_bot_full, epi_idx = score_communities_epicenter(comm_clean, saliency, clean_mask, S_full, top_frac=0.15)
    _, _, C_epi_dmg, C_bot_dmg, _ = score_communities_epicenter(comm_clean, saliency, clean_mask, S_dmg, top_frac=0.15)

    # Pure damage delta = C_epi_dmg - C_bot_dmg; Full = 0.50 * (C_epi_dmg - C_bot_dmg) + 0.50 * C_epi_full
    Delta_dmg = C_epi_dmg - C_bot_dmg
    Delta_dmg_z = (Delta_dmg - Delta_dmg.mean(0)) / (Delta_dmg.std(0) + 1e-8)
    C_epi_full_z = (C_epi_full - C_epi_full.mean(0)) / (C_epi_full.std(0) + 1e-8)
    Score_full = 0.50 * Delta_dmg_z + 0.50 * C_epi_full_z

    # Gentle prior (ONLY Earthquake ~22% anchored; other 5 classes uniform 15.6% each -> NO 5 guessed priors!)
    unbiased_prior = np.array([0.22, 0.156, 0.156, 0.156, 0.156, 0.156], dtype=np.float64)

    P_full = sinkhorn_knopp(-Score_full, r_w, unbiased_prior, reg=0.08, n_iter=300)
    ev_cls_full = P_full.argmax(axis=1)
    y_full = ev_cls_full[comm_clean]

    P_dmg = sinkhorn_knopp(-Delta_dmg_z, r_w, unbiased_prior, reg=0.08, n_iter=300)
    ev_cls_dmg = P_dmg.argmax(axis=1)
    y_dmg = ev_cls_dmg[comm_clean]

    # STAGE 3: ALL 4 STRICT OFFLINE FALSIFICATION GATES
    print("\n=== STAGE 3: 4 STRICT OFFLINE FALSIFICATION GATES ===")
    # Gate 1: 50/50 Epicenter Split Agreement (10 random splits per community)
    rng = np.random.RandomState(SEED)
    split_agrees = []
    for t in range(10):
        C_h1 = np.zeros((K_ev, 6))
        C_h2 = np.zeros((K_ev, 6))
        for ci in range(K_ev):
            ei = epi_idx[ci].copy()
            rng.shuffle(ei)
            mid = max(2, len(ei) // 2)
            C_h1[ci] = S_full[ei[:mid]].mean(0)
            C_h2[ci] = S_full[ei[mid:]].mean(0) if len(ei) > mid else C_h1[ci]
        # Top-1 agreement of standardized community scores
        s1 = ((C_h1 - C_h1.mean(0)) / (C_h1.std(0) + 1e-8)).argmax(1)
        s2 = ((C_h2 - C_h2.mean(0)) / (C_h2.std(0) + 1e-8)).argmax(1)
        split_agrees.append(float((s1 == s2).mean()))
    gate1_split = float(np.mean(split_agrees))

    # Gate 2: Epicenter-vs-Intact SNR Lift (mean C_epi - C_bot on assigned class)
    snr_per_cls = {}
    for cls_i, cname in enumerate(CLASSES):
        ev_m = np.where(ev_cls_full == cls_i)[0]
        snr_per_cls[cname] = round(float(Delta_dmg[ev_m, cls_i].mean()), 3) if len(ev_m) > 0 else 0.0
    gate2_snr = float(np.mean(list(snr_per_cls.values())))

    # Gate 3: Synthetic Corruption Zero-Leak
    etas = {c: round(anova_eta2(df[c].fillna(0).values, y_full), 4)
            for c in ["post_noise_med", "post_clip_low", "delta_L_mean", "post_cloud_frac", "blur_post_low_hf"]}

    # Gate 4: Biome-Ablation Invariance (Score_full vs pure Delta_dmg_z with ZERO pre_* cols!)
    gate4_ev_agree = float((ev_cls_full == ev_cls_dmg).mean())
    gate4_tile_ari = float(adjusted_rand_score(y_full, y_dmg))

    print(f"  [Gate 1] 50/50 Epicenter Split Agreement : {gate1_split*100:.1f}% (target >85%)")
    print(f"  [Gate 2] Epicenter-vs-Intact SNR Lift    : mean={gate2_snr:+.3f} sigma | per-class={snr_per_cls}")
    print(f"  [Gate 3] Synthetic Corruption eta2       : {etas}")
    print(f"  [Gate 4] Biome-Ablation Invariance       : event_agree={gate4_ev_agree*100:.1f}% | tile_ARI={gate4_tile_ari:.4f}")

    # Full Audit Metrics
    X_pre_ref = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v8_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(r4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(sw_p)),
    ])).astype(np.float32)
    pre_ari = eval_pre_only_blindness(y_full, X_pre_ref)["pre_only_ari"]
    bb_spaces = {
        "V8": normalize(np.hstack([v8_p, v8_q])),
        "Reg4": normalize(np.hstack([r4_p, normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))])),
        "Swin": normalize(np.hstack([sw_p, normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))])),
    }
    lobo = eval_lobo_change_lift(y_full, bb_spaces, k=15)
    vc_cls = pd.Series(y_full).value_counts(normalize=True)
    pcts = {CLASSES[i]: round(float(vc_cls.get(i, 0.0) * 100), 2) for i in range(6)}
    ent = -sum(p * np.log(p + 1e-12) for p in vc_cls.values) / np.log(6.0)

    print(f"\n=== EXP-23 FULL AUDIT ===")
    print(f"  LOBO_Lift={lobo['mean_lift']:.3f} {lobo} | PRE_ARI={pre_ari:.4f} | NormEnt={ent:.4f}")
    print(f"  ARI_vs_EXP05={adjusted_rand_score(exp05_int, y_full):.4f} | ARI_vs_22Cv2_K6V={adjusted_rand_score(exp22_int, y_full):.4f}")
    print(f"  Class %: {pcts}")

    audit_cols = ["pre_edge_mean", "pre_veg_frac", "pre_water_frac", "pre_coast_edge_frac", "char_contrast", "ash_contrast", "water_contrast", "exg_contrast", "v8_anom_mean", "v8_anom_r_gyr", "reg4_post_patch_disp"]
    Z_aud = (df[audit_cols] - df[audit_cols].mean()) / (df[audit_cols].std() + 1e-8)
    Z_aud["cls"] = [CLASSES[i] for i in y_full]
    print("\n  EXP-23 Class Z-score Profile (ALL 3180):")
    print(Z_aud.groupby("cls")[audit_cols].mean().round(2).to_string())
    print("\n  Crosstab vs EXP-05:")
    print(pd.crosstab(pd.Series([CLASSES[i] for i in y_full], name="EXP23"), pd.Series(exp05, name="EXP05")).to_string())

    sub_p = SUB_DIR / "exp23_event_graph_epicenter.csv"
    pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y_full]}).to_csv(sub_p, index=False)
    v = verify_submission(sub_p)

    meta = {
        "K_events": K_ev, "louvain_res": best_res,
        "gate1_split_agree": round(gate1_split, 4),
        "gate2_snr_mean": round(gate2_snr, 4), "gate2_snr_per_cls": snr_per_cls,
        "gate3_etas": etas,
        "gate4_biome_ablation_ev_agree": round(gate4_ev_agree, 4), "gate4_tile_ari": round(gate4_tile_ari, 4),
        "lobo": lobo, "pre_ari": pre_ari, "norm_ent": round(float(ent), 4),
        "ari_exp05": round(float(adjusted_rand_score(exp05_int, y_full)), 4),
        "ari_22cv2_k6v": round(float(adjusted_rand_score(exp22_int, y_full)), 4),
        "pcts": pcts, "md5": v["md5"],
    }
    joblib.dump({"comm_clean": comm_clean, "ev_cls_full": ev_cls_full, "ev_cls_dmg": ev_cls_dmg, "X_event": X_event, "W": W}, CKPT_DIR / "exp23_model.joblib")
    (CKPT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[SAVED] {CKPT_DIR / 'exp23_model.joblib'} & meta.json")


if __name__ == "__main__":
    main()
