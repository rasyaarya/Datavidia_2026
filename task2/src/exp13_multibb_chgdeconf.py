#!/usr/bin/env python3
"""
EXP-13: Multi-Backbone Change-Residual + Nonlinear Deconfounding (MultiBB_ChgDeconf)
Evaluated strictly against ALL 6 Hard Gates of Scorecard V2 (metrics_v2.py).

Compliance:
  - 100% pure-vision pretrained models (DINOv3-SAT, DINOv2-Reg4, Swin-Large, ConvNeXt-Large).
  - ZERO external labeled data, ZERO CLIP/VLM/SAM/prompts, ZERO synthetic data, ZERO AI image viewing.
  - SEED = 42 deterministic.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness,
)

OUT_DIR = DATA / "models" / "exp13_multibb_chgdeconf"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_change_residual(p: np.ndarray, q: np.ndarray, n_comp: int = 32) -> np.ndarray:
    """5-fold OOF linear residual of post given pre (prevents in-sample over-subtraction)."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    q_hat = np.zeros_like(q)
    for tr, va in kf.split(p):
        q_hat[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    res = normalize(q - q_hat)
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(res)).astype(np.float32)


def oof_kr_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 2.0, gamma: float = 0.25) -> np.ndarray:
    """5-fold OOF KernelRidge RBF deconfounding to prevent in-sample memorization."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        kr = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(C[tr], X[tr])
        X_hat[va] = kr.predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


def spectral_embed(X: np.ndarray, K: int, n_nb: int = 20, gamma: float = 10.0) -> np.ndarray:
    N = len(X)
    nn = NearestNeighbors(n_neighbors=n_nb + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = np.repeat(np.arange(N), n_nb)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))
    S = D_inv @ W @ D_inv
    evals, evecs = eigsh(S, k=K, which="LA")
    U = normalize(evecs[:, np.argsort(evals)[::-1]].astype(np.float32))
    return U


def fit_spectral_kmeans(X: np.ndarray, K: int, n_nb: int = 20, gamma: float = 10.0, seed: int = SEED):
    U = spectral_embed(X, K=K, n_nb=n_nb, gamma=gamma)
    km = KMeans(n_clusters=K, n_init=30, random_state=seed)
    labels = km.fit_predict(U)
    return labels, U, km.cluster_centers_


def eval_rf_r2(X: np.ndarray, df_meta: pd.DataFrame) -> dict:
    """Gate 3 supplement: RandomForest 5-fold R^2 on top-24 PCA of X for all 5 corruptions."""
    Xp = PCA(min(24, X.shape[1]), random_state=SEED).fit_transform(X)
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        y = df_meta[col].fillna(0.0).values.astype(np.float64)
        pred = np.zeros_like(y)
        for tr, va in kf.split(Xp):
            rf = RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=10,
                                       n_jobs=-1, random_state=SEED)
            pred[va] = rf.fit(Xp[tr], y[tr]).predict(Xp[va])
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        out[col] = round(float(1.0 - np.sum((y - pred) ** 2) / ss_tot), 4)
    return out


def eval_bootstrap_stability(X: np.ndarray, full_labels: np.ndarray, K: int, n_nb: int = 20, gamma: float = 10.0, n_runs: int = 5) -> dict:
    """Gate 4: 80%-subsample bootstrap ARI + Hungarian-aligned per-cluster min Jaccard."""
    rng = np.random.RandomState(SEED)
    N = len(X)
    aris = []
    min_jaccards = []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab, _, _ = fit_spectral_kmeans(X[sub_idx], K=K, n_nb=n_nb, gamma=gamma, seed=SEED + r + 1)
        ref_lab = full_labels[sub_idx]
        aris.append(float(adjusted_rand_score(ref_lab, sub_lab)))
        # Hungarian alignment for per-cluster Jaccard
        jmat = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            mi = (ref_lab == i)
            for j in range(K):
                mj = (sub_lab == j)
                union = np.sum(mi | mj)
                jmat[i, j] = np.sum(mi & mj) / union if union > 0 else 0.0
        ri, ci = linear_sum_assignment(-jmat)
        min_jaccards.append(float(jmat[ri, ci].min()))
    return {
        "boot_ari_mean": round(float(np.mean(aris)), 4),
        "boot_ari_min": round(float(np.min(aris)), 4),
        "min_cluster_jaccard_mean": round(float(np.mean(min_jaccards)), 4),
        "min_cluster_jaccard_worst": round(float(np.min(min_jaccards)), 4),
    }


def eval_montage_exemplar_consistency(labels: np.ndarray, U: np.ndarray, centers: np.ndarray,
                                      change_spaces: dict, n_ex: int = 12) -> dict:
    """
    Gate 6: FAQ-#7 Montage Exemplar Consistency.
    For each cluster k, pick top-n_ex exemplars closest to spectral centroid in U.
    Then in each independent backbone space, check if cluster members are closer to
    their own cluster's exemplars than to any other cluster's exemplars.
    """
    K = len(np.unique(labels))
    ex_indices = {}
    for k in range(K):
        idx_k = np.where(labels == k)[0]
        sims = U[idx_k] @ normalize(centers[k:k+1])[0]
        order = np.argsort(-sims)[:min(n_ex, len(idx_k))]
        ex_indices[k] = idx_k[order]

    res = {}
    pass_count = 0
    for bname, Xb in change_spaces.items():
        # Prototype of each cluster from its n_ex montage exemplars only
        ex_protos = np.vstack([normalize(Xb[ex_indices[k]].mean(axis=0, keepdims=True)) for k in range(K)])
        sims_all = Xb @ ex_protos.T  # (N, K)
        pred_k = np.argmax(sims_all, axis=1)
        acc = float((pred_k == labels).mean() * 100.0)
        own_cos = sims_all[np.arange(len(labels)), labels]
        sims_masked = sims_all.copy()
        sims_masked[np.arange(len(labels)), labels] = -1e9
        best_other_cos = sims_masked.max(axis=1)
        margin = float((own_cos - best_other_cos).mean())
        ok = (acc >= 40.0) and (margin > 0.0)
        if ok:
            pass_count += 1
        res[bname] = {"nearest_ex_acc_pct": round(acc, 2), "cos_margin": round(margin, 4), "pass": ok}
    res["indep_backbones_passing"] = pass_count
    return res


def main():
    print("Loading metadata & 4-backbone embeddings...")
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)
    df["color_jitter_score"] = (
        (np.abs(df["delta_L_mean"]) / (np.abs(df["delta_L_mean"]).std() + 1e-8)) +
        (np.abs(df["delta_sat_mean"]) / (np.abs(df["delta_sat_mean"]).std() + 1e-8)) +
        (np.abs(df["delta_chroma_mean"]) / (np.abs(df["delta_chroma_mean"]).std() + 1e-8))
    ) / 3.0

    # Load 4 pure-vision backbones
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_imp = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32))
    v5_pm = normalize(np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))

    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    v3_imp = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32))
    v3_pm = normalize(np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))

    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    # Biome reference from PRE.JPG only (used for Gate 1 audit only, NEVER in X_chg)
    X_pre = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ])).astype(np.float32)
    biome_ids = KMeans(10, n_init=20, random_state=SEED).fit_predict(X_pre)

    # 4 independent pure-change residual views (ZERO static post_cls / pre_cls)
    v_sat = normalize(PCA(32, random_state=SEED).fit_transform(normalize(v5_imp - v5_pm))).astype(np.float32)
    v_reg = normalize(PCA(32, random_state=SEED).fit_transform(normalize(v3_imp - v3_pm))).astype(np.float32)
    v_swin = build_change_residual(swin_p, swin_q, 32)
    v_conv = build_change_residual(conv_p, conv_q, 32)
    change_spaces = {
        "SAT_PatchChg": v_sat,
        "Reg4_PatchChg": v_reg,
        "Swin_PreRes": v_swin,
        "ConvNeXt_PreRes": v_conv,
    }

    # Combine 4 pure-change views
    X_chg = normalize(np.hstack([1.2 * v_sat, 1.0 * v_reg, 0.8 * v_swin, 0.7 * v_conv]).astype(np.float32))

    # Confounder matrix (5 corruptions + pre_noise_med)
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)

    # Compare 3 embedding variants: raw X_chg, OOF-KR(alpha=2, gamma=0.25), OOF-KR(alpha=1, gamma=0.5)
    variants = {
        "raw_chg": X_chg,
        "oof_kr_a2_g025": oof_kr_deconfound(X_chg, C_cor, alpha=2.0, gamma=0.25),
        "oof_kr_a1_g050": oof_kr_deconfound(X_chg, C_cor, alpha=1.0, gamma=0.50),
    }

    all_reports = {}
    for vname, Xv in variants.items():
        print(f"\n================ VARIANT: {vname} ================")
        g3_emb = eval_nonlinear_confounders(Xv, df)
        g3_rf = eval_rf_r2(Xv, df)
        max_r2 = max(
            max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
            for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
        )
        print(f"  [Gate 3 Emb] max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} (<0.65) | "
              f"Homophily={g3_emb['knn20_noise_homophily']:.3f}x (<1.50)")
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
            print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

        all_reports[vname] = {"gate3_emb": g3_emb, "gate3_rf": g3_rf, "max_r2": round(max_r2, 4), "clusters": {}}

        for K in [12, 18, 24]:
            labels, U, centers = fit_spectral_kmeans(Xv, K=K, n_nb=20, gamma=10.0)
            g1_bc = eval_bc_cnr(labels, biome_ids, df)
            g1_pre = eval_pre_only_blindness(labels, X_pre)
            g2_lobo = eval_lobo_change_lift(labels, change_spaces, k=15)
            eta2_cor = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
            max_eta2 = max(eta2_cor.values())
            g4_boot = eval_bootstrap_stability(Xv, labels, K=K, n_nb=20, gamma=10.0, n_runs=5)
            g6_ex = eval_montage_exemplar_consistency(labels, U, centers, change_spaces, n_ex=12)

            # Gate pass checks (Gate 5 applies after 6-class mapping; here we check Gates 1, 2, 3, 4, 6)
            lobo_thresh = 3.50 if K >= 24 else (2.80 if K >= 18 else 2.40)
            p_g1 = (g1_bc["bc_cnr"] >= 1.20) and (g1_bc["biome_nmi"] <= 0.15) and (g1_pre["pre_only_ari"] <= 0.20)
            p_g2 = (g2_lobo["mean_lift"] >= lobo_thresh)
            p_g3 = (max_r2 < 0.15) and (g3_emb["svc_rbf_noise_auc"] < 0.65) and (g3_emb["knn20_noise_homophily"] < 1.50) and (max_eta2 < 0.05)
            p_g4 = (g4_boot["boot_ari_mean"] >= 0.72) and (g4_boot["min_cluster_jaccard_worst"] >= 0.40)
            p_g6 = (g6_ex["indep_backbones_passing"] >= 2)

            counts = np.bincount(labels, minlength=K)
            rep = {
                "K": K,
                "min_size": int(counts.min()),
                "max_size": int(counts.max()),
                "gate1_bc": g1_bc,
                "gate1_pre": g1_pre,
                "gate2_lobo": g2_lobo,
                "gate3_cluster_eta2": eta2_cor,
                "gate3_max_eta2": max_eta2,
                "gate4_boot": g4_boot,
                "gate6_exemplar": g6_ex,
                "gates_pass": {"G1": p_g1, "G2": p_g2, "G3": p_g3, "G4": p_g4, "G6": p_g6,
                               "ALL_5_PRE_MAP": bool(p_g1 and p_g2 and p_g3 and p_g4 and p_g6)},
            }
            all_reports[vname]["clusters"][f"K{K}"] = rep
            print(f"  [K={K:2d}] G1(CNR={g1_bc['bc_cnr']:.2f}, BNMI={g1_bc['biome_nmi']:.3f}, PreARI={g1_pre['pre_only_ari']:.3f})={'PASS' if p_g1 else 'FAIL'} | "
                  f"G2(LOBO={g2_lobo['mean_lift']:.2f})={'PASS' if p_g2 else 'FAIL'} | "
                  f"G3(maxEta2={max_eta2:.4f})={'PASS' if p_g3 else 'FAIL'} | "
                  f"G4(BootARI={g4_boot['boot_ari_mean']:.3f}, minJ={g4_boot['min_cluster_jaccard_worst']:.2f})={'PASS' if p_g4 else 'FAIL'} | "
                  f"G6(ExBB={g6_ex['indep_backbones_passing']}/4)={'PASS' if p_g6 else 'FAIL'} | "
                  f"ALL={rep['gates_pass']['ALL_5_PRE_MAP']}")

            # Save artifacts for each K of oof_kr variants so we can inspect/render if passing
            if vname != "raw_chg":
                np.save(OUT_DIR / f"{vname}_K{K}_labels.npy", labels)
                np.save(OUT_DIR / f"{vname}_K{K}_U.npy", U)
                np.save(OUT_DIR / f"{vname}_K{K}_centers.npy", centers)

    with open(OUT_DIR / "exp13_scorecard_v2_report.json", "w") as f:
        json.dump(all_reports, f, indent=2)
    print(f"\nSaved full Scorecard V2 report to {OUT_DIR / 'exp13_scorecard_v2_report.json'}")


if __name__ == "__main__":
    main()
