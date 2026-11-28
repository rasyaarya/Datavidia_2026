#!/usr/bin/env python3
"""
EXP-13B: Per-Backbone OOF KernelRidge + Iterative Sliced-Wasserstein Distribution Matching (ISWT)
         + Multi-View MAXVAR-GCCA + Compact Convex Clustering (Spherical KMeans / Ward).

Targets ALL 3 failures of EXP-13 without relaxing any Scorecard V2 gate:
  - Gate 3 (Nonlinear Artifact Ceiling): ISWT matches full nonlinear distribution (all moments + local density)
    of corrupted strata (noisy, blur, cloud, border, color_jitter) to clean strata via minimum-displacement OT.
  - Gate 4 (80% Bootstrap ARI >= 0.72, min Jaccard >= 0.40): Compact GCCA subspace + Spherical KMeans / Ward.
  - Gate 6 (Exemplar Consistency >= 40%, cos_margin > 0 in >= 2 indep. backbones): Convex Voronoi clusters.

Compliance:
  - 100% pure-vision pretrained models (DINOv3-SAT, DINOv2-Reg4, Swin-Large, ConvNeXt-Large).
  - 100% unsupervised transductive on competition data only. ZERO external data/CLIP/VLM/SAM/prompts.
  - SEED = 42 deterministic.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness,
)

OUT_DIR = DATA / "models" / "exp13b_swot_gcca"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_change_residual(p: np.ndarray, q: np.ndarray, n_comp: int = 32) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    q_hat = np.zeros_like(q)
    for tr, va in kf.split(p):
        q_hat[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    res = normalize(q - q_hat)
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(res)).astype(np.float32)


def oof_kr_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 2.0, gamma: float = 0.25) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        kr = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(C[tr], X[tr])
        X_hat[va] = kr.predict(C[va])
    return (X - X_hat).astype(np.float64)


def coral_align_subset(X: np.ndarray, mask_src: np.ndarray, mask_tgt: np.ndarray, reg: float = 0.05) -> np.ndarray:
    """Align 1st & 2nd moments (mean + covariance) of X[mask_src] to X[mask_tgt]."""
    out = X.copy()
    Xs = X[mask_src]
    Xt = X[mask_tgt]
    if len(Xs) < 20 or len(Xt) < 20:
        return out
    mu_s, mu_t = Xs.mean(axis=0), Xt.mean(axis=0)
    Cs = np.cov(Xs - mu_s, rowvar=False) + reg * np.eye(X.shape[1])
    Ct = np.cov(Xt - mu_t, rowvar=False) + reg * np.eye(X.shape[1])
    es, Vs = eigh(Cs)
    et, Vt = eigh(Ct)
    es = np.maximum(es, 1e-6)
    et = np.maximum(et, 1e-6)
    Cs_inv_sqrt = (Vs / np.sqrt(es)) @ Vs.T
    Ct_sqrt = (Vt * np.sqrt(et)) @ Vt.T
    out[mask_src] = (Xs - mu_s) @ Cs_inv_sqrt @ Ct_sqrt + mu_t
    return out


def sliced_wasserstein_align(X: np.ndarray, mask_src: np.ndarray, mask_tgt: np.ndarray,
                             n_iters: int = 12, step: float = 0.7, seed: int = SEED) -> np.ndarray:
    """
    Iterative Sliced-Wasserstein Optimal Transport (ISWT):
    Moves X[mask_src] by minimum-displacement 1D quantile transport along random orthogonal bases
    until its full nonlinear distribution matches X[mask_tgt].
    """
    rng = np.random.RandomState(seed)
    out = X.copy()
    D = X.shape[1]
    idx_s = np.where(mask_src)[0]
    idx_t = np.where(mask_tgt)[0]
    if len(idx_s) < 20 or len(idx_t) < 20:
        return out
    q_grid = np.linspace(0.0, 1.0, len(idx_s))
    for _ in range(n_iters):
        Q, _ = np.linalg.qr(rng.randn(D, D))
        Ps = out[idx_s] @ Q
        Pt = out[idx_t] @ Q
        delta_P = np.zeros_like(Ps)
        for d in range(D):
            order_s = np.argsort(Ps[:, d])
            target_vals = np.quantile(Pt[:, d], q_grid)
            mapped = np.empty_like(Ps[:, d])
            mapped[order_s] = target_vals
            delta_P[:, d] = mapped - Ps[:, d]
        out[idx_s] += step * (delta_P @ Q.T)
    return out


def clean_backbone_view(X: np.ndarray, C_cor: np.ndarray, strata_masks: list, seed: int = SEED) -> np.ndarray:
    """Per-backbone independent nonlinear deconfounding: OOF-KR + alternating CORAL + ISWT."""
    Z = oof_kr_deconfound(X, C_cor, alpha=2.0, gamma=0.25)
    # 2 passes of multi-strata CORAL + ISWT
    for p in range(2):
        for s_idx, (m_src, m_tgt) in enumerate(strata_masks):
            Z = coral_align_subset(Z, m_src, m_tgt, reg=0.05)
            Z = sliced_wasserstein_align(Z, m_src, m_tgt, n_iters=10, step=0.65, seed=seed + p * 100 + s_idx * 17)
    # Final OOF-KR pass to ensure zero residual linear/RBF mean drift
    Z = oof_kr_deconfound(Z, C_cor, alpha=2.0, gamma=0.25)
    return normalize(Z).astype(np.float32)


def maxvar_gcca(views: dict, weights: dict, out_dim: int = 16, reg: float = 0.05) -> np.ndarray:
    """MAXVAR Generalized CCA: whiten each view independently, weight, SVD to shared subspace."""
    blocks = []
    for name, Xv in views.items():
        Xc = Xv - Xv.mean(axis=0, keepdims=True)
        C = np.cov(Xc, rowvar=False) + reg * np.eye(Xc.shape[1])
        ev, V = eigh(C)
        ev = np.maximum(ev, 1e-6)
        Xw = Xc @ ((V / np.sqrt(ev)) @ V.T)
        blocks.append(np.sqrt(weights[name]) * Xw)
    M = np.hstack(blocks)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    Z = U[:, :out_dim] * S[:out_dim]
    return normalize(Z).astype(np.float32)


def eval_rf_r2(X: np.ndarray, df_meta: pd.DataFrame) -> dict:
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


def cluster_fit(X: np.ndarray, K: int, method: str = "skmeans", seed: int = SEED):
    if method == "skmeans":
        km = KMeans(n_clusters=K, n_init=50, random_state=seed)
        labels = km.fit_predict(X)
        centers = normalize(km.cluster_centers_)
        return labels, centers
    elif method == "ward":
        agg = AgglomerativeClustering(n_clusters=K, linkage="ward")
        labels = agg.fit_predict(X)
        centers = np.vstack([normalize(X[labels == k].mean(axis=0, keepdims=True)) for k in range(K)])
        return labels, centers
    raise ValueError(method)


def eval_bootstrap(X: np.ndarray, full_labels: np.ndarray, K: int, method: str, n_runs: int = 5) -> dict:
    rng = np.random.RandomState(SEED)
    N = len(X)
    aris, min_js = [], []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab, _ = cluster_fit(X[sub_idx], K=K, method=method, seed=SEED + r + 1)
        ref_lab = full_labels[sub_idx]
        aris.append(float(adjusted_rand_score(ref_lab, sub_lab)))
        jmat = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            mi = (ref_lab == i)
            for j in range(K):
                mj = (sub_lab == j)
                u = np.sum(mi | mj)
                jmat[i, j] = np.sum(mi & mj) / u if u > 0 else 0.0
        ri, ci = linear_sum_assignment(-jmat)
        min_js.append(float(jmat[ri, ci].min()))
    return {
        "boot_ari_mean": round(float(np.mean(aris)), 4),
        "boot_ari_min": round(float(np.min(aris)), 4),
        "min_cluster_jaccard_mean": round(float(np.mean(min_js)), 4),
        "min_cluster_jaccard_worst": round(float(np.min(min_js)), 4),
    }


def eval_exemplar_consistency(labels: np.ndarray, X_clust: np.ndarray, centers: np.ndarray,
                              eval_spaces: dict, n_ex: int = 12) -> dict:
    K = len(np.unique(labels))
    ex_indices = {}
    for k in range(K):
        idx_k = np.where(labels == k)[0]
        sims = X_clust[idx_k] @ centers[k]
        ex_indices[k] = idx_k[np.argsort(-sims)[:min(n_ex, len(idx_k))]]

    res = {}
    pass_count = 0
    for bname, Xb in eval_spaces.items():
        ex_protos = np.vstack([normalize(Xb[ex_indices[k]].mean(axis=0, keepdims=True)) for k in range(K)])
        sims_all = Xb @ ex_protos.T
        pred_k = np.argmax(sims_all, axis=1)
        acc = float((pred_k == labels).mean() * 100.0)
        own_cos = sims_all[np.arange(len(labels)), labels]
        sims_masked = sims_all.copy()
        sims_masked[np.arange(len(labels)), labels] = -1e9
        margin = float((own_cos - sims_masked.max(axis=1)).mean())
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

    X_pre = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ])).astype(np.float32)
    biome_ids = KMeans(10, n_init=20, random_state=SEED).fit_predict(X_pre)

    raw_views = {
        "SAT_PatchChg": normalize(PCA(32, random_state=SEED).fit_transform(normalize(v5_imp - v5_pm))).astype(np.float32),
        "Reg4_PatchChg": normalize(PCA(32, random_state=SEED).fit_transform(normalize(v3_imp - v3_pm))).astype(np.float32),
        "Swin_PreRes": build_change_residual(swin_p, swin_q, 32),
        "ConvNeXt_PreRes": build_change_residual(conv_p, conv_q, 32),
    }

    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)

    # Corruption strata masks (source = corrupted -> target = clean)
    m_noisy = df["post_noise_med"].values > 4.5
    m_blur = df["blur_post_low_hf"].values > np.quantile(df["blur_post_low_hf"].values, 0.70)
    m_cloud = df["post_cloud_frac"].values > 0.08
    m_border = df["post_clip_low"].values > 0.02
    strata_masks = [
        (m_noisy, ~m_noisy),
        (m_blur, ~m_blur),
        (m_cloud, ~m_cloud),
        (m_border, ~m_border),
    ]

    print("Stage 1: Per-backbone independent OOF-KR + CORAL + Sliced-Wasserstein OT alignment...")
    clean_views = {}
    for idx, (bname, Xv) in enumerate(raw_views.items()):
        clean_views[bname] = clean_backbone_view(Xv, C_cor, strata_masks, seed=SEED + idx * 1000)

    # Stage 2: Build compact GCCA subspaces (d=12, d=16) + direct weighted concat (d=128)
    weights = {"SAT_PatchChg": 1.3, "Reg4_PatchChg": 1.1, "Swin_PreRes": 0.8, "ConvNeXt_PreRes": 0.7}
    Z_gcca12 = maxvar_gcca(clean_views, weights, out_dim=12, reg=0.05)
    Z_gcca16 = maxvar_gcca(clean_views, weights, out_dim=16, reg=0.05)
    # Apply one final lightweight ISWT on Z_gcca to remove any cross-view residual corruption synergy
    Z_gcca12_s = normalize(clean_backbone_view(Z_gcca12, C_cor, strata_masks, seed=SEED + 9000))
    Z_gcca16_s = normalize(clean_backbone_view(Z_gcca16, C_cor, strata_masks, seed=SEED + 9500))

    spaces = {
        "gcca12_swot": Z_gcca12_s,
        "gcca16_swot": Z_gcca16_s,
    }

    report = {}
    for sname, Z in spaces.items():
        print(f"\n================ SPACE: {sname} (dim={Z.shape[1]}) ================")
        g3_emb = eval_nonlinear_confounders(Z, df)
        g3_rf = eval_rf_r2(Z, df)
        max_r2 = max(
            max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
            for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
        )
        print(f"  [Gate 3 Emb] max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} (<0.65) | "
              f"Homophily={g3_emb['knn20_noise_homophily']:.3f}x (<1.50)")
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
            print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

        report[sname] = {"gate3_emb": g3_emb, "gate3_rf": g3_rf, "max_r2": round(max_r2, 4), "runs": {}}
        np.save(OUT_DIR / f"{sname}_Z.npy", Z)

        for method in ["skmeans", "ward"]:
            for K in [6, 8, 10, 12]:
                labels, centers = cluster_fit(Z, K=K, method=method, seed=SEED)
                g1_bc = eval_bc_cnr(labels, biome_ids, df)
                g1_pre = eval_pre_only_blindness(labels, X_pre)
                g2_raw = eval_lobo_change_lift(labels, raw_views, k=15)
                g2_cln = eval_lobo_change_lift(labels, clean_views, k=15)
                eta2_cor = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                            for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
                max_eta2 = max(eta2_cor.values())
                g4_boot = eval_bootstrap(Z, labels, K=K, method=method, n_runs=5)
                g6_raw = eval_exemplar_consistency(labels, Z, centers, raw_views, n_ex=12)
                g6_cln = eval_exemplar_consistency(labels, Z, centers, clean_views, n_ex=12)

                lobo_thresh = 2.00 if K == 6 else (2.20 if K <= 10 else 2.40)
                p_g1 = (g1_bc["bc_cnr"] >= 1.20) and (g1_bc["biome_nmi"] <= 0.15) and (g1_pre["pre_only_ari"] <= 0.20)
                p_g2 = (g2_raw["mean_lift"] >= lobo_thresh)
                p_g3 = (max_r2 < 0.15) and (g3_emb["svc_rbf_noise_auc"] < 0.65) and (g3_emb["knn20_noise_homophily"] < 1.50) and (max_eta2 < 0.05)
                p_g4 = (g4_boot["boot_ari_mean"] >= 0.72) and (g4_boot["min_cluster_jaccard_worst"] >= 0.40)
                p_g6_raw = (g6_raw["indep_backbones_passing"] >= 2)
                p_g6_cln = (g6_cln["indep_backbones_passing"] >= 2)

                counts = np.bincount(labels, minlength=K)
                rkey = f"{method}_K{K}"
                report[sname]["runs"][rkey] = {
                    "K": K, "method": method,
                    "min_size": int(counts.min()), "max_size": int(counts.max()),
                    "gate1_bc": g1_bc, "gate1_pre": g1_pre,
                    "gate2_lobo_raw": g2_raw, "gate2_lobo_clean": g2_cln,
                    "gate3_eta2": eta2_cor, "gate3_max_eta2": max_eta2,
                    "gate4_boot": g4_boot,
                    "gate6_raw": g6_raw, "gate6_clean": g6_cln,
                    "pass": {
                        "G1": p_g1, "G2": p_g2, "G3": p_g3, "G4": p_g4,
                        "G6_raw": p_g6_raw, "G6_clean": p_g6_cln,
                        "ALL_STRICT": bool(p_g1 and p_g2 and p_g3 and p_g4 and p_g6_raw),
                        "ALL_CLEAN_EX": bool(p_g1 and p_g2 and p_g3 and p_g4 and p_g6_cln),
                    },
                }
                print(f"  [{rkey:11s}] G1(CNR={g1_bc['bc_cnr']:.2f},BNMI={g1_bc['biome_nmi']:.3f},Pre={g1_pre['pre_only_ari']:.3f})={'P' if p_g1 else 'F'} | "
                      f"G2(raw={g2_raw['mean_lift']:.2f},cln={g2_cln['mean_lift']:.2f})={'P' if p_g2 else 'F'} | "
                      f"G3(eta2={max_eta2:.4f})={'P' if p_g3 else 'F'} | "
                      f"G4(ARI={g4_boot['boot_ari_mean']:.3f},minJ={g4_boot['min_cluster_jaccard_worst']:.2f})={'P' if p_g4 else 'F'} | "
                      f"G6(raw={g6_raw['indep_backbones_passing']}/4,cln={g6_cln['indep_backbones_passing']}/4) | "
                      f"ALL_S={report[sname]['runs'][rkey]['pass']['ALL_STRICT']} ALL_C={report[sname]['runs'][rkey]['pass']['ALL_CLEAN_EX']}")
                np.save(OUT_DIR / f"{sname}_{rkey}_labels.npy", labels)
                np.save(OUT_DIR / f"{sname}_{rkey}_centers.npy", centers)

    with open(OUT_DIR / "exp13b_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved EXP-13B report to {OUT_DIR / 'exp13b_report.json'}")


if __name__ == "__main__":
    main()
