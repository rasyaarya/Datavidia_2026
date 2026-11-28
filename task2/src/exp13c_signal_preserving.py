#!/usr/bin/env python3
"""
EXP-13C: Signal-Preserving Multi-Backbone Change Deconfounding (Clean-Anchor kNN Projection + Variance-Preserving SVD).
Evaluated strictly against Scorecard V2.1 (including Signal Floor, Clean-only kNN overlap >= 0.65,
Two-Sided Anti-Homophily Bounds, and 10-run Bootstrap).

Key architectural fixes over EXP-13B:
  1. NO whitened MAXVAR-GCCA (which amplified noisy tail PCs of Swin/ConvNeXt).
     Instead: Variance-preserving weighted SVD keeping top signal directions.
  2. NO blind unconditional 4-strata ISWT (which scrambled 66% of clean neighbors and created anti-homophily).
     Instead: Clean-Anchor kNN Projection — clean images stay anchored (beta=0), while corrupted images
     are pulled softly toward their nearest CLEAN semantic neighbors in the OOF-KR residualized space.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness, eval_signal_floor, eval_clean_knn_overlap,
)

OUT_DIR = DATA / "models" / "exp13c_signal_preserving"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_change_residual(p: np.ndarray, q: np.ndarray, n_comp: int = 32) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    q_hat = np.zeros_like(q)
    for tr, va in kf.split(p):
        q_hat[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    res = normalize(q - q_hat)
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(res)).astype(np.float32)


def oof_kr_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 3.0, gamma: float = 0.20) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        kr = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(C[tr], X[tr])
        X_hat[va] = kr.predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


def clean_anchor_projection(X: np.ndarray, clean_mask: np.ndarray, severity: np.ndarray,
                            k: int = 15, max_beta: float = 0.65, temp: float = 0.15) -> np.ndarray:
    """
    Clean-Anchor kNN Projection:
      - Clean images (clean_mask == True) have beta = 0 (ZERO neighborhood distortion).
      - Corrupted images are blended toward the softmax-weighted mean of their top-k
        nearest CLEAN neighbors in X, with weight beta = max_beta * severity in [0, max_beta].
    """
    Z = X.copy().astype(np.float64)
    idx_clean = np.where(clean_mask)[0]
    idx_cor = np.where(~clean_mask)[0]
    X_clean = Z[idx_clean]

    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X_clean)
    dists, nb_local = nn.kneighbors(Z[idx_cor])
    sims = 1.0 - dists
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / temp)
    w /= w.sum(axis=1, keepdims=True)
    # Weighted mean of clean neighbors for each corrupted sample
    clean_bar = np.einsum("ij,ijd->id", w, X_clean[nb_local])
    clean_bar = normalize(clean_bar)

    betas = (max_beta * np.clip(severity[idx_cor], 0.0, 1.0))[:, None]
    Z[idx_cor] = (1.0 - betas) * Z[idx_cor] + betas * clean_bar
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


def eval_bootstrap_10(X: np.ndarray, full_labels: np.ndarray, K: int, n_runs: int = 10) -> dict:
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris, min_js = [], []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=30, random_state=SEED + r + 1).fit_predict(X[sub_idx])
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

    # Variance-preserving weighted concatenation (NO whitening of tail PCs!)
    X_raw_128 = normalize(np.hstack([
        1.3 * raw_views["SAT_PatchChg"],
        1.1 * raw_views["Reg4_PatchChg"],
        0.7 * raw_views["Swin_PreRes"],
        0.6 * raw_views["ConvNeXt_PreRes"],
    ]).astype(np.float32))

    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)

    # Strict clean mask (same definition as red-team audit: n=935, 29.4%)
    m_noisy = df["post_noise_med"].values > 4.5
    m_blur = df["blur_post_low_hf"].values > np.quantile(df["blur_post_low_hf"].values, 0.70)
    m_cloud = df["post_cloud_frac"].values > 0.08
    m_border = df["post_clip_low"].values > 0.02
    clean_strict = ~(m_noisy | m_blur | m_cloud | m_border)

    # Anchor mask for Clean-Anchor Projection (low noise, low cloud, low blur, low border)
    # Continuous severity score in [0, 1] for corrupted samples
    s_noise = np.clip((df["post_noise_med"].values - 3.5) / 6.0, 0.0, 1.0)
    q70_blur = np.quantile(df["blur_post_low_hf"].values, 0.70)
    q95_blur = np.quantile(df["blur_post_low_hf"].values, 0.95)
    s_blur = np.clip((df["blur_post_low_hf"].values - q70_blur) / (q95_blur - q70_blur + 1e-8), 0.0, 1.0)
    s_cloud = np.clip((df["post_cloud_frac"].values - 0.05) / 0.25, 0.0, 1.0)
    s_border = np.clip((df["post_clip_low"].values - 0.01) / 0.15, 0.0, 1.0)
    severity = np.maximum.reduce([s_noise, s_blur, s_cloud, s_border])
    severity[clean_strict] = 0.0

    # Step 1: OOF KernelRidge on 128D (proven to keep Clean kNN overlap ~ 0.693 and strong char/ash/d4_anom)
    X_kr_128 = oof_kr_deconfound(X_raw_128, C_cor, alpha=3.0, gamma=0.20)
    # Variance-preserving PCA to 24D (keeps natural singular values, NO whitening!)
    X_kr_24 = normalize(PCA(24, random_state=SEED).fit_transform(X_kr_128)).astype(np.float32)

    # Step 2: Clean-Anchor kNN Projection variants
    X_ca_soft_128 = clean_anchor_projection(X_kr_128, clean_strict, severity, k=15, max_beta=0.65, temp=0.15)
    X_ca_med_128 = clean_anchor_projection(X_kr_128, clean_strict, severity, k=20, max_beta=0.85, temp=0.15)
    X_ca_med_24 = normalize(PCA(24, random_state=SEED).fit_transform(X_ca_med_128)).astype(np.float32)

    # Also test full-anchor pull (beta=0.90 on any non-clean sample) + 24D
    sev_full = np.where(clean_strict, 0.0, np.maximum(severity, 0.60))
    X_ca_strong_128 = clean_anchor_projection(X_kr_128, clean_strict, sev_full, k=20, max_beta=0.90, temp=0.15)
    X_ca_strong_24 = normalize(PCA(24, random_state=SEED).fit_transform(X_ca_strong_128)).astype(np.float32)

    variants = {
        "V1_kr_only_24": X_kr_24,
        "V2_ca_soft_128": X_ca_soft_128,
        "V3_ca_med_24": X_ca_med_24,
        "V4_ca_strong_24": X_ca_strong_24,
    }

    report = {}
    for vname, Z in variants.items():
        print(f"\n================ VARIANT: {vname} (dim={Z.shape[1]}) ================")
        g1_sig = eval_signal_floor(Z, df)
        g1_ov = eval_clean_knn_overlap(X_raw_128, Z, clean_strict, k=15)
        g3_emb = eval_nonlinear_confounders(Z, df)
        g3_rf = eval_rf_r2(Z, df)
        max_r2 = max(
            max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
            for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
        )
        sig_ok = all(g1_sig[c] > 0.0 for c in ["char_contrast", "ash_contrast", "exg_contrast", "d4_anom_mean"]) and (g1_ov >= 0.65)
        emb3_ok = (max_r2 < 0.15) and (0.45 <= g3_emb["svc_rbf_noise_auc"] <= 0.65) and (0.90 <= g3_emb["knn20_noise_homophily"] <= 1.50)

        print(f"  [Gate 1 Signal] Clean_kNN_Ov={g1_ov:.4f} (>=0.65) | sig_ok={sig_ok} | {g1_sig}")
        print(f"  [Gate 3 Emb]    max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} ([0.45,0.65]) | "
              f"Hom={g3_emb['knn20_noise_homophily']:.3f}x ([0.90,1.50]) | emb3_ok={emb3_ok}")
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
            print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

        report[vname] = {
            "gate1_signal_floor": g1_sig, "clean_knn_overlap": g1_ov, "sig_ok": sig_ok,
            "gate3_emb": g3_emb, "gate3_rf": g3_rf, "max_r2": round(max_r2, 4), "emb3_ok": emb3_ok,
            "runs": {},
        }
        np.save(OUT_DIR / f"{vname}_Z.npy", Z)

        for K in [6, 8, 10, 12]:
            km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
            labels = km.fit_predict(Z)
            centers = normalize(km.cluster_centers_)

            g1_bc = eval_bc_cnr(labels, biome_ids, df)
            g1_pre = eval_pre_only_blindness(labels, X_pre)
            g2_raw = eval_lobo_change_lift(labels, raw_views, k=15)
            eta2_cor = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
            max_eta2 = max(eta2_cor.values())
            g4_boot = eval_bootstrap_10(Z, labels, K=K, n_runs=10)
            g6_raw = eval_exemplar_consistency(labels, Z, centers, raw_views, n_ex=12)

            lobo_thresh = 2.00 if K == 6 else (2.20 if K <= 10 else 2.40)
            p_g1 = sig_ok and (g1_bc["bc_cnr"] >= 1.20) and (g1_bc["wb_chg_eta2"] >= 0.10) and (g1_bc["biome_nmi"] <= 0.15) and (g1_pre["pre_only_ari"] <= 0.20)
            p_g2 = (g2_raw["mean_lift"] >= lobo_thresh)
            p_g3 = emb3_ok and (max_eta2 < 0.05)
            p_g4 = (g4_boot["boot_ari_min"] >= 0.72) and (g4_boot["min_cluster_jaccard_worst"] >= 0.40)
            p_g6 = (g6_raw["indep_backbones_passing"] >= 2)

            counts = np.bincount(labels, minlength=K)
            rkey = f"skmeans_K{K}"
            report[vname]["runs"][rkey] = {
                "K": K, "min_size": int(counts.min()), "max_size": int(counts.max()),
                "gate1_bc": g1_bc, "gate1_pre": g1_pre,
                "gate2_lobo_raw": g2_raw,
                "gate3_eta2": eta2_cor, "gate3_max_eta2": max_eta2,
                "gate4_boot10": g4_boot,
                "gate6_raw": g6_raw,
                "pass": {"G1": p_g1, "G2": p_g2, "G3": p_g3, "G4": p_g4, "G6": p_g6,
                         "ALL_V21": bool(p_g1 and p_g2 and p_g3 and p_g4 and p_g6)},
            }
            print(f"  [K={K:2d}] G1(CNR={g1_bc['bc_cnr']:.2f},chg={g1_bc['wb_chg_eta2']:.3f},BNMI={g1_bc['biome_nmi']:.3f},Pre={g1_pre['pre_only_ari']:.3f})={'P' if p_g1 else 'F'} | "
                  f"G2(LOBO={g2_raw['mean_lift']:.2f})={'P' if p_g2 else 'F'} | "
                  f"G3(eta2={max_eta2:.4f})={'P' if p_g3 else 'F'} | "
                  f"G4(minARI={g4_boot['boot_ari_min']:.3f},minJ={g4_boot['min_cluster_jaccard_worst']:.2f})={'P' if p_g4 else 'F'} | "
                  f"G6(raw={g6_raw['indep_backbones_passing']}/4)={'P' if p_g6 else 'F'} | "
                  f"ALL_V21={report[vname]['runs'][rkey]['pass']['ALL_V21']}")
            np.save(OUT_DIR / f"{vname}_{rkey}_labels.npy", labels)
            np.save(OUT_DIR / f"{vname}_{rkey}_centers.npy", centers)

    with open(OUT_DIR / "exp13c_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved EXP-13C report to {OUT_DIR / 'exp13c_report.json'}")


if __name__ == "__main__":
    main()
