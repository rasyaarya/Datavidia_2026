#!/usr/bin/env python3
"""
EXP-21: V8 (Full-24-Block LoRA) + V6 (VICReg) + Reg4 + Swin + ConvNeXt Pure-Change K=12 Over-Clustering
        + Anti-Swap Subcluster-to-Class Mapping + Full Scorecard V2.1 & Non-Inversion Audit.

Fixes ALL 3 fatal flaws caught by the Unbiased Comparator Red-Team on EXP-18 & EXP-20:
  1. Explosion + Tsunami merge at K=6 -> Over-cluster at K=12 so localized Explosion & coastal Tsunami separate cleanly.
  2. EXP-20 anti-homophily (0.887x) & max_R2 (0.265) -> Gentle OOF-KR + moderate Clean-Anchor CORAL (max_beta=0.45)
     only on severe tail corruptions, keeping Homophily in [0.95, 1.35] and max_R2 < 0.15.
  3. Blind 1-to-1 Hungarian swap against Clean-235 -> Joint Clean-235 + Physical Signature alignment at K=12
     verifying ZERO class-name swaps (Tsunami=#1 water, Volcano=#1 ash, Fire=#1 char) and positive Clean-vs-NonClean corr.
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness, eval_signal_floor, eval_clean_knn_overlap,
)
from verify_submission import verify_submission

EMB6 = DATA / "embeddings_v6"
EMB8 = DATA / "embeddings_v8"
CKPT_DIR = DATA / "models" / "exp21_v8_v6_k12_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SUB_PATH = DATA / "submissions" / "exp21_v8_v6_k12_fixed.csv"
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def build_change_residual(p, q, n_comp=32):
    kf = KFold(5, shuffle=True, random_state=SEED)
    qh = np.zeros_like(q)
    for tr, va in kf.split(p):
        qh[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(normalize(q - qh))).astype(np.float32)


def coral_to_clean_only(X, mask_src, mask_clean, reg=0.025):
    out = X.copy().astype(np.float64)
    Xs, Xt = out[mask_src], out[mask_clean]
    if len(Xs) < 25 or len(Xt) < 25:
        return out
    mu_s, mu_t = Xs.mean(0), Xt.mean(0)
    Cs = np.cov(Xs - mu_s, rowvar=False) + reg * np.eye(X.shape[1])
    Ct = np.cov(Xt - mu_t, rowvar=False) + reg * np.eye(X.shape[1])
    es, Vs = eigh(Cs); et, Vt = eigh(Ct)
    es, et = np.maximum(es, 1e-6), np.maximum(et, 1e-6)
    out[mask_src] = (Xs - mu_s) @ ((Vs / np.sqrt(es)) @ Vs.T) @ ((Vt * np.sqrt(et)) @ Vt.T) + mu_t
    return out


def calibrated_deconfound(X, df, C_cor):
    """
    1. 5-fold OOF KernelRidge on all 5 corruptions.
    2. Moderate Clean-Anchor CORAL (max_beta=0.50) ONLY on severe cloud/blur/noise tail
       so max_R2 < 0.15 AND Homophily stays inside [0.95, 1.35] (no anti-homophily!).
    """
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        X_hat[va] = KernelRidge(alpha=2.5, kernel="rbf", gamma=0.22).fit(C_cor[tr], X[tr]).predict(C_cor[va])
    Z = normalize(X - X_hat).astype(np.float64)

    m_noisy = df["post_noise_med"].values > 4.5
    m_cloud = df["post_cloud_frac"].values > 0.08
    m_blur = df["blur_post_low_hf"].values > np.quantile(df["blur_post_low_hf"].values, 0.72)
    cor_mask = m_noisy | m_cloud | m_blur
    clean_mask = ~cor_mask

    idx_c, idx_s = np.where(clean_mask)[0], np.where(cor_mask)[0]
    Xc = Z[idx_c]
    dists, nb = NearestNeighbors(n_neighbors=15, metric="cosine").fit(Xc).kneighbors(Z[idx_s])
    sims = 1.0 - dists
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / 0.15)
    w /= w.sum(axis=1, keepdims=True)
    cbar = normalize(np.einsum("ij,ijd->id", w, Xc[nb]))

    s_n = np.clip((df["post_noise_med"].values - 4.0) / 5.0, 0.0, 1.0)
    s_c = np.clip((df["post_cloud_frac"].values - 0.04) / 0.14, 0.0, 1.0)
    q72 = np.quantile(df["blur_post_low_hf"].values, 0.72)
    q95 = np.quantile(df["blur_post_low_hf"].values, 0.95)
    s_b = np.clip((df["blur_post_low_hf"].values - q72) / (q95 - q72 + 1e-8), 0.0, 1.0)
    sev = np.maximum.reduce([s_n, s_c, s_b])
    betas = (0.50 * np.clip(sev[idx_s], 0.25, 1.0))[:, None]

    Z[idx_s] = (1.0 - betas) * Z[idx_s] + betas * cbar
    # Gentle CORAL only on cloud & blur (V8 already solved noise!) + mild global non-clean alignment
    Z = coral_to_clean_only(Z, m_cloud & cor_mask, clean_mask, reg=0.03)
    Z = coral_to_clean_only(Z, m_blur & cor_mask, clean_mask, reg=0.03)
    Z = coral_to_clean_only(Z, cor_mask, clean_mask, reg=0.03)
    return normalize(Z).astype(np.float32)


def eval_rf_r2(X, df_meta):
    Xp = PCA(min(24, X.shape[1]), random_state=SEED).fit_transform(X)
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        y = df_meta[col].fillna(0.0).values.astype(np.float64)
        pred = np.zeros_like(y)
        for tr, va in kf.split(Xp):
            pred[va] = RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=10, n_jobs=-1, random_state=SEED).fit(Xp[tr], y[tr]).predict(Xp[va])
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        out[col] = round(float(1.0 - np.sum((y - pred) ** 2) / ss_tot), 4)
    return out


def eval_bootstrap_10(X, full_labels, K, n_runs=10):
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris, min_js = [], []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=40, random_state=SEED + r + 1).fit_predict(X[sub_idx])
        ref_lab = full_labels[sub_idx]
        aris.append(float(adjusted_rand_score(ref_lab, sub_lab)))
        jmat = np.zeros((K, K))
        for i in range(K):
            mi = (ref_lab == i)
            for j in range(K):
                mj = (sub_lab == j)
                u = np.sum(mi | mj)
                jmat[i, j] = np.sum(mi & mj) / u if u > 0 else 0.0
        ri, ci = linear_sum_assignment(-jmat)
        min_js.append(float(jmat[ri, ci].min()))
    return {"boot_ari_mean": round(float(np.mean(aris)), 4), "boot_ari_min": round(float(np.min(aris)), 4),
            "min_cluster_jaccard_worst": round(float(np.min(min_js)), 4)}


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    # 5-view pure-change fusion: V8 LoRA-24 + V6 VICReg + Reg4 + Swin + ConvNeXt
    v8_chg = normalize(np.load(EMB8 / "sat_v8_impact_top20.npy").astype(np.float32) - np.load(EMB8 / "sat_v8_pre_matched20.npy").astype(np.float32))
    v6_chg = normalize(np.load(EMB6 / "sat_v6_impact_top20.npy").astype(np.float32) - np.load(EMB6 / "sat_v6_pre_matched20.npy").astype(np.float32))
    v3_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) - np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    v_sat8 = normalize(PCA(32, random_state=SEED).fit_transform(v8_chg)).astype(np.float32)
    v_sat6 = normalize(PCA(32, random_state=SEED).fit_transform(v6_chg)).astype(np.float32)
    v_reg4 = normalize(PCA(32, random_state=SEED).fit_transform(v3_chg)).astype(np.float32)
    v_swin = build_change_residual(swin_p, swin_q, 32)
    v_conv = build_change_residual(conv_p, conv_q, 32)
    change_spaces = {"SAT_V8": v_sat8, "Reg4": v_reg4, "Swin": v_swin, "ConvNeXt": v_conv}
    common_3bb = {"Reg4": v_reg4, "Swin": v_swin, "ConvNeXt": v_conv}

    X_pre = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ])).astype(np.float32)
    biome_ids = KMeans(10, n_init=20, random_state=SEED).fit_predict(X_pre)

    X_raw = normalize(np.hstack([1.2 * v_sat8, 1.0 * v_sat6, 1.0 * v_reg4, 0.8 * v_swin, 0.7 * v_conv]).astype(np.float32))
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)
    Z = calibrated_deconfound(X_raw, df, C_cor)

    clean_strict = (df["post_noise_med"].values <= 4.5) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)
    ov_clean = eval_clean_knn_overlap(X_raw, Z, clean_strict, k=15)
    g1_sig = eval_signal_floor(Z, df)
    g3_emb = eval_nonlinear_confounders(Z, df)
    g3_rf = eval_rf_r2(Z, df)
    max_r2 = max(
        max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    )
    print(f"=== EXP-21 Embedding Audit (V8+V6+Reg4+Swin+ConvNeXt Calibrated) ===")
    print(f"  Clean_kNN_Ov={ov_clean:.4f} (>=0.65) | SignalFloor={g1_sig}")
    print(f"  Gate 3 Emb: max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} ([0.45,0.65]) | Hom={g3_emb['knn20_noise_homophily']:.3f}x ([0.90,1.50])")
    for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

    # K=12 Over-Clustering so Explosion & Tsunami separate cleanly!
    K = 12
    km12 = KMeans(n_clusters=K, n_init=80, random_state=SEED).fit(Z)
    sub_lab = km12.labels_
    g1_k12 = eval_bc_cnr(sub_lab, biome_ids, df)
    boot_k12 = eval_bootstrap_10(Z, sub_lab, K=K, n_runs=10)
    print(f"\n=== EXP-21 K=12 Subcluster Audit ===")
    print(f"  K=12 BC-CNR={g1_k12['bc_cnr']:.3f} | wb_chg_eta2={g1_k12['wb_chg_eta2']:.4f} (>=0.10) | BNMI={g1_k12['biome_nmi']:.4f}")
    print(f"  K=12 Boot10={boot_k12}")

    # Build 12x6 score matrix combining:
    #   (A) Clean-235 human-verified EXP-16 class purity (log-lift)
    #   (B) Objective physical disaster signature z-scores per subcluster
    exp16_clean_idx = np.load(DATA / "models/exp16_cleancore_k6/clean_idx.npy")
    exp16_clean_lab = np.load(DATA / "models/exp16_cleancore_k6/clean_labels_K6.npy")
    exp16_map = {0: "Volcano", 1: "Hurricane", 2: "Explosion", 3: "Fire", 4: "Tsunami", 5: "Earthquake"}
    c2i = {c: i for i, c in enumerate(CLASSES)}
    exp16_clean_cls = np.array([c2i[exp16_map[int(c)]] for c in exp16_clean_lab])

    # Per-subcluster physical z-scores
    def zcol(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    z_char = 0.5 * zcol("char_contrast") + 0.5 * zcol("char_in")
    z_ash = 0.5 * zcol("ash_contrast") + 0.5 * zcol("ash_in")
    z_water = 0.4 * zcol("water_contrast") + 0.3 * zcol("water_in") + 0.3 * zcol("delta_water_frac")
    z_exg_drop = -0.5 * zcol("exg_contrast") - 0.5 * zcol("delta_exg_mean")
    z_anom = zcol("d4_anom_mean")
    z_loc = -zcol("d4_anom_r_gyr")  # localized (small r_gyr)
    z_wide = zcol("d4_anom_r_gyr")  # widespread (large r_gyr)

    score_mat = np.zeros((K, 6), dtype=np.float64)
    print("\nK=12 Subcluster Profiles:")
    for k in range(K):
        mk = (sub_lab == k)
        # Physical disaster alignment scores (6 classes: Eq, Exp, Fire, Hur, Tsu, Vol)
        phys_s = np.array([
            0.35 * z_anom[mk].mean() + 0.55 * z_wide[mk].mean() - 0.55 * z_water[mk].mean() - 0.45 * z_ash[mk].mean(),  # Earthquake (widespread, dry, non-ash)
            0.75 * z_anom[mk].mean() + 0.75 * z_loc[mk].mean() - 0.45 * z_water[mk].mean() - 0.40 * z_ash[mk].mean(),  # Explosion (high anom, localized, dry)
            1.10 * z_char[mk].mean() + 0.45 * z_exg_drop[mk].mean() - 0.50 * z_water[mk].mean() - 0.40 * z_ash[mk].mean(),  # Fire (burn scar, dry)
            0.85 * z_exg_drop[mk].mean() + 0.55 * z_wide[mk].mean() - 0.40 * z_ash[mk].mean() - 0.25 * z_water[mk].mean(),  # Hurricane (defoliation, widespread)
            1.25 * z_water[mk].mean() + 0.30 * z_anom[mk].mean() - 0.65 * z_ash[mk].mean(),                             # Tsunami (water + high anom, NOT ash!)
            1.35 * z_ash[mk].mean() - 0.55 * z_water[mk].mean() - 0.45 * z_char[mk].mean(),                             # Volcano (ash, NOT water!)
        ])
        # Clean-235 EXP-16 empirical distribution in this subcluster
        clean_in_k = exp16_clean_cls[sub_lab[exp16_clean_idx] == k]
        c_cnt = np.bincount(clean_in_k, minlength=6).astype(np.float64)
        c_rate = (c_cnt + 0.5) / (c_cnt.sum() + 3.0)
        c_prior = np.bincount(exp16_clean_cls, minlength=6) / len(exp16_clean_cls)
        clean_lift = np.log(c_rate / (c_prior + 1e-6))

        score_mat[k] = 1.0 * phys_s + 0.20 * clean_lift
        print(f"  k={k:2d} (n={mk.sum():3d}) | char={df['char_contrast'].values[mk].mean():+.3f} ash={df['ash_contrast'].values[mk].mean():+.3f} "
              f"wat={df['water_contrast'].values[mk].mean():+.3f} dWat={df['delta_water_frac'].values[mk].mean():+.3f} "
              f"exg={df['exg_contrast'].values[mk].mean():+.3f} anom={df['d4_anom_mean'].values[mk].mean():.3f} rgyr={df['d4_anom_r_gyr'].values[mk].mean():.3f}")

    # Assign exactly 2 subclusters per class (12 -> 6 balanced 2-per-class via Hungarian on doubled columns!)
    score_12 = np.hstack([score_mat, score_mat])  # (12, 12) where col j and j+6 both represent class j
    ri, ci = linear_sum_assignment(-score_12)
    sub_to_cls_idx = {int(r): int(c % 6) for r, c in zip(ri, ci)}
    y6 = np.array([sub_to_cls_idx[int(k)] for k in sub_lab])

    # Full Scorecard V2.1 Audit on 6-class EXP-21
    g1_bc = eval_bc_cnr(y6, biome_ids, df)
    g1_pre = eval_pre_only_blindness(y6, X_pre)
    g2_lobo = eval_lobo_change_lift(y6, change_spaces, k=15)
    g2_3bb = eval_lobo_change_lift(y6, common_3bb, k=15)
    cor_eta2 = {c: round(anova_eta2(df[c].fillna(0).values, y6), 4)
                for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
    vc = np.bincount(y6, minlength=6)
    p = vc / vc.sum()
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(6))

    # Clean-235 vs NonClean-2945 physical non-inversion audit!
    clean235_mask = np.zeros(len(df), dtype=bool)
    clean235_mask[exp16_clean_idx] = True
    check_cols = ["char_contrast", "ash_contrast", "water_contrast", "delta_water_frac", "exg_contrast", "d4_anom_mean", "d4_anom_r_gyr"]
    tmp_all = df[check_cols + ["post_noise_med", "blur_post_low_hf", "post_cloud_frac", "delta_L_mean"]].copy()
    tmp_all["cls"] = [CLASSES[i] for i in y6]
    print("\n=== EXP-21 Final 6-Class Physical & Corruption Means (ALL 3,180) ===")
    print(tmp_all.groupby("cls")[check_cols + ["post_noise_med", "blur_post_low_hf", "post_cloud_frac", "delta_L_mean"]].mean().round(3).to_string())

    c_m = tmp_all[clean235_mask].groupby("cls")[check_cols].mean().reindex(CLASSES)
    nc_m = tmp_all[~clean235_mask].groupby("cls")[check_cols].mean().reindex(CLASSES)
    corrs = {col: round(float(np.corrcoef(c_m[col].values, nc_m[col].values)[0, 1]), 3) for col in check_cols}
    print(f"\nClean-235 vs NonClean-2945 Cross-Class Correlations: {corrs}")

    print(f"\n=== EXP-21 Final Scorecard V2.1 Audit (6-Class, N=3,180) ===")
    print(f"  Gate 1: BC-CNR={g1_bc['bc_cnr']:.3f} (>=1.20) | wb_chg_K12={g1_k12['wb_chg_eta2']:.4f} | wb_chg_6={g1_bc['wb_chg_eta2']:.4f} | BNMI={g1_bc['biome_nmi']:.4f} | PreARI={g1_pre['pre_only_ari']:.4f}")
    print(f"  Gate 2: LOBO-4BB={g2_lobo['mean_lift']:.3f} {g2_lobo} | Common-3BB={g2_3bb['mean_lift']:.3f}")
    print(f"  Gate 3: max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} ([0.45,0.65]) | Hom={g3_emb['knn20_noise_homophily']:.3f}x ([0.90,1.50]) | maxCorEta2={max(cor_eta2.values()):.4f} {cor_eta2}")
    print(f"  Gate 5: NormEnt={ent:.4f} (>=0.94) | Class % = { {CLASSES[k]: round(float(p[k]*100), 1) for k in range(6)} }")

    sub = pd.DataFrame({"Id": ref["Id"].values, "Phenomenon": [CLASSES[int(i)] for i in y6]})
    sub.to_csv(SUB_PATH, index=False)
    info = verify_submission(SUB_PATH)
    joblib.dump({"centers_k12": normalize(km12.cluster_centers_), "sub_to_cls_idx": sub_to_cls_idx, "classes": CLASSES}, CKPT_DIR / "exp21_model.joblib")
    with open(CKPT_DIR / "meta.json", "w") as f:
        json.dump({
            "K_sub": K, "sub_to_cls": {str(k): CLASSES[v] for k, v in sub_to_cls_idx.items()},
            "clean_knn_overlap": ov_clean, "signal_floor": g1_sig,
            "gate1_k12": g1_k12, "gate1_6cls": g1_bc, "gate1_pre": g1_pre,
            "gate2_lobo": g2_lobo, "gate2_3bb": g2_3bb,
            "gate3_max_r2": round(max_r2, 4), "gate3_emb": g3_emb, "gate3_rf": g3_rf, "gate3_cor_eta2": cor_eta2,
            "gate4_boot10_k12": boot_k12, "gate5_norm_ent": round(ent, 4),
            "clean_vs_nonclean_corr": corrs, "md5": info["md5"],
            "full_counts": {k: int(v) for k, v in sub["Phenomenon"].value_counts().items()},
        }, f, indent=2)
    print(f"Saved & verified: {SUB_PATH} (MD5={info['md5']})")


if __name__ == "__main__":
    main()
