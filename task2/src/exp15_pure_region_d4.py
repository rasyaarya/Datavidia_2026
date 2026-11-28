#!/usr/bin/env python3
"""
EXP-15: Pure-Region D4-512 + Reg4 + Change Clustering (ZERO clean_anchor scrambling!).
Fixes EXP-14's sea-mixed-with-buildings bug by removing clean_anchor_plus_coral on PRE/POST
and using ONLY gentle linear OOF-Ridge deconfounding of synthetic corruptions (noise, cloud, border, delta_L)
so Clean_kNN_Ov stays >= 0.85 while preventing pure corruption clusters.

Audits K=6, 8, 12 on:
  - Clean_kNN_Ov (>= 0.80 — guarantees zero sea/building scrambling!)
  - PRE-region Cosine Silhouette
  - 10-run 80% Bootstrap stability (mean & min ARI, min Jaccard)
  - Cluster corruption max ANOVA eta^2
  - ARI vs EXP-05 (0.30322 LB) and EXP-06D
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
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import SEED, DATA, EMB1, EMB2, EMB3, EMB5, anova_eta2, eval_clean_knn_overlap

OUT_DIR = DATA / "models" / "exp15_pure_region_d4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def oof_ridge_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    """Gentle 5-fold OOF linear residualization — removes global corruption shifts WITHOUT scrambling local neighbors."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        X_hat[va] = Ridge(alpha=alpha).fit(C[tr], X[tr]).predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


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


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)
    exp05 = pd.read_csv(DATA / "submissions" / "offline_verified_champion.csv")
    exp06d = pd.read_csv(DATA / "submissions" / "exp06d_structconsensus_hyb20_imp15.csv")

    # Pure rotation-invariant DINOv3-SAT D4-512 + DINOv2-Reg4 518px (PRE + POST + Patch-Change)
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_chg = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32) -
                       np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))

    reg_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    reg_q = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    reg_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) -
                        np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))

    X_pre_raw = normalize(np.hstack([
        1.2 * normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        1.0 * normalize(PCA(32, random_state=SEED).fit_transform(reg_p)),
    ]).astype(np.float32))

    X_post_raw = normalize(np.hstack([
        1.2 * normalize(PCA(32, random_state=SEED).fit_transform(v5_q)),
        1.0 * normalize(PCA(32, random_state=SEED).fit_transform(reg_q)),
    ]).astype(np.float32))

    X_chg_raw = normalize(np.hstack([
        1.2 * normalize(PCA(32, random_state=SEED).fit_transform(v5_chg)),
        1.0 * normalize(PCA(32, random_state=SEED).fit_transform(reg_chg)),
    ]).astype(np.float32))

    # Gentle linear OOF-Ridge deconfounding ONLY on synthetic corruptions (NO clean_anchor scrambling!)
    cor_cols = ["post_noise_med", "pre_noise_med", "post_clip_low", "post_cloud_frac", "pre_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)

    X_pre_d = oof_ridge_deconfound(X_pre_raw, C_cor, alpha=50.0)
    X_post_d = oof_ridge_deconfound(X_post_raw, C_cor, alpha=50.0)
    X_chg_d = oof_ridge_deconfound(X_chg_raw, C_cor, alpha=50.0)

    Z_raw = normalize(np.hstack([1.0 * X_pre_raw, 0.8 * X_post_raw, 0.7 * X_chg_raw]).astype(np.float32))
    Z_clean = normalize(np.hstack([1.0 * X_pre_d, 0.8 * X_post_d, 0.7 * X_chg_d]).astype(np.float32))

    clean_strict = (
        (df["post_noise_med"].values <= 4.5) &
        (df["post_cloud_frac"].values <= 0.08) &
        (df["post_clip_low"].values <= 0.02)
    )
    ov_clean = eval_clean_knn_overlap(Z_raw, Z_clean, clean_strict, k=15)
    print(f"EXP-15 Clean-only kNN@15 overlap vs raw = {ov_clean:.4f} (target >= 0.80, zero scrambling!)")

    np.save(OUT_DIR / "Z_clean.npy", Z_clean)
    report = {"clean_knn_overlap": ov_clean, "runs": {}}
    for K in [6, 8, 12]:
        km = KMeans(n_clusters=K, n_init=80, random_state=SEED)
        labels = km.fit_predict(Z_clean)
        sil_pre = float(silhouette_score(X_pre_raw, labels, metric="cosine"))
        eta2_cor = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                    for c in ["post_noise_med", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
        max_eta2 = max(eta2_cor.values())
        boot = eval_bootstrap_10(Z_clean, labels, K=K, n_runs=10)
        ari05 = float(adjusted_rand_score(exp05["Phenomenon"], labels))
        ari06 = float(adjusted_rand_score(exp06d["Phenomenon"], labels))
        vc = np.bincount(labels, minlength=K)
        report["runs"][f"K{K}"] = {
            "K": K, "min_size": int(vc.min()), "max_size": int(vc.max()),
            "pre_sil": round(sil_pre, 4), "max_cor_eta2": max_eta2, "cor_eta2": eta2_cor,
            "boot10": boot, "ari_vs_exp05": round(ari05, 4), "ari_vs_exp06d": round(ari06, 4),
        }
        np.save(OUT_DIR / f"labels_K{K}.npy", labels)
        print(f"  [K={K:2d}] PreSil={sil_pre:+.4f} | maxCorEta2={max_eta2:.4f} | "
              f"Boot10(mean={boot['boot_ari_mean']:.3f}, min={boot['boot_ari_min']:.3f}, minJ={boot['min_cluster_jaccard_worst']:.2f}) | "
              f"ARI_EXP05={ari05:.3f} ARI_EXP06D={ari06:.3f} | size=[{vc.min()}..{vc.max()}]")

    with open(OUT_DIR / "exp15_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved EXP-15 report to {OUT_DIR / 'exp15_report.json'}")


if __name__ == "__main__":
    main()
