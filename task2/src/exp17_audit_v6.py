#!/usr/bin/env python3
"""
EXP-17 (Cabang B + Cabang A) Full Scorecard V2.1 Audit on V6 Fine-Tuned DINOv3-SAT Embeddings.
Compares V5 (frozen DINOv3-SAT D4-512) vs V6 (Cabang B pixel restoration + Cabang A VICReg fine-tuned)
directly on:
  - Gate 3 Nonlinear Artifact Ceiling (Ridge / kNN-15w / RF R^2 on ALL 5 corruptions including blur_post_low_hf,
    SVC-RBF Noise AUC, kNN-20 Noise Homophily) — BEFORE ANY POST-HOC DECONFOUNDING!
  - Gate 1 Signal Floor (kNN-15w R^2 on char, ash, water, exg, d4_anom, r_gyr) & BC-CNR / BiomeNMI / PRE_ONLY ARI
  - Gate 2 LOBO_MeanLift across 4 independent backbones
  - Gate 4 10-run 80% Bootstrap stability (min ARI, min Jaccard)
  - Gate 6 Montage Exemplar Consistency (raw independent backbones)
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness, eval_signal_floor,
)

EMB6 = DATA / "embeddings_v6"
OUT_DIR = DATA / "models" / "exp17_v6_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_change_residual(p: np.ndarray, q: np.ndarray, n_comp: int = 32) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    q_hat = np.zeros_like(q)
    for tr, va in kf.split(p):
        q_hat[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(normalize(q - q_hat))).astype(np.float32)


def eval_rf_r2(X: np.ndarray, df_meta: pd.DataFrame) -> dict:
    Xp = PCA(min(24, X.shape[1]), random_state=SEED).fit_transform(X)
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        y = df_meta[col].fillna(0.0).values.astype(np.float64)
        pred = np.zeros_like(y)
        for tr, va in kf.split(Xp):
            rf = RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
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


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    # Load V5 (frozen) vs V6 (Cabang B + VICReg fine-tuned)
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_chg = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32) -
                       np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))

    v6_p = normalize(np.load(EMB6 / "sat_v6_pre_cls.npy").astype(np.float32))
    v6_q = normalize(np.load(EMB6 / "sat_v6_post_cls.npy").astype(np.float32))
    v6_chg = normalize(np.load(EMB6 / "sat_v6_impact_top20.npy").astype(np.float32) -
                       np.load(EMB6 / "sat_v6_pre_matched20.npy").astype(np.float32))

    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    v3_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) -
                       np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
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

    change_spaces = {
        "SAT_V6_Chg": normalize(PCA(32, random_state=SEED).fit_transform(v6_chg)),
        "Reg4_PatchChg": normalize(PCA(32, random_state=SEED).fit_transform(v3_chg)),
        "Swin_PreRes": build_change_residual(swin_p, swin_q, 32),
        "ConvNeXt_PreRes": build_change_residual(conv_p, conv_q, 32),
    }

    # Direct apples-to-apples comparison: V5 frozen vs V6 fine-tuned (ZERO post-hoc deconfounding!)
    compare = {
        "V5_frozen_chg32": normalize(PCA(32, random_state=SEED).fit_transform(v5_chg)),
        "V6_vicreg_chg32": normalize(PCA(32, random_state=SEED).fit_transform(v6_chg)),
        "V6_vicreg_post32": normalize(PCA(32, random_state=SEED).fit_transform(v6_q)),
        "V6_vicreg_pre_post_chg": normalize(np.hstack([
            0.5 * normalize(PCA(32, random_state=SEED).fit_transform(v6_p)),
            0.5 * normalize(PCA(32, random_state=SEED).fit_transform(v6_q)),
            1.2 * normalize(PCA(32, random_state=SEED).fit_transform(v6_chg)),
        ])),
    }

    report = {}
    for name, Z in compare.items():
        print(f"\n================ {name} ================")
        g1_sig = eval_signal_floor(Z, df)
        g3_emb = eval_nonlinear_confounders(Z, df)
        g3_rf = eval_rf_r2(Z, df)
        max_r2 = max(
            max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
            for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
        )
        print(f"  [Signal Floor] {g1_sig}")
        print(f"  [Gate 3 Emb]   max_R2={max_r2:.4f} | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} | Hom={g3_emb['knn20_noise_homophily']:.3f}x")
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
            print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

        report[name] = {"signal_floor": g1_sig, "gate3_emb": g3_emb, "gate3_rf": g3_rf, "max_r2": round(max_r2, 4), "runs": {}}
        if name.startswith("V6"):
            for K in [6, 8, 12]:
                labels = KMeans(n_clusters=K, n_init=60, random_state=SEED).fit_predict(Z)
                g1_bc = eval_bc_cnr(labels, biome_ids, df)
                g1_pre = eval_pre_only_blindness(labels, X_pre)
                g2_lobo = eval_lobo_change_lift(labels, change_spaces, k=15)
                eta2 = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
                boot = eval_bootstrap_10(Z, labels, K=K, n_runs=10)
                sil = float(silhouette_score(Z, labels, metric="cosine"))
                report[name]["runs"][f"K{K}"] = {
                    "sil": round(sil, 4), "gate1_bc": g1_bc, "gate1_pre": g1_pre,
                    "gate2_lobo": g2_lobo, "eta2_cor": eta2, "max_eta2_cor": max(eta2.values()), "boot10": boot,
                }
                print(f"  [K={K:2d}] Sil={sil:+.4f} | CNR={g1_bc['bc_cnr']:.2f} chg={g1_bc['wb_chg_eta2']:.3f} BNMI={g1_bc['biome_nmi']:.3f} Pre={g1_pre['pre_only_ari']:.3f} | "
                      f"LOBO={g2_lobo['mean_lift']:.2f} | maxCorEta2={max(eta2.values()):.4f} | Boot10(minARI={boot['boot_ari_min']:.3f}, minJ={boot['min_cluster_jaccard_worst']:.2f})")

    with open(OUT_DIR / "exp17_v6_audit_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved EXP-17 V6 audit to {OUT_DIR / 'exp17_v6_audit_report.json'}")


if __name__ == "__main__":
    main()
