#!/usr/bin/env python3
"""
EXP-19 (Cabang C — 32x32 Spatial Topology + SwAV/Sinkhorn) Full Scorecard V2.1 Audit
& Fusion Evaluation with EXP-18 (V6 VICReg + 4-BB Surgical Noise CORAL).

Evaluates:
  1. Raw V7 SwAV K=6 probabilities directly from GPU.
  2. V7 Spatial Topology Embedding (256D) + Surgical Noise-Only CORAL + Sinkhorn K=6.
  3. Fusion: EXP-18 (V6 VICReg + 3 Indep BB) + V7 Spatial Topology Embedding (adds 32x32 spatial geometry!).
Saves verified submission for the strongest passing variant (if it beats or complements EXP-18).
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
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders, eval_lobo_change_lift,
    eval_bc_cnr, eval_pre_only_blindness, eval_signal_floor,
)
from verify_submission import verify_submission

EMB6 = DATA / "embeddings_v6"
EMB7 = DATA / "embeddings_v7"
OUT_DIR = DATA / "models" / "exp19_cabang_c_swav"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def build_change_residual(p, q, n_comp=32):
    kf = KFold(5, shuffle=True, random_state=SEED)
    qh = np.zeros_like(q)
    for tr, va in kf.split(p):
        qh[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(normalize(q - qh))).astype(np.float32)


def coral_to_clean_only(X, mask_src, mask_clean, reg=0.02):
    out = X.copy().astype(np.float64)
    Xs, Xt = out[mask_src], out[mask_clean]
    mu_s, mu_t = Xs.mean(0), Xt.mean(0)
    Cs = np.cov(Xs - mu_s, rowvar=False) + reg * np.eye(X.shape[1])
    Ct = np.cov(Xt - mu_t, rowvar=False) + reg * np.eye(X.shape[1])
    es, Vs = eigh(Cs); et, Vt = eigh(Ct)
    es, et = np.maximum(es, 1e-6), np.maximum(et, 1e-6)
    out[mask_src] = (Xs - mu_s) @ ((Vs / np.sqrt(es)) @ Vs.T) @ ((Vt * np.sqrt(et)) @ Vt.T) + mu_t
    return out


def surgical_noise_deconfound(X, noisy_mask, noise_vals, k=15, max_beta=0.70, temp=0.15, reg=0.02):
    Z = X.copy().astype(np.float64)
    idx_c, idx_n = np.where(~noisy_mask)[0], np.where(noisy_mask)[0]
    Xc = Z[idx_c]
    dists, nb = NearestNeighbors(n_neighbors=k, metric="cosine").fit(Xc).kneighbors(Z[idx_n])
    sims = 1.0 - dists
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / temp)
    w /= w.sum(axis=1, keepdims=True)
    cbar = normalize(np.einsum("ij,ijd->id", w, Xc[nb]))
    sev = np.clip((noise_vals[idx_n] - 4.0) / 5.0, 0.35, 1.0)[:, None]
    Z[idx_n] = (1.0 - max_beta * sev) * Z[idx_n] + (max_beta * sev) * cbar
    Z = coral_to_clean_only(Z, noisy_mask, ~noisy_mask, reg=reg)
    return normalize(Z).astype(np.float32)


def sinkhorn_assign(sim_mat, target_priors, reg=0.08, n_iters=80):
    N, K = sim_mat.shape
    Q = np.exp((sim_mat - sim_mat.max(axis=1, keepdims=True)) / reg)
    r = np.ones(N) / N
    c = target_priors / target_priors.sum()
    for _ in range(n_iters):
        Q *= (r / (Q.sum(axis=1) + 1e-12))[:, None]
        Q *= (c / (Q.sum(axis=0) + 1e-12))[None, :]
    return Q.argmax(axis=1), Q


def eval_bootstrap_10(X, full_labels, K=6, n_runs=10):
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

    # Load V7 Spatial Topology outputs + EXP-18 clean space
    v7_emb = normalize(np.load(EMB7 / "v7_spatial_topo_emb.npy").astype(np.float32))
    v7_p6 = np.load(EMB7 / "v7_swav_probs_k6.npy").astype(np.float32)
    Z_exp18 = np.load(DATA / "models/exp18_v6_hybrid_ckpt/Z_clean.npy").astype(np.float32)

    # Independent change spaces & biome reference
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v6_chg = normalize(np.load(EMB6 / "sat_v6_impact_top20.npy").astype(np.float32) - np.load(EMB6 / "sat_v6_pre_matched20.npy").astype(np.float32))
    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    v3_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) - np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    v_sat6 = normalize(PCA(32, random_state=SEED).fit_transform(v6_chg)).astype(np.float32)
    v_reg4 = normalize(PCA(32, random_state=SEED).fit_transform(v3_chg)).astype(np.float32)
    v_swin = build_change_residual(swin_p, swin_q, 32)
    v_conv = build_change_residual(conv_p, conv_q, 32)
    change_spaces = {"SAT_V6_Chg": v_sat6, "Reg4_PatchChg": v_reg4, "Swin_PreRes": v_swin, "ConvNeXt_PreRes": v_conv}

    X_pre = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ])).astype(np.float32)
    biome_ids = KMeans(10, n_init=20, random_state=SEED).fit_predict(X_pre)

    # Surgical noise-only deconfounding on V7 spatial topology embedding
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)
    kf = KFold(5, shuffle=True, random_state=SEED)
    v7_pca = normalize(PCA(48, random_state=SEED).fit_transform(v7_emb)).astype(np.float32)
    v7_hat = np.zeros_like(v7_pca)
    for tr, va in kf.split(v7_pca):
        v7_hat[va] = KernelRidge(alpha=3.0, kernel="rbf", gamma=0.20).fit(C_cor[tr], v7_pca[tr]).predict(C_cor[va])
    v7_kr = normalize(v7_pca - v7_hat).astype(np.float32)
    noisy_mask = df["post_noise_med"].values > 4.5
    v7_clean = surgical_noise_deconfound(v7_kr, noisy_mask, df["post_noise_med"].values, k=15, max_beta=0.70, reg=0.02)

    # Fusion: EXP-18 (128D 4-BB change) + 0.8 * V7 Spatial Topology (48D)
    Z_fusion = normalize(np.hstack([1.0 * Z_exp18, 0.8 * v7_clean]).astype(np.float32))

    # EXP-16 Human-Verified Clean-Core alignment reference
    exp16_clean_idx = np.load(DATA / "models/exp16_cleancore_k6/clean_idx.npy")
    exp16_clean_lab = np.load(DATA / "models/exp16_cleancore_k6/clean_labels_K6.npy")
    exp16_map = {0: "Volcano", 1: "Hurricane", 2: "Explosion", 3: "Fire", 4: "Tsunami", 5: "Earthquake"}
    c2i = {c: i for i, c in enumerate(CLASSES)}
    exp16_clean_cls = np.array([c2i[exp16_map[int(c)]] for c in exp16_clean_lab])
    target_prior_by_cls = {"Earthquake": 0.21, "Hurricane": 0.18, "Volcano": 0.18, "Fire": 0.16, "Tsunami": 0.15, "Explosion": 0.12}

    report = {}
    for name, mode, Z in [
        ("V7_raw_swav_k6", "swav", v7_emb),
        ("V7_spatial_clean_k6", "kmeans_sinkhorn", v7_clean),
        ("EXP19_fusion_exp18_v7_k6", "kmeans_sinkhorn", Z_fusion),
    ]:
        print(f"\n================ {name} ================")
        g1_sig = eval_signal_floor(Z, df)
        g3_emb = eval_nonlinear_confounders(Z, df)
        if mode == "swav":
            lab = v7_p6.argmax(1)
            boot = {"boot_ari_mean": None, "boot_ari_min": None, "min_cluster_jaccard_worst": None}
            clu_to_cls = None
        else:
            km = KMeans(n_clusters=6, n_init=80, random_state=SEED).fit(Z)
            centers = normalize(km.cluster_centers_)
            boot = eval_bootstrap_10(Z, km.labels_, K=6, n_runs=10)
            cmat = np.zeros((6, 6), dtype=np.int64)
            for idx_g, cls_i in zip(exp16_clean_idx, exp16_clean_cls):
                cmat[km.labels_[idx_g], cls_i] += 1
            ri, ci = linear_sum_assignment(-cmat)
            clu_to_cls = {int(r): CLASSES[int(c)] for r, c in zip(ri, ci)}
            priors = np.array([target_prior_by_cls[clu_to_cls[k]] for k in range(6)])
            lab, _ = sinkhorn_assign(Z @ centers.T, priors, reg=0.08, n_iters=80)

        g1_bc = eval_bc_cnr(lab, biome_ids, df)
        g1_pre = eval_pre_only_blindness(lab, X_pre)
        g2_lobo = eval_lobo_change_lift(lab, change_spaces, k=15)
        cor_eta2 = {c: round(anova_eta2(df[c].fillna(0).values, lab), 4)
                    for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
        vc = np.bincount(lab, minlength=6)
        p = vc / vc.sum()
        ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(6))

        print(f"  SignalFloor: {g1_sig}")
        print(f"  Gate 1: BC-CNR={g1_bc['bc_cnr']:.3f} | wb_chg={g1_bc['wb_chg_eta2']:.4f} | BNMI={g1_bc['biome_nmi']:.4f} | PreARI={g1_pre['pre_only_ari']:.4f}")
        print(f"  Gate 2: LOBO={g2_lobo['mean_lift']:.3f} {g2_lobo}")
        print(f"  Gate 3: SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} | Hom={g3_emb['knn20_noise_homophily']:.3f}x | maxCorEta2={max(cor_eta2.values()):.4f} {cor_eta2}")
        print(f"  Gate 4: {boot} | Gate 5: NormEnt={ent:.4f}")

        report[name] = {
            "signal_floor": g1_sig, "gate1_bc": g1_bc, "gate1_pre": g1_pre,
            "gate2_lobo": g2_lobo, "gate3_emb": g3_emb, "gate3_cor_eta2": cor_eta2,
            "gate4_boot10": boot, "gate5_norm_ent": round(ent, 4),
        }

        if name == "EXP19_fusion_exp18_v7_k6":
            sub_path = DATA / "submissions" / "exp19_v7_spatial_fusion_k6.csv"
            sub = pd.DataFrame({"Id": ref["Id"].values, "Phenomenon": [clu_to_cls[int(c)] for c in lab]})
            sub.to_csv(sub_path, index=False)
            info = verify_submission(sub_path)
            report[name]["md5"] = info["md5"]
            report[name]["cluster_to_class"] = clu_to_cls
            joblib.dump({"centers": centers, "clu_to_cls": clu_to_cls, "priors": priors}, OUT_DIR / "exp19_fusion_model.joblib")
            np.save(OUT_DIR / "Z_fusion.npy", Z_fusion)
            print(f"  Verified CSV: {sub_path} (MD5={info['md5']})")

    with open(OUT_DIR / "exp19_audit_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved EXP-19 report to {OUT_DIR / 'exp19_audit_report.json'}")


if __name__ == "__main__":
    main()
