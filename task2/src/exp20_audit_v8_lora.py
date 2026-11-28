#!/usr/bin/env python3
"""
EXP-20: Full-24-Block LoRA V8 vs V6 (Last-2-Block) vs V5 (Frozen) Direct Scorecard V2.1 Audit
        + Upgraded EXP-20 (V8 + 3 Indep BB + Surgical Noise CORAL + Sinkhorn K=6) Verification.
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
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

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
OUT_DIR = DATA / "models" / "exp20_v8_lora_audit"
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
    st8 = pd.read_parquet(EMB8 / "sat_v8_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st8, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    v8_chg = normalize(np.load(EMB8 / "sat_v8_impact_top20.npy").astype(np.float32) -
                       np.load(EMB8 / "sat_v8_pre_matched20.npy").astype(np.float32))
    v8_pca = normalize(PCA(32, random_state=SEED).fit_transform(v8_chg)).astype(np.float32)

    print("=== RAW V8 (Full-24-Block LoRA VICReg) — ZERO POST-HOC DECONFOUNDING ===")
    g1_sig_raw = eval_signal_floor(v8_pca, df)
    g3_raw = eval_nonlinear_confounders(v8_pca, df)
    print(f"  SignalFloor: {g1_sig_raw}")
    print(f"  Gate 3 Emb:  SVC_AUC={g3_raw['svc_rbf_noise_auc']:.4f} (V6 was 0.9614!) | Hom={g3_raw['knn20_noise_homophily']:.3f}x (V6 was 8.665x, V5 was 15.43x!)")
    for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        print(f"    {c:18s}: Ridge={g3_raw[c]['ridge_r2']:+.4f} | kNN15w={g3_raw[c]['knn15w_r2']:+.4f}")

    # Build EXP-20 (V8 + Reg4 + Swin + ConvNeXt + Surgical Noise CORAL + Sinkhorn K=6)
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    v3_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) - np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    v_reg4 = normalize(PCA(32, random_state=SEED).fit_transform(v3_chg)).astype(np.float32)
    v_swin = build_change_residual(swin_p, swin_q, 32)
    v_conv = build_change_residual(conv_p, conv_q, 32)
    change_spaces = {"SAT_V8_LoRA": v8_pca, "Reg4_PatchChg": v_reg4, "Swin_PreRes": v_swin, "ConvNeXt_PreRes": v_conv}

    X_pre = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ])).astype(np.float32)
    biome_ids = KMeans(10, n_init=20, random_state=SEED).fit_predict(X_pre)

    X_raw = normalize(np.hstack([1.4 * v8_pca, 1.0 * v_reg4, 0.7 * v_swin, 0.6 * v_conv]).astype(np.float32))
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X_raw)
    for tr, va in kf.split(X_raw):
        X_hat[va] = KernelRidge(alpha=3.0, kernel="rbf", gamma=0.20).fit(C_cor[tr], X_raw[tr]).predict(C_cor[va])
    X_kr = normalize(X_raw - X_hat).astype(np.float32)
    noisy_mask = df["post_noise_med"].values > 4.5
    Z_clean = surgical_noise_deconfound(X_kr, noisy_mask, df["post_noise_med"].values, k=15, max_beta=0.70, reg=0.02)

    clean_strict = (~noisy_mask) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)
    ov_clean = eval_clean_knn_overlap(X_raw, Z_clean, clean_strict, k=15)
    g1_sig = eval_signal_floor(Z_clean, df)
    g3_emb = eval_nonlinear_confounders(Z_clean, df)

    km6 = KMeans(n_clusters=6, n_init=80, random_state=SEED).fit(Z_clean)
    centers = normalize(km6.cluster_centers_)
    boot10 = eval_bootstrap_10(Z_clean, km6.labels_, K=6, n_runs=10)

    exp16_clean_idx = np.load(DATA / "models/exp16_cleancore_k6/clean_idx.npy")
    exp16_clean_lab = np.load(DATA / "models/exp16_cleancore_k6/clean_labels_K6.npy")
    exp16_map = {0: "Volcano", 1: "Hurricane", 2: "Explosion", 3: "Fire", 4: "Tsunami", 5: "Earthquake"}
    c2i = {c: i for i, c in enumerate(CLASSES)}
    exp16_clean_cls = np.array([c2i[exp16_map[int(c)]] for c in exp16_clean_lab])
    cmat = np.zeros((6, 6), dtype=np.int64)
    for idx_g, cls_i in zip(exp16_clean_idx, exp16_clean_cls):
        cmat[km6.labels_[idx_g], cls_i] += 1
    ri, ci = linear_sum_assignment(-cmat)
    clu_to_cls = {int(r): CLASSES[int(c)] for r, c in zip(ri, ci)}
    target_prior_by_cls = {"Earthquake": 0.21, "Hurricane": 0.18, "Volcano": 0.18, "Fire": 0.16, "Tsunami": 0.15, "Explosion": 0.12}
    priors = np.array([target_prior_by_cls[clu_to_cls[k]] for k in range(6)])
    sink_lab, _ = sinkhorn_assign(Z_clean @ centers.T, priors, reg=0.08, n_iters=80)

    g1_bc = eval_bc_cnr(sink_lab, biome_ids, df)
    g1_pre = eval_pre_only_blindness(sink_lab, X_pre)
    g2_lobo = eval_lobo_change_lift(sink_lab, change_spaces, k=15)
    cor_eta2 = {c: round(anova_eta2(df[c].fillna(0).values, sink_lab), 4)
                for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
    vc = np.bincount(sink_lab, minlength=6)
    p = vc / vc.sum()
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(6))

    sub_path = DATA / "submissions" / "exp20_v8_lora24_sinkhorn_k6.csv"
    sub = pd.DataFrame({"Id": ref["Id"].values, "Phenomenon": [clu_to_cls[int(c)] for c in sink_lab]})
    sub.to_csv(sub_path, index=False)
    info = verify_submission(sub_path)

    print(f"\n=== EXP-20 (V8 LoRA-24 + 3 Indep BB + Surgical Noise CORAL + Sinkhorn K=6) ===")
    print(f"  Clean_kNN_Ov={ov_clean:.4f} | SignalFloor={g1_sig}")
    print(f"  Gate 1: BC-CNR={g1_bc['bc_cnr']:.3f} | wb_chg={g1_bc['wb_chg_eta2']:.4f} | BNMI={g1_bc['biome_nmi']:.4f} | PreARI={g1_pre['pre_only_ari']:.4f}")
    print(f"  Gate 2: LOBO={g2_lobo['mean_lift']:.3f} {g2_lobo}")
    print(f"  Gate 3: SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} | Hom={g3_emb['knn20_noise_homophily']:.3f}x | maxCorEta2={max(cor_eta2.values()):.4f} {cor_eta2}")
    print(f"  Gate 4: {boot10} | Gate 5: NormEnt={ent:.4f}")
    print(f"  Verified CSV: {sub_path} (MD5={info['md5']})")

    with open(OUT_DIR / "exp20_v8_report.json", "w") as f:
        json.dump({
            "raw_v8_signal_floor": g1_sig_raw, "raw_v8_gate3": g3_raw,
            "exp20_clean_ov": ov_clean, "exp20_signal_floor": g1_sig,
            "exp20_gate1_bc": g1_bc, "exp20_gate1_pre": g1_pre, "exp20_gate2_lobo": g2_lobo,
            "exp20_gate3_emb": g3_emb, "exp20_gate3_cor_eta2": cor_eta2,
            "exp20_gate4_boot10": boot10, "exp20_gate5_norm_ent": round(ent, 4),
            "md5": info["md5"],
        }, f, indent=2)


if __name__ == "__main__":
    main()
