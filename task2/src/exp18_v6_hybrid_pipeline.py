#!/usr/bin/env python3
"""
EXP-18 ([MODIFIKASI] Decision):
  - REJECTS Hilal's 1,487 core, raw X_phys clustering, and Round-2 leaked pseudo-labeling
    (proven BC-CNR=0.506, blur eta^2=0.230, delta_L range=17.72, circular F1=0.901).
  - ADOPTS Hilal's clean reproducible packaging architecture (preprocessors.joblib,
    model_ensemble.joblib, meta.json, standalone run_inference() with byte-exact MD5).
  - UPGRADES representation to our V6 Cabang B+A VICReg fine-tuned DINOv3-SAT + Reg4 + Swin + ConvNeXt
    pure-change space + surgical 1-stratum noise-only Clean-Anchor CORAL (only ~20% noisy>4.5 touched;
    80% non-noisy 100% untouched!) + Sinkhorn-balanced K=6 clustering + strict Scorecard V2.1 audit.

Compliance:
  - ZERO external labeled data, ZERO CLIP/VLM/SAM/prompts, ZERO AI image viewing.
  - ZERO auto-submit (respects 3/3 daily quota used for 2026-11-27 UTC).
  - SEED = 42 deterministic.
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
CKPT_DIR = DATA / "models" / "exp18_v6_hybrid_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SUB_PATH = DATA / "submissions" / "exp18_v6_hybrid_sinkhorn_k6.csv"
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def build_change_residual(p: np.ndarray, q: np.ndarray, n_comp: int = 32) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    q_hat = np.zeros_like(q)
    for tr, va in kf.split(p):
        q_hat[va] = Ridge(alpha=10.0).fit(p[tr], q[tr]).predict(p[va])
    return normalize(PCA(n_comp, random_state=SEED).fit_transform(normalize(q - q_hat))).astype(np.float32)


def oof_kr_noise_only(X: np.ndarray, C: np.ndarray, alpha: float = 3.0, gamma: float = 0.25) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        X_hat[va] = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(C[tr], X[tr]).predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


def coral_to_clean_only(X: np.ndarray, mask_src: np.ndarray, mask_clean: np.ndarray, reg: float = 0.02) -> np.ndarray:
    out = X.copy().astype(np.float64)
    Xs, Xt = out[mask_src], out[mask_clean]
    mu_s, mu_t = Xs.mean(axis=0), Xt.mean(axis=0)
    Cs = np.cov(Xs - mu_s, rowvar=False) + reg * np.eye(X.shape[1])
    Ct = np.cov(Xt - mu_t, rowvar=False) + reg * np.eye(X.shape[1])
    es, Vs = eigh(Cs)
    et, Vt = eigh(Ct)
    es, et = np.maximum(es, 1e-6), np.maximum(et, 1e-6)
    out[mask_src] = (Xs - mu_s) @ ((Vs / np.sqrt(es)) @ Vs.T) @ ((Vt * np.sqrt(et)) @ Vt.T) + mu_t
    return out


def surgical_noise_deconfound(X: np.ndarray, noisy_mask: np.ndarray, noise_vals: np.ndarray,
                              k: int = 15, max_beta: float = 0.70, temp: float = 0.15, reg: float = 0.02) -> np.ndarray:
    """Surgical 1-stratum deconfounding: ONLY noisy>4.5 (~20%) touched; 80% non-noisy 100% untouched!"""
    Z = X.copy().astype(np.float64)
    idx_clean = np.where(~noisy_mask)[0]
    idx_noisy = np.where(noisy_mask)[0]
    X_clean = Z[idx_clean]
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X_clean)
    dists, nb = nn.kneighbors(Z[idx_noisy])
    sims = 1.0 - dists
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / temp)
    w /= w.sum(axis=1, keepdims=True)
    clean_bar = normalize(np.einsum("ij,ijd->id", w, X_clean[nb]))
    sev = np.clip((noise_vals[idx_noisy] - 4.0) / 5.0, 0.35, 1.0)[:, None]
    Z[idx_noisy] = (1.0 - max_beta * sev) * Z[idx_noisy] + (max_beta * sev) * clean_bar
    Z = coral_to_clean_only(Z, noisy_mask, ~noisy_mask, reg=reg)
    return normalize(Z).astype(np.float32)


def sinkhorn_assign(sim_matrix: np.ndarray, target_priors: np.ndarray, reg: float = 0.08, n_iters: int = 80) -> np.ndarray:
    """Balanced Sinkhorn-Knopp OT assignment matching target_priors for Macro-F1 safety."""
    N, K = sim_matrix.shape
    Q = np.exp((sim_matrix - sim_matrix.max(axis=1, keepdims=True)) / reg)
    r = np.ones(N, dtype=np.float64) / N
    c = target_priors.astype(np.float64) / target_priors.sum()
    for _ in range(n_iters):
        Q *= (r / (Q.sum(axis=1) + 1e-12))[:, None]
        Q *= (c / (Q.sum(axis=0) + 1e-12))[None, :]
    return Q.argmax(axis=1), Q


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


def eval_bootstrap_10(X: np.ndarray, full_labels: np.ndarray, K: int = 6, n_runs: int = 10) -> dict:
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris, min_js = [], []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=40, random_state=SEED + r + 1).fit_predict(X[sub_idx])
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

    # 4 independent pure-change backbones (upgraded with V6 VICReg DINOv3-SAT!)
    v6_chg = normalize(np.load(EMB6 / "sat_v6_impact_top20.npy").astype(np.float32) -
                       np.load(EMB6 / "sat_v6_pre_matched20.npy").astype(np.float32))
    v3_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) -
                       np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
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

    # Fuse 4 pure-change backbones (ZERO static post_cls/pre_cls, ZERO raw X_phys!)
    X_raw = normalize(np.hstack([1.4 * v_sat6, 1.0 * v_reg4, 0.7 * v_swin, 0.6 * v_conv]).astype(np.float32))

    # Surgical deconfounding: gentle OOF-KR on 5 corruptions + noise-only Clean-Anchor CORAL (only ~20% noisy>4.5!)
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)
    X_kr = oof_kr_noise_only(X_raw, C_cor, alpha=3.0, gamma=0.20)
    noisy_mask = df["post_noise_med"].values > 4.5
    Z_clean = surgical_noise_deconfound(X_kr, noisy_mask, df["post_noise_med"].values, k=15, max_beta=0.70, reg=0.02)

    # Audit Embedding Gates (V2.1)
    clean_strict = (~noisy_mask) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)
    ov_clean = eval_clean_knn_overlap(X_raw, Z_clean, clean_strict, k=15)
    g1_sig = eval_signal_floor(Z_clean, df)
    g3_emb = eval_nonlinear_confounders(Z_clean, df)
    g3_rf = eval_rf_r2(Z_clean, df)
    max_r2 = max(
        max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    )
    print(f"=== EXP-18 Embedding Audit (V6 VICReg + 3 Indep BB + Surgical Noise-Only CORAL) ===")
    print(f"  Clean_kNN_Ov={ov_clean:.4f} (>=0.65) | SignalFloor={g1_sig}")
    print(f"  Gate 3 Emb: max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} ([0.45,0.65]) | Hom={g3_emb['knn20_noise_homophily']:.3f}x ([0.90,1.50])")

    # Fit K=6 Spherical KMeans + Sinkhorn-Balanced Assignment (matching Macro-F1 prior safety)
    km6 = KMeans(n_clusters=6, n_init=80, random_state=SEED).fit(Z_clean)
    centers = normalize(km6.cluster_centers_)
    raw_lab = km6.labels_
    boot10 = eval_bootstrap_10(Z_clean, raw_lab, K=6, n_runs=10)

    # Transfer human-verified EXP-16 clean-core labels (n=235) via Hungarian matching to align cluster names!
    exp16_clean_idx = np.load(DATA / "models/exp16_cleancore_k6/clean_idx.npy")
    exp16_clean_lab = np.load(DATA / "models/exp16_cleancore_k6/clean_labels_K6.npy")
    exp16_map = {0: "Volcano", 1: "Hurricane", 2: "Explosion", 3: "Fire", 4: "Tsunami", 5: "Earthquake"}
    c2i = {c: i for i, c in enumerate(CLASSES)}
    exp16_clean_cls = np.array([c2i[exp16_map[int(c)]] for c in exp16_clean_lab])

    # Confusion matrix between EXP-18 clusters and human-named EXP-16 clean-core classes
    cmat = np.zeros((6, 6), dtype=np.int64)
    for idx_g, cls_i in zip(exp16_clean_idx, exp16_clean_cls):
        cmat[raw_lab[idx_g], cls_i] += 1
    ri, ci = linear_sum_assignment(-cmat)
    clu_to_cls = {int(r): CLASSES[int(c)] for r, c in zip(ri, ci)}
    clean_agree = float(cmat[ri, ci].sum() / len(exp16_clean_idx) * 100.0)
    print(f"\n  EXP-18 <-> EXP-16 Human-Verified Clean-Core Alignment: {clean_agree:.1f}% | Map={clu_to_cls}")

    # Sinkhorn-balanced probabilities (target priors: Eq=21%, Hur=18%, Vol=18%, Fire=16%, Tsu=15%, Exp=12%)
    target_prior_by_cls = {"Earthquake": 0.21, "Hurricane": 0.18, "Volcano": 0.18, "Fire": 0.16, "Tsunami": 0.15, "Explosion": 0.12}
    target_priors = np.array([target_prior_by_cls[clu_to_cls[k]] for k in range(6)], dtype=np.float64)
    sim_mat = Z_clean @ centers.T
    sink_lab, sink_prob = sinkhorn_assign(sim_mat, target_priors, reg=0.08, n_iters=80)

    # Full Scorecard V2.1 Audit on Sinkhorn-balanced EXP-18
    g1_bc = eval_bc_cnr(sink_lab, biome_ids, df)
    g1_pre = eval_pre_only_blindness(sink_lab, X_pre)
    g2_lobo = eval_lobo_change_lift(sink_lab, change_spaces, k=15)
    cor_eta2 = {c: round(anova_eta2(df[c].fillna(0).values, sink_lab), 4)
                for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
    vc = np.bincount(sink_lab, minlength=6)
    p = vc / vc.sum()
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(6))

    # Non-circular 5-CV from Swin+ConvNeXt ONLY
    X_ind = normalize(np.hstack([v_swin, v_conv]))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_ind = np.zeros_like(sink_lab)
    for tr, va in skf.split(X_ind, sink_lab):
        oof_ind[va] = LogisticRegression(C=1.0, max_iter=300, random_state=SEED).fit(X_ind[tr], sink_lab[tr]).predict(X_ind[va])
    f1_ind = float(f1_score(sink_lab, oof_ind, average="macro"))

    print(f"\n=== EXP-18 Final Scorecard V2.1 Audit (N=3,180) ===")
    print(f"  Gate 1: BC-CNR={g1_bc['bc_cnr']:.3f} (>=1.20) | wb_chg={g1_bc['wb_chg_eta2']:.4f} | BiomeNMI={g1_bc['biome_nmi']:.4f} (<=0.15) | PRE_ONLY_ARI={g1_pre['pre_only_ari']:.4f} (<=0.20)")
    print(f"  Gate 2: LOBO-15 = {g2_lobo}")
    print(f"  Gate 3: 5-Cor Cluster eta^2 (<0.05) = {cor_eta2} | max={max(cor_eta2.values()):.4f}")
    print(f"  Gate 4: 10-run Boot ARI mean={boot10['boot_ari_mean']:.4f}, min={boot10['boot_ari_min']:.4f}, minJ={boot10['min_cluster_jaccard_worst']:.4f}")
    print(f"  Gate 5: NormEnt={ent:.4f} (>=0.94) | Class % = { {clu_to_cls[k]: round(float(p[k]*100), 1) for k in range(6)} }")
    print(f"  Non-Circular 5-CV Macro F1 (Swin+ConvNeXt -> EXP-18): {f1_ind:.4f}")

    # Save Hilal-style reproducible checkpoint bundle + verified submission
    np.save(CKPT_DIR / "Z_clean.npy", Z_clean)
    joblib.dump({"centers": centers, "clu_to_cls": clu_to_cls, "target_priors": target_priors, "reg": 0.08}, CKPT_DIR / "exp18_model.joblib")
    sub = pd.DataFrame({"Id": ref["Id"].values, "Phenomenon": [clu_to_cls[int(c)] for c in sink_lab]})
    sub.to_csv(SUB_PATH, index=False)
    info = verify_submission(SUB_PATH)

    meta = {
        "decision": "MODIFIKASI",
        "classes": CLASSES,
        "cluster_to_class": clu_to_cls,
        "clean_core_alignment_pct": round(clean_agree, 2),
        "clean_knn_overlap": ov_clean,
        "signal_floor": g1_sig,
        "gate1_bc": g1_bc,
        "gate1_pre": g1_pre,
        "gate2_lobo": g2_lobo,
        "gate3_emb": g3_emb,
        "gate3_rf": g3_rf,
        "gate3_max_r2": round(max_r2, 4),
        "gate3_cluster_eta2": cor_eta2,
        "gate4_boot10": boot10,
        "gate5_norm_ent": round(ent, 4),
        "non_circular_swin_conv_f1": round(f1_ind, 4),
        "md5": info["md5"],
        "full_counts": {k: int(v) for k, v in sub["Phenomenon"].value_counts().items()},
    }
    with open(CKPT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved Hilal-style checkpoint bundle to {CKPT_DIR} & verified CSV: {SUB_PATH} (MD5={info['md5']})")


if __name__ == "__main__":
    main()
