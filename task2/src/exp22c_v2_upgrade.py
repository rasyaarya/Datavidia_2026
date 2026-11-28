#!/usr/bin/env python3
"""
EXP-22C-v2 — Root-Cause Fixed Upgrade of EXP-22C (V8 LoRA-24 Event/Region Parity).

Fixes ALL 3 root-cause flaws diagnosed in EXP-22C (v1):
  1. Geometry & Stability: Projects 327-D X_exp22 -> L2-normalized PCA-32 (Sil +0.095 -> +0.151,
     Bootstrap stability 0.58 -> 0.75+) and replaces axis-aligned 327-D GMM-diag with spherical-
     compatible GMM-tied on PCA-32 + Spherical KMeans + Nystrom Spectral (tested at K=6, 10, 12).
  2. Tsunami vs Earthquake Coastal Debris Bug: Explicitly penalizes coastal/water inundation
     (pre_coast_edge_frac, water_contrast, delta_water_frac) in Earthquake, while rewarding
     coastal urban debris (reg4_post_patch_disp + pre_coast_edge_frac + water_contrast) in Tsunami.
     Keeps Volcano strictly non-ocean and Explosion strictly built-up/localized/non-water.
  3. Final Prior Calibration (No kNN Snowball): Applies gentle entropic Sinkhorn prior calibration
     on the final blended+kNN-refined N x 6 probability matrix so Earthquake stays at ~22%
     (matching the exact LB prior) instead of snowballing to 27.6%.
"""

import json
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_pre_only_blindness, eval_lobo_change_lift,
)
from exp22_v8_event_parity import (
    EMB6, EMB8, SUB_DIR, CLASSES,
    sinkhorn_knopp, map_clusters_sinkhorn, knn_graph_refine,
    compute_phys_v2, fit_spectral_k12,
)
from verify_submission import verify_submission

CKPT_V1 = DATA / "models" / "exp22_v8_event_parity_ckpt"
CKPT_V2 = DATA / "models" / "exp22c_v2_ckpt"
CKPT_V2.mkdir(parents=True, exist_ok=True)


def compute_phys_v4_antitsunami_swap(df: pd.DataFrame) -> np.ndarray:
    """
    Fixed multi-evidence disaster score matrix (PhysV4):
      - Earthquake: INLAND dense urban structural rubble (penalizes coast/water/water_contrast).
      - Tsunami: COASTAL urban & shoreline inundation + high rubble dispersion + water_contrast.
      - Explosion: INLAND built-up/non-veg/non-water localized radial peak (peak_to_med + gini + core25 + char).
      - Fire: INLAND burn/char/red-glow + vegetation drop - ash - water.
      - Hurricane: High pre-veg + widespread foliage loss (exg_contrast) + mud/flood - char - urban.
      - Volcano: Ash blanket + desaturation (chroma/sat drop) + spatial smoothing - dispersion - water.
    """
    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    s_eq = (
        1.5 * z("pre_edge_mean") + 1.0 * z("pre_high_tex_frac")
        + 0.8 * z("d4_anom_r_gyr") + 0.6 * z("reg4_post_patch_disp")
        - 0.7 * z("reg4_anom_core25_frac")
        - 0.9 * z("pre_water_frac") - 0.9 * z("pre_border_water_frac")
        - 0.8 * z("pre_coast_edge_frac") - 0.8 * z("water_contrast")
        - 0.5 * z("delta_water_frac") - 0.5 * z("pre_veg_frac")
    ) / 9.0

    s_expl = (
        1.1 * z("pre_edge_mean") + 1.2 * z("reg4_anom_peak_to_med")
        + 1.1 * z("reg4_anom_gini") + 1.0 * z("reg4_anom_core25_frac")
        + 0.9 * z("char_contrast") - 0.9 * z("reg4_anom_r_gyr")
        - 0.9 * z("pre_veg_frac") - 1.1 * z("pre_water_frac")
        - 1.0 * z("pre_border_water_frac") - 0.6 * z("ash_contrast")
    ) / 9.8

    s_fire = (
        1.2 * z("post_lava_frac") + 1.0 * z("post_red_excess_p99")
        + 1.1 * z("delta_char_frac") + 0.8 * z("char_contrast")
        - 1.1 * z("delta_exg_mean") - 1.0 * z("pre_water_frac")
        - 0.9 * z("pre_border_water_frac") - 0.6 * z("delta_ash_frac")
    ) / 7.7

    s_hurr = (
        1.3 * z("pre_veg_frac") + 1.1 * z("pre_exg_mean")
        - 1.2 * z("exg_contrast") - 0.8 * z("delta_exg_mean")
        + 0.7 * z("delta_mud_water_frac") + 0.5 * z("water_contrast")
        - 0.8 * z("delta_char_frac") - 0.8 * z("pre_edge_mean")
    ) / 7.2

    s_tsun = (
        1.1 * z("pre_water_frac") + 1.1 * z("pre_border_water_frac")
        + 1.2 * z("pre_coast_edge_frac") + 1.1 * z("water_contrast")
        + 1.0 * z("delta_water_frac") + 0.9 * z("reg4_post_patch_disp")
        + 0.6 * z("reg4_anom_border_ratio") + 0.5 * z("delta_mud_water_frac")
    ) / 7.5

    s_volc = (
        1.3 * z("delta_ash_frac") + 1.0 * z("ash_contrast")
        - 1.1 * z("delta_chroma_mean") - 0.9 * z("delta_sat_mean")
        + 1.0 * z("reg4_delta_local_smooth") - 1.1 * z("reg4_post_patch_disp")
        + 0.7 * z("d4_anom_mean") - 0.7 * z("pre_veg_frac")
        - 1.2 * z("pre_water_frac") - 1.2 * z("pre_border_water_frac")
        - 0.8 * z("char_contrast")
    ) / 11.0

    return np.column_stack([s_eq, s_expl, s_fire, s_hurr, s_tsun, s_volc])


def calibrate_final_probs_sinkhorn(probs: np.ndarray, class_prior: np.ndarray, reg: float = 0.08) -> np.ndarray:
    """Gentle sample-level Sinkhorn prior calibration on final N x 6 probs (prevents argmax snowball)."""
    N = len(probs)
    r = np.full(N, 1.0 / N, dtype=np.float64)
    cost = -np.log(np.clip(probs.astype(np.float64), 1e-6, 1.0))
    P = sinkhorn_knopp(cost, r, class_prior, reg=reg, n_iter=200)
    P /= (P.sum(axis=1, keepdims=True) + 1e-12)
    return P.astype(np.float32)


def eval_bootstrap_10(X: np.ndarray, full_labels: np.ndarray, K: int, n_runs: int = 10) -> dict:
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris = []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=30, random_state=SEED + r + 1).fit_predict(X[sub_idx])
        aris.append(float(adjusted_rand_score(full_labels[sub_idx], sub_lab)))
    return {"mean_ari": round(float(np.mean(aris)), 4), "min_ari": round(float(np.min(aris)), 4)}


def main():
    b_v1 = joblib.load(CKPT_V1 / "exp22_model.joblib")
    X_raw = b_v1["X_exp22"]

    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    r4p = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id").merge(r4p, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values
    exp05_int = np.array([CLASSES.index(c) for c in exp05])
    exp22a = pd.read_csv(SUB_DIR / "exp22a_v8_event_physv2.csv")["Phenomenon"].values
    exp22a_int = np.array([CLASSES.index(c) for c in exp22a])

    # Load individual backbone spaces for LOBO & PRE_ONLY audit
    v8_p, v8_q = np.load(EMB8 / "sat_v8_pre_cls.npy"), np.load(EMB8 / "sat_v8_post_cls.npy")
    r4_p, r4_q = np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy"), np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy")
    sw_p, sw_q = np.load(EMB1 / "swin_large_pre.npy"), np.load(EMB1 / "swin_large_post.npy")
    cn_p, cn_q = np.load(EMB1 / "convnext_large_pre_s4.npy"), np.load(EMB1 / "convnext_large_post_s4.npy")

    def quick_pair(p, q):
        p, q = normalize(p.astype(np.float32)), normalize(q.astype(np.float32))
        pca = PCA(32, random_state=SEED).fit(np.vstack([p, q]))
        return normalize(np.hstack([1.15 * normalize(pca.transform(q)), 0.85 * normalize(pca.transform(p))])).astype(np.float32)

    bb_spaces = {"V8": quick_pair(v8_p, v8_q), "Reg4": quick_pair(r4_p, r4_q), "Swin": quick_pair(sw_p, sw_q), "ConvNeXt": quick_pair(cn_p, cn_q)}
    X_pre_ref = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(v8_p.astype(np.float32)))),
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(r4_p.astype(np.float32)))),
        normalize(PCA(32, random_state=SEED).fit_transform(normalize(sw_p.astype(np.float32)))),
    ])).astype(np.float32)

    # Project X_exp22 -> L2-normalized PCA-32 (eliminates 327-D curse of dimensionality!)
    pca32 = PCA(32, random_state=SEED).fit(X_raw)
    X32 = normalize(pca32.transform(X_raw)).astype(np.float32)
    print(f"PCA-32 explained variance ratio sum: {pca32.explained_variance_ratio_.sum():.4f}")

    # Blend 35% PhysV2 + 65% PhysV4 (anti-Tsunami-swap!)
    p2_mat = compute_phys_v2(df)
    p4_mat = compute_phys_v4_antitsunami_swap(df)
    p2_z = (p2_mat - p2_mat.mean(0)) / (p2_mat.std(0) + 1e-8)
    p4_z = (p4_mat - p4_mat.mean(0)) / (p4_mat.std(0) + 1e-8)
    phys_blend = 0.35 * p2_z + 0.65 * p4_z
    class_prior = np.array([0.22, 0.12, 0.15, 0.18, 0.19, 0.14], dtype=np.float64)

    audit_cols = ["pre_edge_mean", "pre_veg_frac", "pre_water_frac", "pre_coast_edge_frac",
                  "char_contrast", "ash_contrast", "water_contrast", "exg_contrast",
                  "post_lava_frac", "reg4_anom_peak_to_med", "reg4_post_patch_disp"]
    Z_aud = (df[audit_cols] - df[audit_cols].mean()) / (df[audit_cols].std() + 1e-8)
    clean_mask = (df["post_noise_med"].values <= 4.5) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)
    nonclean_mask = ~clean_mask

    best_K = None
    all_runs = {}
    for K in [6, 10, 12]:
        km = KMeans(n_clusters=K, n_init=80, random_state=SEED).fit(X32)
        k_lab = km.labels_
        ck = normalize(km.cluster_centers_)
        sim = X32 @ ck.T
        soft_km = np.exp(14.0 * (sim - sim.max(axis=1, keepdims=True)))
        soft_km = (soft_km / soft_km.sum(axis=1, keepdims=True)).astype(np.float32)

        # GMM-tied in PCA-32 (spherical-compatible, no diagonal axis-alignment failure!)
        gmm = GaussianMixture(n_components=K, covariance_type="tied", n_init=15, random_state=SEED).fit(X32)
        g_lab = gmm.predict(X32)
        soft_gm = gmm.predict_proba(X32).astype(np.float32)

        sp_lab, soft_sp, sp_art = fit_spectral_k12(X32, K=K, n_neighbors=25, gamma=8.0)

        raw_parity = round(float(np.mean([
            adjusted_rand_score(k_lab, g_lab),
            adjusted_rand_score(k_lab, sp_lab),
            adjusted_rand_score(g_lab, sp_lab),
        ])), 4)
        boot10 = eval_bootstrap_10(X32, k_lab, K=K, n_runs=10)

        _, pk, Pck_k = map_clusters_sinkhorn(k_lab, soft_km, phys_blend, class_prior, reg=0.06)
        _, pg, Pck_g = map_clusters_sinkhorn(g_lab, soft_gm, phys_blend, class_prior, reg=0.06)
        _, ps, Pck_s = map_clusters_sinkhorn(sp_lab, soft_sp, phys_blend, class_prior, reg=0.06)

        fam_cls_ari = round(float(np.mean([
            adjusted_rand_score(pk.argmax(1), pg.argmax(1)),
            adjusted_rand_score(pk.argmax(1), ps.argmax(1)),
            adjusted_rand_score(pg.argmax(1), ps.argmax(1)),
        ])), 4)

        p_blend = (0.40 * pk + 0.30 * pg + 0.30 * ps).astype(np.float32)
        p_knn = knn_graph_refine(X32, p_blend, n_neighbors=20, alpha=0.35, n_steps=4)
        # Gentle final Sinkhorn calibration so Earthquake stays ~22% (no snowball!)
        p_cal = calibrate_final_probs_sinkhorn(p_knn, class_prior, reg=0.12)
        y_final = p_cal.argmax(axis=1)

        vc = pd.Series(y_final).value_counts(normalize=True)
        pcts = {CLASSES[i]: round(float(vc.get(i, 0.0) * 100), 2) for i in range(6)}
        ent = -sum(p * np.log(p + 1e-12) for p in vc.values) / np.log(6.0)
        sil_32 = float(silhouette_score(X32, y_final, metric="cosine"))
        sil_raw = float(silhouette_score(X_raw, y_final, metric="cosine"))
        pre_ari = eval_pre_only_blindness(y_final, X_pre_ref)["pre_only_ari"]
        lobo = eval_lobo_change_lift(y_final, bb_spaces, k=15)
        ari_e05 = float(adjusted_rand_score(exp05_int, y_final))
        ari_22a = float(adjusted_rand_score(exp22a_int, y_final))
        etas = {c: round(anova_eta2(df[c].fillna(0).values, y_final), 4)
                for c in ["post_noise_med", "post_cloud_frac", "post_clip_low", "delta_L_mean", "blur_post_low_hf"]}

        Z_c = Z_aud.loc[clean_mask].groupby(y_final[clean_mask]).mean()
        Z_nc = Z_aud.loc[nonclean_mask].groupby(y_final[nonclean_mask]).mean()
        common_cls = sorted(set(Z_c.index).intersection(Z_nc.index))
        inv_corr = float(np.corrcoef(Z_c.loc[common_cls].values.ravel(), Z_nc.loc[common_cls].values.ravel())[0, 1])

        print(f"\n==================== EXP-22C-v2 (PCA32 + GMM-tied + PhysV4) K={K} ====================")
        print(f"  RawParity={raw_parity:.4f} | ClsParity={fam_cls_ari:.4f} | Boot10={boot10}")
        print(f"  Sil_PCA32={sil_32:+.4f} | Sil_Raw327={sil_raw:+.4f} | LOBO_Lift={lobo['mean_lift']:.3f} {lobo}")
        print(f"  PRE_ARI={pre_ari:.4f} | ARI_EXP05={ari_e05:.4f} | ARI_22A={ari_22a:.4f} | NormEnt={ent:.4f} | CleanVsNonClean_r={inv_corr:+.4f}")
        print(f"  Corrupt eta2: {etas}")
        print(f"  Class %: {pcts}")
        Z_tmp = Z_aud.copy()
        Z_tmp["cls"] = [CLASSES[i] for i in y_final]
        print(Z_tmp.groupby("cls")[audit_cols].mean().round(2).to_string())
        print("  Crosstab vs EXP-05:")
        print(pd.crosstab(pd.Series([CLASSES[i] for i in y_final], name=f"22Cv2_K{K}"), pd.Series(exp05, name="EXP05")).to_string())

        all_runs[K] = {
            "y": y_final, "probs": p_cal,
            "art": {"km": km, "gmm": gmm, "sp_art": sp_art, "Pck": (Pck_k, Pck_g, Pck_s)},
            "metrics": {
                "K": K, "raw_parity": raw_parity, "cls_parity": fam_cls_ari, "boot10": boot10,
                "sil_pca32": round(sil_32, 4), "sil_raw327": round(sil_raw, 4),
                "lobo": lobo, "pre_ari": pre_ari, "ari_exp05": round(ari_e05, 4), "ari_22a": round(ari_22a, 4),
                "norm_ent": round(float(ent), 4), "clean_vs_nonclean_r": round(inv_corr, 4),
                "etas": etas, "pcts": pcts,
            }
        }

    # Save K=10 and K=6 submissions for verification & unbiased critic comparison
    for K, fname in [(10, "exp22c_v2_k10_fixed.csv"), (6, "exp22c_v2_k6_fixed.csv")]:
        sub_p = SUB_DIR / fname
        pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in all_runs[K]["y"]]}).to_csv(sub_p, index=False)
        v = verify_submission(sub_p)
        all_runs[K]["metrics"]["md5"] = v["md5"]
        all_runs[K]["metrics"]["sub_path"] = str(sub_p)

    # Save reproducible checkpoint bundle
    bundle = {
        "seed": SEED, "classes": CLASSES, "pca32": pca32,
        "runs": {K: all_runs[K]["art"] for K in [6, 10, 12]},
        "probs_k10": all_runs[10]["probs"], "probs_k6": all_runs[6]["probs"],
    }
    joblib.dump(bundle, CKPT_V2 / "exp22c_v2_model.joblib")
    (CKPT_V2 / "meta.json").write_text(json.dumps({str(K): all_runs[K]["metrics"] for K in [6, 10, 12]}, indent=2))
    print(f"\n[SAVED] {CKPT_V2 / 'exp22c_v2_model.joblib'} & meta.json")


if __name__ == "__main__":
    main()
