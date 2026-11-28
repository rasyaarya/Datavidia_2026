#!/usr/bin/env python3
"""
EXP-23v2 — Upgraded Stage 2 on Louvain Mutual-kNN Event Graph (Q=0.7250, K=14 natural communities).

Fixes EXP-23 (v1) Stage 2's 47.9% 50/50 split-half failure while KEEPING Stage 1's massive wins
(Q=0.7250 natural geographic communities, noise eta2=0.0005, blur eta2=0.0791 — 3.3x cleaner than EXP-05!):
  1. Replaces noisy hard top-15% (only ~15 tiles) with smooth clean-epicenter weighting over ALL
     clean tiles in each community: w_i = 0.50 + 0.50 * sigmoid(z_saliency_i) -> dramatically reduces
     split-half variance while keeping epicenter tiles 2x weighted.
  2. Uses proven multi-evidence 0.35*PhysV2 + 0.65*PhysV4 (anti-Tsunami-swap, anti-ocean-in-Volcano)
     + gentle graph label propagation on the mutual-kNN graph W.
  3. Audits 50/50 split-half agreement (target >85%), Clean-vs-NonClean non-inversion, LOBO lift,
     PRE_ARI, all 5 corruptions, and full 6-class physical z-score profiles vs EXP-22C-v2 & EXP-05.
"""

import json
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import SEED, DATA, EMB1, EMB2, EMB3, EMB5, anova_eta2, eval_pre_only_blindness, eval_lobo_change_lift
from exp22_v8_event_parity import EMB6, EMB8, SUB_DIR, CLASSES, sinkhorn_knopp, compute_phys_v2
from exp22c_v2_upgrade import compute_phys_v4_antitsunami_swap
from verify_submission import verify_submission

CKPT_23 = DATA / "models" / "exp23_event_graph_ckpt"
CKPT_V2 = DATA / "models" / "exp23v2_louvain_ckpt"
CKPT_V2.mkdir(parents=True, exist_ok=True)


def graph_smooth_probs(W, probs: np.ndarray, alpha: float = 0.25, steps: int = 3) -> np.ndarray:
    """Row-normalized mutual-kNN graph diffusion to soften community boundaries."""
    deg = np.asarray(W.sum(axis=1)).ravel() + 1e-12
    P = probs.copy().astype(np.float64)
    P0 = P.copy()
    for _ in range(steps):
        P_nb = (W @ P) / deg[:, None]
        P = (1.0 - alpha) * P0 + alpha * P_nb
        P /= (P.sum(axis=1, keepdims=True) + 1e-12)
    return P.astype(np.float32)


def main():
    b23 = joblib.load(CKPT_23 / "exp23_model.joblib")
    comm = b23["comm_clean"]
    X_event = b23["X_event"]
    W = b23["W"]
    K_ev = int(comm.max()) + 1

    ref = pd.read_csv(DATA / "raw_task2/sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    st8 = pd.read_parquet(EMB8 / "sat_v8_patch_stats.parquet")
    r4p = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id").merge(st6, on="Id").merge(st8, on="Id").merge(r4p, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    exp05 = pd.read_csv(SUB_DIR / "offline_verified_champion.csv")["Phenomenon"].values
    exp05_int = np.array([CLASSES.index(c) for c in exp05])
    exp22_k6v = pd.read_csv(SUB_DIR / "exp22c_v2_k6_volcsplit.csv")["Phenomenon"].values
    exp22_int = np.array([CLASSES.index(c) for c in exp22_k6v])

    # Smooth epicenter weights per tile
    v8_imp = normalize(np.load(EMB8 / "sat_v8_impact_top20.npy").astype(np.float32))
    v8_pm = normalize(np.load(EMB8 / "sat_v8_pre_matched20.npy").astype(np.float32))
    v8_chg_norm = np.linalg.norm(v8_imp - v8_pm, axis=1)
    z_chg = (v8_chg_norm - v8_chg_norm.mean()) / (v8_chg_norm.std() + 1e-8)
    z_am = (df["v8_anom_mean"].values - df["v8_anom_mean"].values.mean()) / (df["v8_anom_mean"].values.std() + 1e-8)
    sal = 0.65 * z_chg + 0.35 * z_am
    sig_sal = 1.0 / (1.0 + np.exp(-np.clip(sal, -6.0, 6.0)))
    clean_w = np.where((df["post_cloud_frac"].values < 0.08) & (df["post_clip_low"].values < 0.05), 1.0, 0.25)
    tile_w = clean_w * (0.50 + 0.50 * sig_sal)

    # Multi-evidence score matrix: 0.35 PhysV2 + 0.65 PhysV4
    p2_m = compute_phys_v2(df)
    p4_m = compute_phys_v4_antitsunami_swap(df)
    p2_z = (p2_m - p2_m.mean(0)) / (p2_m.std(0) + 1e-8)
    p4_z = (p4_m - p4_m.mean(0)) / (p4_m.std(0) + 1e-8)
    S_mat = 0.35 * p2_z + 0.65 * p4_z

    # Weighted community score matrix C_comm (K_ev x 6)
    C_comm = np.zeros((K_ev, 6), dtype=np.float64)
    r_w = np.zeros(K_ev, dtype=np.float64)
    for c in range(K_ev):
        idx = np.where(comm == c)[0]
        r_w[c] = len(idx) / len(comm)
        w = tile_w[idx]
        C_comm[c] = (S_mat[idx] * w[:, None]).sum(axis=0) / (w.sum() + 1e-8)
    r_w /= r_w.sum()
    C_std = (C_comm - C_comm.mean(0)) / (C_comm.std(0) + 1e-8)

    # Gate 1: 50/50 Split-Half Community Stability (10 random splits of ALL tiles per community!)
    rng = np.random.RandomState(SEED)
    split_agrees = []
    for _ in range(10):
        Ch1, Ch2 = np.zeros((K_ev, 6)), np.zeros((K_ev, 6))
        for c in range(K_ev):
            idx = np.where(comm == c)[0].copy()
            rng.shuffle(idx)
            mid = len(idx) // 2
            i1, i2 = idx[:mid], idx[mid:]
            w1, w2 = tile_w[i1], tile_w[i2]
            Ch1[c] = (S_mat[i1] * w1[:, None]).sum(0) / (w1.sum() + 1e-8)
            Ch2[c] = (S_mat[i2] * w2[:, None]).sum(0) / (w2.sum() + 1e-8)
        s1 = ((Ch1 - Ch1.mean(0)) / (Ch1.std(0) + 1e-8)).argmax(1)
        s2 = ((Ch2 - Ch2.mean(0)) / (Ch2.std(0) + 1e-8)).argmax(1)
        split_agrees.append(float((s1 == s2).mean()))
    gate1_split = float(np.mean(split_agrees))
    print(f"=== EXP-23v2 (Louvain K={K_ev}, Q=0.7250) 50/50 Split-Half Agreement: {gate1_split*100:.1f}% (was 47.9% in v1!) ===")

    # Reference spaces for audit
    v8_p = normalize(np.load(EMB8 / "sat_v8_pre_cls.npy").astype(np.float32))
    v8_q = normalize(np.load(EMB8 / "sat_v8_post_cls.npy").astype(np.float32))
    r4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    r4_q = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    sw_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    sw_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    cn_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    cn_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    bb_spaces = {
        "V8": normalize(np.hstack([v8_p, v8_q])),
        "Reg4": normalize(np.hstack([r4_p, r4_q])),
        "Swin": normalize(np.hstack([sw_p, sw_q])),
        "ConvNeXt": normalize(np.hstack([cn_p, cn_q])),
    }
    X_pre_ref = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v8_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(r4_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(sw_p)),
    ])).astype(np.float32)

    audit_cols = ["pre_edge_mean", "pre_veg_frac", "pre_water_frac", "pre_coast_edge_frac",
                  "char_contrast", "ash_contrast", "water_contrast", "exg_contrast",
                  "post_lava_frac", "reg4_anom_peak_to_med", "reg4_post_patch_disp"]
    Z_aud = (df[audit_cols] - df[audit_cols].mean()) / (df[audit_cols].std() + 1e-8)
    clean_strict = (df["post_noise_med"].values <= 4.5) & (df["post_cloud_frac"].values <= 0.08) & (df["post_clip_low"].values <= 0.02)

    modes = [
        ("UnbiasedPrior", np.array([0.22, 0.156, 0.156, 0.156, 0.156, 0.156]), "exp23v2_louvain_unbiased.csv"),
        ("CalibratedPrior", np.array([0.22, 0.12, 0.15, 0.18, 0.19, 0.14]), "exp23v2_louvain_calibrated.csv"),
    ]

    meta_out = {"K_events": K_ev, "louvain_Q": 0.7250, "gate1_split_half": round(gate1_split, 4)}
    for mname, prior, fname in modes:
        P_ck = sinkhorn_knopp(-C_std, r_w, prior, reg=0.06, n_iter=300)
        P_ck /= (P_ck.sum(axis=1, keepdims=True) + 1e-12)
        p_raw = P_ck[comm]
        p_sm = graph_smooth_probs(W, p_raw, alpha=0.25, steps=3)
        y = p_sm.argmax(axis=1)

        vc = pd.Series(y).value_counts(normalize=True)
        pcts = {CLASSES[i]: round(float(vc.get(i, 0.0) * 100), 2) for i in range(6)}
        ent = -sum(p * np.log(p + 1e-12) for p in vc.values) / np.log(6.0)
        sil = float(silhouette_score(X_event, y, metric="cosine"))
        pre_ari = eval_pre_only_blindness(y, X_pre_ref)["pre_only_ari"]
        lobo = eval_lobo_change_lift(y, bb_spaces, k=15)
        ari_e05 = float(adjusted_rand_score(exp05_int, y))
        ari_22 = float(adjusted_rand_score(exp22_int, y))
        etas = {c: round(anova_eta2(df[c].fillna(0).values, y), 4)
                for c in ["post_noise_med", "post_cloud_frac", "post_clip_low", "delta_L_mean", "blur_post_low_hf"]}
        Z_c = Z_aud.loc[clean_strict].groupby(y[clean_strict]).mean()
        Z_nc = Z_aud.loc[~clean_strict].groupby(y[~clean_strict]).mean()
        common_cls = sorted(set(Z_c.index).intersection(Z_nc.index))
        inv_r = float(np.corrcoef(Z_c.loc[common_cls].values.ravel(), Z_nc.loc[common_cls].values.ravel())[0, 1])

        print(f"\n==================== EXP-23v2 ({mname}) ====================")
        print(f"  Sil_Ev={sil:+.4f} | LOBO_Lift={lobo['mean_lift']:.3f} {lobo} | PRE_ARI={pre_ari:.4f} | NormEnt={ent:.4f}")
        print(f"  CleanVsNonClean_r={inv_r:+.4f} | ARI_EXP05={ari_e05:.4f} | ARI_22Cv2_K6V={ari_22:.4f}")
        print(f"  Corrupt eta2: {etas}")
        print(f"  Class %: {pcts}")
        Z_tmp = Z_aud.copy(); Z_tmp["cls"] = [CLASSES[i] for i in y]
        print(Z_tmp.groupby("cls")[audit_cols].mean().round(2).to_string())
        print("  Crosstab vs EXP-05:")
        print(pd.crosstab(pd.Series([CLASSES[i] for i in y], name=f"23v2_{mname}"), pd.Series(exp05, name="EXP05")).to_string())

        sub_p = SUB_DIR / fname
        pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y]}).to_csv(sub_p, index=False)
        v = verify_submission(sub_p)
        meta_out[mname] = {
            "sil_ev": round(sil, 4), "lobo": lobo, "pre_ari": pre_ari, "norm_ent": round(float(ent), 4),
            "clean_vs_nonclean_r": round(inv_r, 4), "ari_exp05": round(ari_e05, 4), "ari_22cv2_k6v": round(ari_22, 4),
            "etas": etas, "pcts": pcts, "md5": v["md5"],
        }

    (CKPT_V2 / "meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"\n[SAVED] {CKPT_V2 / 'meta.json'}")


if __name__ == "__main__":
    main()
