#!/usr/bin/env python3
"""
EXP-14: Corruption-Free Event-Level Clustering (PRE + POST + Change, all deconfounded via
        OOF KernelRidge + Clean-Anchor kNN Projection + Corrupted-Only CORAL) +
        Crisp Epicenter-Sorted Clean Montages (K=16) for Human FAQ #7 Naming.

Compliance:
  - 100% pure-vision pretrained models (DINOv3-SAT, DINOv2-Reg4, Swin-Large, ConvNeXt-Large).
  - ZERO external labeled data, ZERO CLIP/VLM/SAM/prompts, ZERO synthetic data, ZERO AI image viewing.
  - SEED = 42 deterministic.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import (
    SEED, DATA, EMB1, EMB2, EMB3, EMB5,
    anova_eta2, eval_nonlinear_confounders,
)

MOD_DIR = DATA / "models" / "exp14_event_k16"
MOD_DIR.mkdir(parents=True, exist_ok=True)
FEN_DIR = DATA / "raw_task2" / "Fenomena"
MONTAGE_DIR = DATA / "cluster_montages_exp14_k16"
MONTAGE_DIR.mkdir(parents=True, exist_ok=True)


def oof_kr_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 3.0, gamma: float = 0.20) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        kr = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(C[tr], X[tr])
        X_hat[va] = kr.predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


def coral_to_clean_only(X: np.ndarray, mask_src: np.ndarray, mask_clean: np.ndarray, reg: float = 0.02) -> np.ndarray:
    out = X.copy().astype(np.float64)
    Xs, Xt = out[mask_src], out[mask_clean]
    if len(Xs) < 20 or len(Xt) < 20:
        return out
    mu_s, mu_t = Xs.mean(axis=0), Xt.mean(axis=0)
    Cs = np.cov(Xs - mu_s, rowvar=False) + reg * np.eye(X.shape[1])
    Ct = np.cov(Xt - mu_t, rowvar=False) + reg * np.eye(X.shape[1])
    es, Vs = eigh(Cs)
    et, Vt = eigh(Ct)
    es, et = np.maximum(es, 1e-6), np.maximum(et, 1e-6)
    Cs_inv_sqrt = (Vs / np.sqrt(es)) @ Vs.T
    Ct_sqrt = (Vt * np.sqrt(et)) @ Vt.T
    out[mask_src] = (Xs - mu_s) @ Cs_inv_sqrt @ Ct_sqrt + mu_t
    return out


def clean_anchor_plus_coral(X: np.ndarray, clean_mask: np.ndarray, severity: np.ndarray,
                            strata_cor: list, k: int = 15, max_beta: float = 0.65,
                            temp: float = 0.15, coral_reg: float = 0.02) -> np.ndarray:
    Z = X.copy().astype(np.float64)
    idx_clean = np.where(clean_mask)[0]
    idx_cor = np.where(~clean_mask)[0]
    X_clean = Z[idx_clean]
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X_clean)
    dists, nb_local = nn.kneighbors(Z[idx_cor])
    sims = 1.0 - dists
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / temp)
    w /= w.sum(axis=1, keepdims=True)
    clean_bar = normalize(np.einsum("ij,ijd->id", w, X_clean[nb_local]))
    betas = (max_beta * np.clip(severity[idx_cor], 0.0, 1.0))[:, None]
    Z[idx_cor] = (1.0 - betas) * Z[idx_cor] + betas * clean_bar
    for m_src in strata_cor:
        Z = coral_to_clean_only(Z, m_src & (~clean_mask), clean_mask, reg=coral_reg)
    Z = coral_to_clean_only(Z, ~clean_mask, clean_mask, reg=coral_reg)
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


def render_one_montage(args):
    k, n_total, pct, mean_cos, sections, fen_dir_str, out_path_str = args
    fen = Path(fen_dir_str)
    tile = 360
    panel_gap = 3
    pair_gap = 18
    row_gap = 14
    sec_header_h = 28
    top_header_h = 46
    margin = 16

    triple_w = tile * 3 + panel_gap * 2
    W = margin * 2 + 2 * triple_w + pair_gap
    H = margin + top_header_h + len(sections) * (sec_header_h + 2 * (tile + 18 + row_gap)) + margin

    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 10),
        f"EXP-14 EVENT CLUSTER {k:02d}  |  n = {n_total} ({pct:.1f}%)  |  MeanCos = {mean_cos:.3f}  |  Panels: PRE | POST | 2x |POST-PRE|",
        fill=(255, 255, 255),
    )

    y_cur = margin + top_header_h
    for sec_title, items in sections:
        draw.text((margin, y_cur + 4), sec_title, fill=(170, 225, 255))
        y_cur += sec_header_h
        for sub_row in range(2):
            for sub_col in range(2):
                idx_in_sec = sub_row * 2 + sub_col
                if idx_in_sec >= len(items):
                    continue
                sid, tag = items[idx_in_sec]
                x0 = margin + sub_col * (triple_w + pair_gap)
                draw.text((x0, y_cur), f"#{idx_in_sec+1}  Id={sid}  {tag}", fill=(220, 220, 220))
                img_y = y_cur + 16
                try:
                    pre = Image.open(fen / str(sid) / "pre.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    post = Image.open(fen / str(sid) / "post.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    diff_arr = np.clip(np.abs(np.asarray(post, dtype=np.int16) - np.asarray(pre, dtype=np.int16)) * 2.0, 0, 255).astype(np.uint8)
                    diff = Image.fromarray(diff_arr)
                    canvas.paste(pre, (x0, img_y))
                    canvas.paste(post, (x0 + tile + panel_gap, img_y))
                    canvas.paste(diff, (x0 + 2 * (tile + panel_gap), img_y))
                except Exception as e:
                    draw.text((x0 + 6, img_y + 10), f"ERR: {e}", fill=(255, 100, 100))
            y_cur += tile + 18 + row_gap

    canvas.save(out_path_str, optimize=True)
    return out_path_str


def main():
    print("Loading metadata & 4-backbone PRE/POST/Change embeddings...")
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)
    df["blur_pre_low_hf"] = -np.log1p(df["pre_hf_energy"] * 100.0)

    # Load 4 pure-vision backbones (PRE & POST)
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    reg4_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    reg4_q = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    # Reuse verified corruption-free pure-change representation from EXP-13D D1
    X_chg_clean = normalize(np.load(DATA / "models/exp13d_clean_anchor_coral/D1_ca_coral_b65_r02_Z.npy").astype(np.float32))

    # Build PRE event representation (4 backbones, weighted by satellite/DINO quality)
    X_pre_raw = normalize(np.hstack([
        1.3 * normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        1.1 * normalize(PCA(32, random_state=SEED).fit_transform(reg4_p)),
        0.7 * normalize(PCA(32, random_state=SEED).fit_transform(swin_p)),
        0.6 * normalize(PCA(32, random_state=SEED).fit_transform(conv_p)),
    ]).astype(np.float32))

    # Build POST event representation (4 backbones)
    X_post_raw = normalize(np.hstack([
        1.3 * normalize(PCA(32, random_state=SEED).fit_transform(v5_q)),
        1.1 * normalize(PCA(32, random_state=SEED).fit_transform(reg4_q)),
        0.7 * normalize(PCA(32, random_state=SEED).fit_transform(swin_q)),
        0.6 * normalize(PCA(32, random_state=SEED).fit_transform(conv_q)),
    ]).astype(np.float32))

    # Deconfound BOTH PRE and POST against ALL 5 synthetic corruptions so ZERO augmentation clusters form!
    cor_cols = ["post_noise_med", "pre_noise_med", "blur_post_low_hf", "blur_pre_low_hf",
                "post_clip_low", "post_cloud_frac", "pre_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)

    m_noisy = df["post_noise_med"].values > 4.5
    m_blur = df["blur_post_low_hf"].values > np.quantile(df["blur_post_low_hf"].values, 0.70)
    m_cloud = (df["post_cloud_frac"].values > 0.08) | (df["pre_cloud_frac"].values > 0.08)
    m_border = df["post_clip_low"].values > 0.02
    clean_strict = ~(m_noisy | m_blur | m_cloud | m_border)
    strata_cor = [m_noisy, m_blur, m_cloud, m_border]

    s_noise = np.clip((df["post_noise_med"].values - 3.5) / 5.0, 0.0, 1.0)
    q70_blur = np.quantile(df["blur_post_low_hf"].values, 0.70)
    q95_blur = np.quantile(df["blur_post_low_hf"].values, 0.95)
    s_blur = np.clip((df["blur_post_low_hf"].values - q70_blur) / (q95_blur - q70_blur + 1e-8), 0.0, 1.0)
    s_cloud = np.clip((np.maximum(df["post_cloud_frac"].values, df["pre_cloud_frac"].values) - 0.03) / 0.12, 0.0, 1.0)
    s_border = np.clip((df["post_clip_low"].values - 0.01) / 0.12, 0.0, 1.0)
    severity = np.maximum.reduce([s_noise, s_blur, s_cloud, s_border])
    severity[clean_strict] = 0.0

    print("Deconfounding PRE and POST blocks (OOF-KR + Clean-Anchor + Corrupted-Only CORAL)...")
    X_pre_kr = oof_kr_deconfound(X_pre_raw, C_cor, alpha=3.0, gamma=0.20)
    X_pre_clean = clean_anchor_plus_coral(X_pre_kr, clean_strict, severity, strata_cor, k=15, max_beta=0.55, coral_reg=0.02)

    X_post_kr = oof_kr_deconfound(X_post_raw, C_cor, alpha=3.0, gamma=0.20)
    X_post_clean = clean_anchor_plus_coral(X_post_kr, clean_strict, severity, strata_cor, k=15, max_beta=0.65, coral_reg=0.02)

    # Fuse Event (PRE + POST clean) + Pure Change (EXP-13D D1)
    Z_event = normalize(np.hstack([
        1.0 * X_pre_clean,
        0.8 * X_post_clean,
        0.5 * X_chg_clean,
    ]).astype(np.float32))
    # Reduce gently to 64D variance-preserving PCA for crisp clustering
    Z_64 = normalize(PCA(64, random_state=SEED).fit_transform(Z_event)).astype(np.float32)

    print("Auditing EXP-14 embedding against Gate 3 (Nonlinear Artifact Ceiling)...")
    g3_emb = eval_nonlinear_confounders(Z_64, df)
    g3_rf = eval_rf_r2(Z_64, df)
    max_r2 = max(
        max(g3_emb[c]["ridge_r2"], g3_emb[c]["knn15w_r2"], g3_rf[c])
        for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    )
    print(f"  [Gate 3 Emb] max_R2={max_r2:.4f} (<0.15) | SVC_AUC={g3_emb['svc_rbf_noise_auc']:.4f} ([0.45,0.65]) | "
          f"Hom={g3_emb['knn20_noise_homophily']:.3f}x ([0.90,1.50])")
    for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        print(f"    {c:18s}: Ridge={g3_emb[c]['ridge_r2']:+.4f} | kNN15w={g3_emb[c]['knn15w_r2']:+.4f} | RF={g3_rf[c]:+.4f}")

    K = 16
    km = KMeans(n_clusters=K, n_init=80, random_state=SEED)
    labels = km.fit_predict(Z_64)
    centers = normalize(km.cluster_centers_)
    cos_to_c = np.sum(Z_64 * centers[labels], axis=1)

    eta2_cor = {c: round(anova_eta2(df[c].fillna(0).values, labels), 4)
                for c in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
    max_eta2 = max(eta2_cor.values())
    g4_boot = eval_bootstrap_10(Z_64, labels, K=K, n_runs=10)
    sil_pre = float(silhouette_score(X_pre_raw, labels, metric="cosine"))

    print(f"\n=== EXP-14 Event Clustering (K={K}) Audit ===")
    print(f"  Cluster max corruption eta^2 = {max_eta2:.4f} (<0.05) | {eta2_cor}")
    print(f"  10-run 80% Bootstrap ARI: mean={g4_boot['boot_ari_mean']:.4f}, min={g4_boot['boot_ari_min']:.4f} | "
          f"minJaccard mean={g4_boot['min_cluster_jaccard_mean']:.4f}, worst={g4_boot['min_cluster_jaccard_worst']:.4f}")
    print(f"  PRE-region Cosine Silhouette = {sil_pre:+.4f}")

    # Save artifacts
    np.save(MOD_DIR / "Z_64.npy", Z_64)
    np.save(MOD_DIR / "labels_K16.npy", labels)
    np.save(MOD_DIR / "centers_K16.npy", centers)
    ids = ref["Id"].values
    pd.DataFrame({"Id": ids, "cluster": labels, "cos_to_centroid": cos_to_c}).to_parquet(
        MOD_DIR / "exp14_k16_clusters.parquet", index=False
    )

    # Compute real disaster-epicenter score (high DINOv3-SAT patch anomaly + physical contrast)
    def zscore(v):
        v = np.nan_to_num(v, nan=0.0)
        return (v - v.mean()) / (v.std() + 1e-8)

    epicenter_score = (
        1.5 * zscore(df["d4_anom_mean"].values) +
        0.5 * zscore(np.abs(df["char_contrast"].values)) +
        0.5 * zscore(np.abs(df["ash_contrast"].values)) +
        0.5 * zscore(np.abs(df["water_contrast"].values)) +
        0.5 * zscore(np.abs(df["exg_contrast"].values))
    )

    # Clean visual mask for human montage clarity (so user sees real disaster damage, not noise/clouds!)
    vis_clean = (
        (df["post_noise_med"].values < 4.5) &
        (df["post_cloud_frac"].values < 0.10) &
        (df["pre_cloud_frac"].values < 0.10) &
        (df["post_clip_low"].values < 0.02) &
        (df["post_hf_energy"].values > df["post_hf_energy"].quantile(0.20))
    )

    # Print per-cluster summary & prepare 16 epicenter montages
    print("\nCluster Summary (K=16):")
    tasks = []
    cluster_summary = []
    for k in range(K):
        idx_k = np.where(labels == k)[0]
        n_k = len(idx_k)
        pct = 100.0 * n_k / len(labels)
        mean_cos = float(cos_to_c[idx_k].mean())

        clean_k = idx_k[vis_clean[idx_k]]
        pool_k = clean_k if len(clean_k) >= 8 else idx_k

        # Section 1: Top-4 EPICENTER CLEAN tiles (highest disaster change score among clean members)
        ep_ord = pool_k[np.argsort(-epicenter_score[pool_k])]
        top4_ep = ep_ord[:4].tolist()

        # Section 2: Top-4 CENTROID CLEAN tiles (closest to cluster center, disjoint from top4_ep)
        cen_ord = pool_k[np.argsort(-cos_to_c[pool_k])]
        top4_cen = [i for i in cen_ord if i not in top4_ep][:4]
        if len(top4_cen) < 4:
            top4_cen = cen_ord[:4].tolist()

        sections = [
            ("SECTION 1 — TOP-4 EPICENTER (Highest Damage/Change Score, Clean Visuals)",
             [(ids[i], f"anom={df['d4_anom_mean'].iloc[i]:.2f} cos={cos_to_c[i]:.2f}") for i in top4_ep]),
            ("SECTION 2 — TOP-4 REGION CENTROID (Typical Event Location, Clean Visuals)",
             [(ids[i], f"cos={cos_to_c[i]:.2f} anom={df['d4_anom_mean'].iloc[i]:.2f}") for i in top4_cen]),
        ]
        out_path = str(MONTAGE_DIR / f"cluster_{k:02d}.png")
        tasks.append((k, n_k, pct, mean_cos, sections, str(FEN_DIR), out_path))

        row_stat = {
            "k": k, "n": n_k, "pct": round(pct, 1), "n_clean": int(len(clean_k)),
            "char": round(float(df["char_contrast"].iloc[idx_k].mean()), 3),
            "ash": round(float(df["ash_contrast"].iloc[idx_k].mean()), 3),
            "water": round(float(df["water_contrast"].iloc[idx_k].mean()), 3),
            "exg": round(float(df["exg_contrast"].iloc[idx_k].mean()), 3),
            "anom": round(float(df["d4_anom_mean"].iloc[idx_k].mean()), 3),
            "noise": round(float(df["post_noise_med"].iloc[idx_k].mean()), 2),
            "cloud": round(float(df["post_cloud_frac"].iloc[idx_k].mean()), 3),
        }
        cluster_summary.append(row_stat)
        print(f"  c{k:02d} | n={n_k:3d} ({pct:4.1f}%) | clean={len(clean_k):3d} | "
              f"char={row_stat['char']:+.3f} ash={row_stat['ash']:+.3f} wat={row_stat['water']:+.3f} "
              f"exg={row_stat['exg']:+.3f} anom={row_stat['anom']:.3f} | noise={row_stat['noise']:.2f} cld={row_stat['cloud']:.3f}")

    report = {
        "K": K,
        "gate3_emb": g3_emb,
        "gate3_rf": g3_rf,
        "max_r2": round(max_r2, 4),
        "cluster_eta2_cor": eta2_cor,
        "max_eta2_cor": max_eta2,
        "boot10": g4_boot,
        "pre_region_sil": round(sil_pre, 4),
        "clusters": cluster_summary,
    }
    with open(MOD_DIR / "exp14_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nRendering {len(tasks)} crisp 360px epicenter montages to {MONTAGE_DIR}...")
    with ProcessPoolExecutor(max_workers=8) as ex:
        list(ex.map(render_one_montage, tasks))
    print("DONE! All 16 EXP-14 epicenter montages rendered.")


if __name__ == "__main__":
    main()
