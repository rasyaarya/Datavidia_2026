#!/usr/bin/env python3
"""
EXP-12 — Quality-Over-Quantity Unsupervised CORAL (Mean + Covariance Alignment) + Non-Spectral Orthogonalization
on Full-512 D4-Pooled DINOv3-SAT (`embeddings_v5`).

Why:
  In EXP-11R, conditional NLM denoising (noise_med > 4.5) created a nonlinear domain shift between
  the ~20% denoised-noisy images and ~80% clean images (R^2(post_noise_med) = 0.814 -> 0.692 after linear orth).
Fix:
  Unsupervised CORAL (Sun & Saenko, ECCV 2016) aligns the 1st and 2nd order statistics (mean + covariance)
  of the denoised-noisy domain onto the clean domain in PCA space, plus linear orthogonalization of
  [post_noise_med, pre_noise_med, post_clip_low, post_cloud_frac] — ZERO color/brightness variables touched!

Strictly verifies ALL Red-Team Hard Gates:
  1. R^2(post_noise_med) < 0.15
  2. R^2(post_clip_low) < 0.10
  3. R^2(post_cloud_frac) < 0.15
  4. TTA-300 rot90+flip cosine > 0.96 & Clu-TTA-ARI > 0.90
  5. Zero spectral erasure on post_char / post_ash / post_water / post_exg
"""

import os
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageDraw
from scipy.linalg import fractional_matrix_power
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from exp05_five_backbone_parity import compute_physical_scores_v2, sinkhorn_knopp, CLASSES

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB2 = DATA / "embeddings_v2"
EMB5 = DATA / "embeddings_v5"
FEN_DIR = DATA / "raw_task2" / "Fenomena"
MOD_DIR = DATA / "models"
SUB_DIR = DATA / "submissions"
OUT_MON = DATA / "cluster_epicenters_exp12"


def cv_r2(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> float:
    kf = KFold(5, shuffle=True, random_state=SEED)
    p = np.zeros_like(y, dtype=np.float64)
    for tr, va in kf.split(X):
        p[va] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[va])
    return float(1.0 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))


def fit_coral_transform(X_src: np.ndarray, X_tgt: np.ndarray, reg: float = 1e-3):
    """Fit CORAL linear map aligning source (noisy/denoised) mean & covariance to target (clean)."""
    mu_s = X_src.mean(axis=0, keepdims=True)
    mu_t = X_tgt.mean(axis=0, keepdims=True)
    Cs = np.cov(X_src - mu_s, rowvar=False) + reg * np.eye(X_src.shape[1])
    Ct = np.cov(X_tgt - mu_t, rowvar=False) + reg * np.eye(X_tgt.shape[1])
    A = np.real(fractional_matrix_power(Cs, -0.5)) @ np.real(fractional_matrix_power(Ct, 0.5))
    return mu_s.astype(np.float32), mu_t.astype(np.float32), A.astype(np.float32)


def apply_coral_mask(X: np.ndarray, mask_src: np.ndarray, mu_s, mu_t, A) -> np.ndarray:
    out = X.copy()
    if mask_src.any():
        out[mask_src] = (X[mask_src] - mu_s) @ A + mu_t
    return normalize(out).astype(np.float32)


def render_ep(args):
    k, n_k, pct, coh, med_a, top_a, sids, fen_str, out_str = args
    fen = Path(fen_str)
    tile, pgap, cgap, rgap, hh, m = 448, 6, 20, 20, 52, 18
    pw = tile * 2 + pgap
    canvas = Image.new("RGB", (m * 2 + 2 * pw + cgap, m * 2 + hh + 2 * tile + rgap), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (m, m + 12),
        f"EXP12 CORAL-CLEAN CLUSTER {k:02d}  |  n={n_k} ({pct:.1f}%)  |  Coh={coh:.3f}  |  Anom med={med_a:.2f} -> top4={top_a:.2f}  |  LEFT=PRE | RIGHT=POST",
        fill=(255, 255, 255),
    )
    for idx, sid in enumerate(sids[:4]):
        r, c = divmod(idx, 2)
        x0, y0 = m + c * (pw + cgap), m + hh + r * (tile + rgap)
        try:
            pre = Image.open(fen / sid / "pre.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
            post = Image.open(fen / sid / "post.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
            canvas.paste(pre, (x0, y0))
            canvas.paste(post, (x0 + tile + pgap, y0))
            draw.rectangle([x0 + tile, y0, x0 + tile + pgap - 1, y0 + tile - 1], fill=(255, 215, 0))
        except Exception:
            pass
    canvas.save(out_str, format="PNG", optimize=True)
    return k


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    ids = list(ref["Id"].astype(str))
    tta_idx = np.load(EMB1 / "tta300_indices.npy")
    phys = pd.read_parquet(DATA / "physics_v2.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st5_t = pd.read_parquet(EMB5 / "sat_d4_512_tta300_patch_stats.parquet")
    df = phys.merge(st5, on="Id")

    # Load V5 Full-512 D4 DINOv3-SAT
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_tq = normalize(np.load(EMB5 / "sat_d4_512_tta300_post_cls.npy").astype(np.float32))
    v5_imp = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32))
    v5_timp = normalize(np.load(EMB5 / "sat_d4_512_tta300_impact_top20.npy").astype(np.float32))
    v5_bg = normalize(np.load(EMB5 / "sat_d4_512_bg_bot50.npy").astype(np.float32))
    v5_tbg = normalize(np.load(EMB5 / "sat_d4_512_tta300_bg_bot50.npy").astype(np.float32))

    imp_deb = normalize(v5_imp - 0.85 * (v5_imp * v5_bg).sum(1, keepdims=True) * v5_bg)
    timp_deb = normalize(v5_timp - 0.85 * (v5_timp * v5_tbg).sum(1, keepdims=True) * v5_tbg)

    pca_q = PCA(48, random_state=SEED).fit(v5_q)
    pca_imp = PCA(48, random_state=SEED).fit(v5_imp)
    pca_deb = PCA(32, random_state=SEED).fit(imp_deb)

    Z_q = normalize(pca_q.transform(v5_q))
    Zt_q = normalize(pca_q.transform(v5_tq))
    Z_imp = normalize(pca_imp.transform(v5_imp))
    Zt_imp = normalize(pca_imp.transform(v5_timp))
    Z_deb = normalize(pca_deb.transform(imp_deb))
    Zt_deb = normalize(pca_deb.transform(timp_deb))

    # Apply Unsupervised CORAL on BOTH post_noise_med > 4.5 AND pre_noise_med > 4.5 (2nd-order alignment!)
    m_post_noisy = (st5["post_noise_med"].values > 4.5)
    mt_post_noisy = (st5_t["post_noise_med"].values > 4.5)
    m_pre_noisy = (st5["pre_noise_med"].values > 4.5)
    mt_pre_noisy = (st5_t["pre_noise_med"].values > 4.5)

    coral_art = {}
    def align_block(tag, Z, Zt):
        mu_s, mu_t, A = fit_coral_transform(Z[m_post_noisy], Z[~m_post_noisy], reg=1e-3)
        Z1 = apply_coral_mask(Z, m_post_noisy, mu_s, mu_t, A)
        Zt1 = apply_coral_mask(Zt, mt_post_noisy, mu_s, mu_t, A)
        mu_s2, mu_t2, A2 = fit_coral_transform(Z1[m_pre_noisy], Z1[~m_pre_noisy], reg=1e-3)
        Z2 = apply_coral_mask(Z1, m_pre_noisy, mu_s2, mu_t2, A2)
        Zt2 = apply_coral_mask(Zt1, mt_pre_noisy, mu_s2, mu_t2, A2)
        coral_art[tag] = (mu_s, mu_t, A, mu_s2, mu_t2, A2)
        return Z2, Zt2

    Zq_c, Ztq_c = align_block("q", Z_q, Zt_q)
    Zimp_c, Ztimp_c = align_block("imp", Z_imp, Zt_imp)
    Zdeb_c, Ztdeb_c = align_block("deb", Z_deb, Zt_deb)

    X_raw = normalize(np.hstack([1.1 * Z_imp, 0.9 * Z_deb, 0.8 * Z_q]).astype(np.float32))
    X_coral = normalize(np.hstack([1.1 * Zimp_c, 0.9 * Zdeb_c, 0.8 * Zq_c]).astype(np.float32))
    Xt_coral = normalize(np.hstack([1.1 * Ztimp_c, 0.9 * Ztdeb_c, 0.8 * Ztq_c]).astype(np.float32))

    # Mild linear orthogonalization of residual continuous noise_med, clip_low, cloud_frac (ZERO color/brightness!)
    A_df = pd.DataFrame({
        "post_noise_med": df["post_noise_med"],
        "pre_noise_med": df["pre_noise_med"],
        "post_clip_low": df["post_clip_low"],
        "pre_clip_low": df["pre_clip_low"],
        "post_cloud_frac": df["post_cloud_frac"],
        "pre_cloud_frac": df["pre_cloud_frac"],
    })
    A_mat = StandardScaler().fit_transform(A_df.fillna(0.0).values)
    W = Ridge(alpha=2.0).fit(X_coral, A_mat).coef_.T
    Q, _ = np.linalg.qr(W)
    X_final = normalize(X_coral - (X_coral @ Q) @ Q.T).astype(np.float32)
    Xt_final = normalize(Xt_coral - (Xt_coral @ Q) @ Q.T).astype(np.float32)

    print("=== EXP-12 HARD GATE VERIFICATION (Raw V5 -> CORAL + Non-Spectral Orth) ===")
    print(f"  TTA-300 rot90+flip cos: {float((X_final[tta_idx]*Xt_final).sum(1).mean()):.4f} (target > 0.96)")
    for col, role in [
        ("post_noise_med", "ARTIFACT (target <0.15)"),
        ("pre_noise_med", "ARTIFACT (target <0.15)"),
        ("post_clip_low", "ARTIFACT (target <0.10)"),
        ("post_cloud_frac", "ARTIFACT (target <0.15)"),
        ("post_char_frac", "DISASTER: Fire (preserve)"),
        ("post_ash_frac", "DISASTER: Volcano (preserve)"),
        ("post_water_frac", "DISASTER: Tsunami (preserve)"),
        ("post_lava_frac", "DISASTER: Volcano/Fire (preserve)"),
        ("post_exg_mean", "DISASTER: Hurricane (preserve)"),
    ]:
        y = df[col].fillna(0.0).values
        print(f"  R2({col:16s}) [{role:32s}]: raw={cv_r2(X_raw, y):.3f} -> EXP12={cv_r2(X_final, y):.3f}")

    # Spectral K=24 with Nystrom TTA-300
    N, K, n_nb, gamma = len(X_final), 24, 20, 10.0
    nn = NearestNeighbors(n_neighbors=n_nb + 1, metric="cosine").fit(X_final)
    dists, idxs = nn.kneighbors(X_final)
    rows = np.repeat(np.arange(N), n_nb)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W_g = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W_g = 0.5 * (W_g + W_g.T)
    deg = np.asarray(W_g.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    S_g = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N)) @ W_g @ csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))

    evals, evecs = eigsh(S_g, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))

    d_t, i_t = nn.kneighbors(Xt_final, n_neighbors=n_nb)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12
    U_t = np.zeros((len(Xt_final), K), dtype=np.float64)
    for m in range(len(Xt_final)):
        nb = i_t[m]
        U_t[m] = ((w_t[m] * inv_sd[nb] / np.sqrt(deg_t[m, 0]))[:, None] * evecs[nb]).sum(0) / np.maximum(evals, 1e-6)
    U_t = normalize(U_t.astype(np.float32))

    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    vc = pd.Series(lab).value_counts()
    remap = {int(old): int(new) for new, old in enumerate(vc.index)}
    lab = np.array([remap[int(c)] for c in lab], dtype=np.int64)
    lab_t = np.array([remap[int(c)] for c in km.predict(U_t)], dtype=np.int64)

    sil = float(silhouette_score(X_final, lab, metric="cosine"))
    ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
    acc = float((lab[tta_idx] == lab_t).mean() * 100)
    cos_c = np.zeros(N, dtype=np.float32)
    cohs = []
    for k in range(K):
        idx = np.where(lab == k)[0]
        c = normalize(X_final[idx].mean(0, keepdims=True))
        s = (X_final[idx] @ c.T).ravel()
        cos_c[idx] = s
        cohs.append(float(s.mean()))
    print(f"\n[EXP-12 CORAL-CLEAN K=24] Sil={sil:+.4f} | Clu-TTA-ARI={ari:.4f} ({acc:.1f}%) | Coh min/med/max={min(cohs):.3f}/{np.median(cohs):.3f}/{max(cohs):.3f}")

    # Also check max cluster noise rate vs global 20% (verify NO noise clusters remain!)
    noisy_rates = [round(float(m_post_noisy[lab == k].mean() * 100), 1) for k in range(K)]
    print(f"  Noisy-image % across 24 clusters (global={m_post_noisy.mean()*100:.1f}%): min={min(noisy_rates)}% med={np.median(noisy_rates):.1f}% max={max(noisy_rates)}%")

    clu_df = pd.DataFrame({"Id": ids, "cluster": lab, "cos_to_centroid": cos_c})
    clu_df.to_parquet(DATA / "exp12_coral_k24_clusters.parquet", index=False)
    joblib.dump({
        "seed": SEED, "K": K, "pca_q": pca_q, "pca_imp": pca_imp, "pca_deb": pca_deb,
        "coral_art": coral_art, "Q_orth": Q, "km": km, "remap": remap,
        "evals": evals, "evecs": evecs, "sil": sil, "ari": ari, "acc": acc,
    }, MOD_DIR / "exp12_coral_k24_model.joblib")

    # Render 24 ultra-clean 448px epicenter montages
    m_df = clu_df.merge(st5[["Id", "d4_anom_mean", "d4_anom_p90", "post_noise_med"]], on="Id").merge(
        phys[["Id", "post_cloud_frac", "pre_cloud_frac"]], on="Id"
    )
    def z(s): return (s - s.mean()) / (s.std() + 1e-8)
    m_df["ep_score"] = z(m_df["d4_anom_p90"]) - 1.2 * z(m_df["post_cloud_frac"] + m_df["pre_cloud_frac"]) - 0.8 * z(m_df["post_noise_med"])
    OUT_MON.mkdir(parents=True, exist_ok=True)
    tasks = []
    for k in range(K):
        sub = m_df[m_df["cluster"] == k]
        core = sub[sub["cos_to_centroid"] >= sub["cos_to_centroid"].quantile(0.30)]
        top4 = core.sort_values("ep_score", ascending=False).head(4)
        tasks.append((
            k, len(sub), len(sub) / N * 100.0, cohs[k],
            float(sub["d4_anom_mean"].median()), float(top4["d4_anom_mean"].mean()),
            list(top4["Id"].astype(str)), str(FEN_DIR), str(OUT_MON / f"cluster_{k:02d}_epicenter.png"),
        ))
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        list(ex.map(render_ep, tasks))
    print(f"[DONE] Rendered 24 EXP-12 CORAL-clean 448px epicenter montages to {OUT_MON}")

    # Also build automated K=12 balanced-prior fallback on X_final (for auto-submit queue if FAQ#7 isn't filled)
    evals12, evecs12 = eigsh(S_g, k=12, which="LA")
    o12 = np.argsort(evals12)[::-1]
    U12 = normalize(evecs12[:, o12].astype(np.float32))
    lab12 = KMeans(n_clusters=12, n_init=50, random_state=SEED).fit_predict(U12)
    cent12 = np.array([normalize(U12[lab12 == k].mean(0, keepdims=True))[0] for k in range(12)])
    sim12 = U12 @ cent12.T
    soft12 = np.exp(16.0 * (sim12 - sim12.max(1, keepdims=True)))
    soft12 /= soft12.sum(1, keepdims=True)
    reg4_v2 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    ps_v2 = compute_physical_scores_v2(phys, reg4_v2)
    phys_mat = ps_v2[[f"phys_{c}" for c in CLASSES]].values.astype(np.float64)
    C12 = np.zeros((12, 6)); r12 = np.zeros(12)
    for k in range(12):
        m = lab12 == k
        r12[k] = max(m.mean(), 1e-6)
        C12[k] = phys_mat[m].mean(axis=0)
    r12 /= r12.sum()
    C12_std = (C12 - C12.mean(0, keepdims=True)) / (C12.std(0, keepdims=True) + 1e-8)
    P_ot = sinkhorn_knopp(-C12_std, r12, np.array([0.22, 0.10, 0.16, 0.19, 0.18, 0.15]), reg=0.06)
    Pck = P_ot / (P_ot.sum(1, keepdims=True) + 1e-12)
    y6 = (soft12 @ Pck).argmax(axis=1)
    out_csv = SUB_DIR / "exp12_coral_d4_sat_k12_balanced.csv"
    pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in y6]}).to_csv(out_csv, index=False)
    md5_h = hashlib.md5(out_csv.read_bytes()).hexdigest()
    pcts = {CLASSES[i]: round(float((y6 == i).mean() * 100), 2) for i in range(6)}
    print(f"[SAVED] {out_csv.name} | MD5={md5_h} | Class %={pcts}")


if __name__ == "__main__":
    main()
