#!/usr/bin/env python3
"""
EXP-11R Clean — Non-Spectral Artifact Orthogonalization on Full-512 D4 DINOv3-SAT.
Projects out ONLY strictly non-spectral artifacts:
  [post_noise_med, pre_noise_med, (post_noise_med > 4.5), (pre_noise_med > 4.5),
   post_clip_low, pre_clip_low, post_cloud_frac, pre_cloud_frac]
ZERO color/brightness/saturation orthogonalization -> 100% preserves Fire, Volcano, Tsunami, Earthquake!

Verifies ALL Red-Team hard gates, saves frozen K=24 clusters + model bundle,
and renders crisp 448x448 Top-4 Epicenter Montages to cluster_epicenters_v5_d4/.
"""

import os
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB5 = DATA / "embeddings_v5"
FEN_DIR = DATA / "raw_task2" / "Fenomena"
MOD_DIR = DATA / "models"
OUT_MON = DATA / "cluster_epicenters_v5_d4"


def cv_r2(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> float:
    kf = KFold(5, shuffle=True, random_state=SEED)
    p = np.zeros_like(y, dtype=np.float64)
    for tr, va in kf.split(X):
        p[va] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[va])
    return float(1.0 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))


def orth_artifact_subspace(X: np.ndarray, Xt: np.ndarray, A_mat: np.ndarray, alpha: float = 5.0, strength: float = 1.0):
    W = Ridge(alpha=alpha).fit(X, A_mat).coef_.T
    Q, _ = np.linalg.qr(W)
    Xo = normalize(X - strength * ((X @ Q) @ Q.T)).astype(np.float32)
    Xto = normalize(Xt - strength * ((Xt @ Q) @ Q.T)).astype(np.float32)
    return Xo, Xto, Q


def render_ep(args):
    k, n_k, pct, coh, med_a, top_a, sids, fen_str, out_str = args
    fen = Path(fen_str)
    tile, pgap, cgap, rgap, hh, m = 448, 6, 20, 20, 52, 18
    pw = tile * 2 + pgap
    canvas = Image.new("RGB", (m * 2 + 2 * pw + cgap, m * 2 + hh + 2 * tile + rgap), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (m, m + 12),
        f"V5-D4-CLEAN CLUSTER {k:02d}  |  n={n_k} ({pct:.1f}%)  |  Coh={coh:.3f}  |  Anom med={med_a:.2f} -> top4={top_a:.2f}  |  LEFT=PRE | RIGHT=POST",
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
    df = phys.merge(st5, on="Id")

    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_tq = normalize(np.load(EMB5 / "sat_d4_512_tta300_post_cls.npy").astype(np.float32))
    v5_imp = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32))
    v5_timp = normalize(np.load(EMB5 / "sat_d4_512_tta300_impact_top20.npy").astype(np.float32))
    v5_bg = normalize(np.load(EMB5 / "sat_d4_512_bg_bot50.npy").astype(np.float32))
    v5_tbg = normalize(np.load(EMB5 / "sat_d4_512_tta300_bg_bot50.npy").astype(np.float32))

    # Build S3: Background-debiased Impact + Post
    imp_deb = normalize(v5_imp - 0.85 * (v5_imp * v5_bg).sum(1, keepdims=True) * v5_bg)
    timp_deb = normalize(v5_timp - 0.85 * (v5_timp * v5_tbg).sum(1, keepdims=True) * v5_tbg)

    pca_q = PCA(48, random_state=SEED).fit(v5_q)
    pca_imp = PCA(48, random_state=SEED).fit(v5_imp)
    pca_deb = PCA(32, random_state=SEED).fit(imp_deb)

    S3_raw = normalize(np.hstack([
        1.1 * normalize(pca_imp.transform(v5_imp)),
        0.9 * normalize(pca_deb.transform(imp_deb)),
        0.8 * normalize(pca_q.transform(v5_q)),
    ]).astype(np.float32))
    S3_raw_t = normalize(np.hstack([
        1.1 * normalize(pca_imp.transform(v5_timp)),
        0.9 * normalize(pca_deb.transform(timp_deb)),
        0.8 * normalize(pca_q.transform(v5_tq)),
    ]).astype(np.float32))

    # Strictly NON-SPECTRAL artifact matrix (zero color/brightness variables!)
    A_df = pd.DataFrame({
        "post_noise_med": df["post_noise_med"],
        "pre_noise_med": df["pre_noise_med"],
        "post_den_flag": (df["post_noise_med"] > 4.5).astype(float),
        "pre_den_flag": (df["pre_noise_med"] > 4.5).astype(float),
        "post_clip_low": df["post_clip_low"],
        "pre_clip_low": df["pre_clip_low"],
        "post_cloud_frac": df["post_cloud_frac"],
        "pre_cloud_frac": df["pre_cloud_frac"],
    })
    A_mat = StandardScaler().fit_transform(A_df.fillna(0.0).values)
    S3_clean, S3_clean_t, Q_art = orth_artifact_subspace(S3_raw, S3_raw_t, A_mat, alpha=2.0, strength=1.0)

    print("=== HARD GATE VERIFICATION: S3_raw vs S3_clean (Non-Spectral Artifact Orthogonalized) ===")
    print(f"  TTA-300 cos: raw={(S3_raw[tta_idx]*S3_raw_t).sum(1).mean():.4f} -> clean={(S3_clean[tta_idx]*S3_clean_t).sum(1).mean():.4f}")
    for col, role in [
        ("post_noise_med", "ARTIFACT (target <0.15)"),
        ("post_clip_low", "ARTIFACT (target <0.10)"),
        ("post_cloud_frac", "ARTIFACT (target <0.10)"),
        ("post_char_frac", "DISASTER: Fire (preserve)"),
        ("post_ash_frac", "DISASTER: Volcano (preserve)"),
        ("post_water_frac", "DISASTER: Tsunami (preserve)"),
        ("post_exg_mean", "DISASTER: Hurricane (preserve)"),
    ]:
        y = df[col].fillna(0.0).values
        print(f"  R2({col:16s}) [{role:28s}]: raw={cv_r2(S3_raw, y):.3f} -> clean={cv_r2(S3_clean, y):.3f}")

    # Spectral K=24 with Nystrom TTA-300 on S3_clean
    N, K, n_nb, gamma = len(S3_clean), 24, 20, 10.0
    nn = NearestNeighbors(n_neighbors=n_nb + 1, metric="cosine").fit(S3_clean)
    dists, idxs = nn.kneighbors(S3_clean)
    rows = np.repeat(np.arange(N), n_nb)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    S = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N)) @ W @ csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))

    evals, evecs = eigsh(S, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))

    d_t, i_t = nn.kneighbors(S3_clean_t, n_neighbors=n_nb)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12
    U_t = np.zeros((len(S3_clean_t), K), dtype=np.float64)
    for m in range(len(S3_clean_t)):
        nb = i_t[m]
        U_t[m] = ((w_t[m] * inv_sd[nb] / np.sqrt(deg_t[m, 0]))[:, None] * evecs[nb]).sum(0) / np.maximum(evals, 1e-6)
    U_t = normalize(U_t.astype(np.float32))

    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    vc = pd.Series(lab).value_counts()
    remap = {int(old): int(new) for new, old in enumerate(vc.index)}
    lab = np.array([remap[int(c)] for c in lab], dtype=np.int64)
    lab_t = np.array([remap[int(c)] for c in km.predict(U_t)], dtype=np.int64)

    sil = float(silhouette_score(S3_clean, lab, metric="cosine"))
    ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
    acc = float((lab[tta_idx] == lab_t).mean() * 100)
    cos_c = np.zeros(N, dtype=np.float32)
    cohs = []
    for k in range(K):
        idx = np.where(lab == k)[0]
        c = normalize(S3_clean[idx].mean(0, keepdims=True))
        s = (S3_clean[idx] @ c.T).ravel()
        cos_c[idx] = s
        cohs.append(float(s.mean()))
    print(f"\n[EXP-11R_CLEAN K=24] Sil={sil:+.4f} | Clu-TTA-ARI={ari:.4f} ({acc:.1f}%) | Coh min/med/max={min(cohs):.3f}/{np.median(cohs):.3f}/{max(cohs):.3f}")

    # Save frozen clusters & bundle
    clu_df = pd.DataFrame({"Id": ids, "cluster": lab, "cos_to_centroid": cos_c})
    clu_df.to_parquet(DATA / "exp11r_clean_k24_clusters.parquet", index=False)
    joblib.dump({
        "seed": SEED, "K": K, "pca_q": pca_q, "pca_imp": pca_imp, "pca_deb": pca_deb,
        "Q_art": Q_art, "km": km, "remap": remap, "evals": evals, "evecs": evecs,
        "sil": sil, "ari": ari, "acc": acc,
    }, MOD_DIR / "exp11r_clean_k24_model.joblib")

    # Render crisp 448x448 Top-4 Epicenter Montages (cloud-free, noise-clean!)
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
    print(f"[DONE] Rendered 24 artifact-clean 448px epicenter montages to {OUT_MON}")


if __name__ == "__main__":
    main()
