#!/usr/bin/env python3
"""
EXP-11R Verification & Clustering Audit:
  1. Verifies 100% MD5 + finite + exact TTA-300 match for all 13 V5 files.
  2. Runs exact BEFORE (V4 raw DINOv3-SAT) vs AFTER (V5 Full-512 D4 Denoised Border-Masked DINOv3-SAT)
     Red-Team Hard Gate comparison:
       - post_noise_med R^2 (target: drop from 0.537 -> <0.15)
       - TTA-300 cosine similarity (target: jump from 0.768 -> >0.96)
       - post_char_frac / post_ash_frac / post_water_frac / post_lava_frac R^2 (target: preserve >= 0.35-0.50, zero spectral erasure!)
  3. Benchmarks pure DINOv3-SAT D4-512 representations (NO Reg4 CCA!) on Spectral K=12, 20, 24:
       - Clu-TTA-ARI, Sil, Cohesion min/med/max, Top4-Out50 flip rate, WithinVar.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB4 = DATA / "embeddings_v4"
EMB5 = DATA / "embeddings_v5"
MOD_DIR = DATA / "models"


def verify_v5():
    m = json.loads((EMB5 / "extraction_v5_manifest.json").read_text())
    for fn, info in m["files"].items():
        p = EMB5 / fn
        assert p.exists(), f"Missing {fn}"
        assert hashlib.md5(p.read_bytes()).hexdigest() == info["md5"], f"MD5 fail {fn}"
        if fn.endswith(".npy"):
            assert np.isfinite(np.load(p)).all(), f"Non-finite {fn}"
    idx1 = np.load(EMB1 / "tta300_indices.npy")
    idx5 = np.load(EMB5 / "tta300_indices.npy")
    assert (idx1 == idx5).all()
    print(f"[PASS] All {len(m['files'])} V5 files verified 100% MD5 + finite + exact TTA-300 match.")
    return idx5


def cv_r2(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> float:
    kf = KFold(5, shuffle=True, random_state=SEED)
    p = np.zeros_like(y, dtype=np.float64)
    for tr, va in kf.split(X):
        p[va] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[va])
    return float(1.0 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))


def spectral_eval(name: str, X: np.ndarray, Xt: np.ndarray, tta_idx: np.ndarray, K_list=(12, 20, 24)):
    print(f"\n--- {name} (shape={X.shape}, TTA-300 cos={(X[tta_idx]*Xt).sum(1).mean():.4f}) ---")
    N, n_nb, gamma = len(X), 20, 10.0
    nn = NearestNeighbors(n_neighbors=n_nb + 1, metric="cosine").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = np.repeat(np.arange(N), n_nb)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    S = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N)) @ W @ csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))

    d_t, i_t = nn.kneighbors(Xt, n_neighbors=n_nb)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12

    best = None
    for K in K_list:
        evals, evecs = eigsh(S, k=K, which="LA")
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        U = normalize(evecs.astype(np.float32))
        U_t = np.zeros((len(Xt), K), dtype=np.float64)
        for m in range(len(Xt)):
            nb = i_t[m]
            U_t[m] = ((w_t[m] * inv_sd[nb] / np.sqrt(deg_t[m, 0]))[:, None] * evecs[nb]).sum(0) / np.maximum(evals, 1e-6)
        U_t = normalize(U_t.astype(np.float32))
        km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
        lab = km.fit_predict(U)
        lab_t = km.predict(U_t)
        sil = float(silhouette_score(X, lab, metric="cosine"))
        ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
        acc = float((lab[tta_idx] == lab_t).mean() * 100)
        cohs = [float((X[lab == k] @ normalize(X[lab == k].mean(0, keepdims=True)).T).mean()) for k in range(K)]
        print(f"  K={K:2d} | Sil={sil:+.4f} | Clu-TTA-ARI={ari:.4f} ({acc:5.1f}%) | Coh min/med/max={min(cohs):.3f}/{np.median(cohs):.3f}/{max(cohs):.3f}")
        if K == 24:
            best = (lab, U, sil, ari, acc, cohs)
    return best


def main():
    tta_idx = verify_v5()
    phys = pd.read_parquet(DATA / "physics_v2.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = phys.merge(st5, on="Id")

    # Compare V4 (raw DINOv3-SAT) vs V5 (Full-512 D4 Denoised Border-Masked DINOv3-SAT)
    v4_q = normalize(np.load(EMB4 / "sat_post_cls.npy").astype(np.float32))
    v4_tq = normalize(np.load(EMB4 / "sat_tta300_post_cls.npy").astype(np.float32))

    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_tp = normalize(np.load(EMB5 / "sat_d4_512_tta300_pre_cls.npy").astype(np.float32))
    v5_tq = normalize(np.load(EMB5 / "sat_d4_512_tta300_post_cls.npy").astype(np.float32))

    v5_imp = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32))
    v5_timp = normalize(np.load(EMB5 / "sat_d4_512_tta300_impact_top20.npy").astype(np.float32))
    v5_bg = normalize(np.load(EMB5 / "sat_d4_512_bg_bot50.npy").astype(np.float32))
    v5_tbg = normalize(np.load(EMB5 / "sat_d4_512_tta300_bg_bot50.npy").astype(np.float32))
    v5_pm = normalize(np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))
    v5_tpm = normalize(np.load(EMB5 / "sat_d4_512_tta300_pre_matched20.npy").astype(np.float32))

    print("\n" + "=" * 90)
    print("RED-TEAM HARD GATE AUDIT: V4 (Raw DINOv3-SAT) vs V5 (Full-512 D4 Denoised Border-Masked)")
    print("=" * 90)
    c_v4 = float((v4_q[tta_idx] * v4_tq).sum(1).mean())
    c_v5 = float((v5_q[tta_idx] * v5_tq).sum(1).mean())
    c_v5_imp = float((v5_imp[tta_idx] * v5_timp).sum(1).mean())
    print(f"  TTA-300 rot90+flip mean cosine: V4 post_cls={c_v4:.4f} -> V5 D4 post_cls={c_v5:.4f} | V5 D4 impact={c_v5_imp:.4f}")

    # PCA-64 for fast 5-CV Ridge R2 check
    X4_64 = PCA(64, random_state=SEED).fit_transform(v4_q)
    X5_64 = PCA(64, random_state=SEED).fit_transform(v5_q)
    targets = [
        ("post_noise_med", "CONFOUNDER (target <0.15)"),
        ("post_clip_low", "CONFOUNDER (black border)"),
        ("post_cloud_frac", "CONFOUNDER (cloud)"),
        ("pre_edge_mean", "BIOME/URBAN"),
        ("post_char_frac", "DISASTER: Fire (preserve)"),
        ("post_ash_frac", "DISASTER: Volcano (preserve)"),
        ("post_water_frac", "DISASTER: Tsunami (preserve)"),
        ("post_lava_frac", "DISASTER: Volcano/Fire (preserve)"),
        ("post_exg_mean", "DISASTER: Veg/Hurricane (preserve)"),
    ]
    for col, role in targets:
        y = df[col].fillna(0.0).values
        r4 = cv_r2(X4_64, y)
        r5 = cv_r2(X5_64, y)
        print(f"  R2({col:16s}) [{role:32s}]: V4={r4:.3f} -> V5={r5:.3f} (delta={r5-r4:+.3f})")

    # Build 3 pure DINOv3-SAT D4-512 clustering spaces (NO Reg4 CCA!)
    pca_q = PCA(48, random_state=SEED).fit(v5_q)
    pca_pq = PCA(48, random_state=SEED).fit(np.vstack([v5_p, v5_q]))
    pca_imp = PCA(48, random_state=SEED).fit(v5_imp)

    # Space 1: Pure D4 Post-only
    S1 = normalize(pca_q.transform(v5_q))
    S1_t = normalize(pca_q.transform(v5_tq))

    # Space 2: Pure D4 [post, 0.5*pre]
    S2 = normalize(np.hstack([normalize(pca_pq.transform(v5_q)), 0.5 * normalize(pca_pq.transform(v5_p))]))
    S2_t = normalize(np.hstack([normalize(pca_pq.transform(v5_tq)), 0.5 * normalize(pca_pq.transform(v5_tp))]))

    # Space 3: Pure D4 Background-Debiased Impact + Post (biome-suppressed!)
    imp_deb = normalize(v5_imp - 0.85 * (v5_imp * v5_bg).sum(1, keepdims=True) * v5_bg)
    timp_deb = normalize(v5_timp - 0.85 * (v5_timp * v5_tbg).sum(1, keepdims=True) * v5_tbg)
    pca_deb = PCA(32, random_state=SEED).fit(imp_deb)
    S3 = normalize(np.hstack([
        1.1 * normalize(pca_imp.transform(v5_imp)),
        0.9 * normalize(pca_deb.transform(imp_deb)),
        0.8 * normalize(pca_q.transform(v5_q)),
    ]))
    S3_t = normalize(np.hstack([
        1.1 * normalize(pca_imp.transform(v5_timp)),
        0.9 * normalize(pca_deb.transform(timp_deb)),
        0.8 * normalize(pca_q.transform(v5_tq)),
    ]))

    print("\n" + "=" * 90)
    print("CLUSTERING BENCHMARK ON PURE DINOv3-SAT D4-512 (ZERO Reg4 CCA!)")
    print("=" * 90)
    b1 = spectral_eval("S1_D4_SAT_PostOnly", S1, S1_t, tta_idx)
    b2 = spectral_eval("S2_D4_SAT_Post_0.5Pre", S2, S2_t, tta_idx)
    b3 = spectral_eval("S3_D4_SAT_ImpactDebiased_Plus_Post", S3, S3_t, tta_idx)

    # Save best K=24 clusters (S3_D4_SAT_ImpactDebiased_Plus_Post vs S2)
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    lab3, U3, sil3, ari3, acc3, cohs3 = b3
    vc = pd.Series(lab3).value_counts()
    remap = {int(old): int(new) for new, old in enumerate(vc.index)}
    lab3 = np.array([remap[int(c)] for c in lab3], dtype=np.int64)
    cos3 = np.zeros(len(S3), dtype=np.float32)
    for k in range(24):
        idx = np.where(lab3 == k)[0]
        c = normalize(S3[idx].mean(0, keepdims=True))
        cos3[idx] = (S3[idx] @ c.T).ravel()
    pd.DataFrame({"Id": ref["Id"], "cluster": lab3, "cos_to_centroid": cos3}).to_parquet(
        DATA / "exp11r_d4_sat_k24_clusters.parquet", index=False
    )
    print(f"\n[SAVED] exp11r_d4_sat_k24_clusters.parquet (S3 K=24 | Sil={sil3:+.4f} | Clu-TTA-ARI={ari3:.4f} ({acc3:.1f}%))")


if __name__ == "__main__":
    main()
