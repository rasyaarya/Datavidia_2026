#!/usr/bin/env python3
"""
EXP-08 — High-Stability Cross-Backbone CCA (DINOv3-SAT 512px <-> DINOv2-Reg4 518px)
Spectral Clustering (K=24) + Multi-Quantile Contact-Sheet Generator (FAQ #7 & #9 compliant).

Saves:
  - /mnt/windows/datavidia_task2_data/models/exp08_cca24_model.joblib
  - /mnt/windows/datavidia_task2_data/exp08_cca24_clusters.parquet (Id, cluster, cos_to_centroid)
  - /mnt/windows/datavidia_task2_data/cluster_montages_cca24/cluster_00.png .. cluster_23.png
    Each PNG shows 12 (pre | post) pairs:
      Row 1: 4 CENTROID-nearest pairs
      Row 2: 4 MEDIAN-ring pairs (around 50th percentile)
      Row 3: 4 OUTER-ring pairs (around 80-90th percentile)
    So the human team can verify BOTH disaster identity AND cluster purity from center to periphery!
"""

import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

SEED = 42
K = 24
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB2 = DATA / "embeddings_v2"
EMB4 = DATA / "embeddings_v4"
FEN_DIR = DATA / "raw_task2" / "Fenomena"
MOD_DIR = DATA / "models"
OUT_DIR = DATA / "cluster_montages_cca24"


def render_one_montage(args):
    k, n_total, pct, coh, row_ids, fen_dir_str, out_path_str = args
    fen = Path(fen_dir_str)
    tile = 224
    pair_gap = 4
    col_gap = 14
    row_gap = 28
    header_h = 44
    margin = 16

    pair_w = tile * 2 + pair_gap
    W = margin * 2 + 4 * pair_w + 3 * col_gap
    H = margin + header_h + 3 * (tile + row_gap) + margin

    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 8),
        f"CLUSTER {k:02d}  |  n = {n_total} ({pct:.1f}%)  |  Cohesion = {coh:.3f}  |  Left=PRE, Right=POST",
        fill=(255, 255, 255),
    )

    row_labels = [
        "ROW 1: CENTROID (Top-4 nearest to cluster center)",
        "ROW 2: MEDIAN RING (~50th percentile)",
        "ROW 3: OUTER RING (~80-90th percentile — check purity!)",
    ]

    for r_i, (r_label, sids) in enumerate(zip(row_labels, row_ids)):
        y0 = margin + header_h + r_i * (tile + row_gap)
        draw.text((margin, y0), r_label, fill=(200, 220, 255))
        img_y = y0 + 18
        for c_i, sid in enumerate(sids):
            x0 = margin + c_i * (pair_w + col_gap)
            try:
                pre = Image.open(fen / sid / "pre.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
                post = Image.open(fen / sid / "post.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
                canvas.paste(pre, (x0, img_y))
                canvas.paste(post, (x0 + tile + pair_gap, img_y))
                # thin border between pre and post
                draw.rectangle([x0 + tile, img_y, x0 + tile + pair_gap - 1, img_y + tile - 1], fill=(255, 215, 0))
            except Exception:
                pass

    canvas.save(out_path_str, format="PNG", optimize=True)
    return k


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    ids = list(ref["Id"].astype(str))
    tta_idx = np.load(EMB1 / "tta300_indices.npy")

    # Load DINOv3-SAT (512px) and DINOv2-Reg4 (518px)
    sp = normalize(np.load(EMB4 / "sat_pre_cls.npy").astype(np.float32))
    sq = normalize(np.load(EMB4 / "sat_post_cls.npy").astype(np.float32))
    stp = normalize(np.load(EMB4 / "sat_tta300_pre_cls.npy").astype(np.float32))
    stq = normalize(np.load(EMB4 / "sat_tta300_post_cls.npy").astype(np.float32))

    rp = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    rq = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    rtp = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_tta300_pre_cls.npy").astype(np.float32))
    rtq = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_tta300_post_cls.npy").astype(np.float32))

    pca_s = PCA(n_components=48, random_state=SEED).fit(np.vstack([sp, sq]))
    X_s = normalize(np.hstack([normalize(pca_s.transform(sq)), 0.6 * normalize(pca_s.transform(sp))]))
    Xt_s = normalize(np.hstack([normalize(pca_s.transform(stq)), 0.6 * normalize(pca_s.transform(stp))]))

    pca_r = PCA(n_components=48, random_state=SEED).fit(np.vstack([rp, rq]))
    X_r = normalize(np.hstack([normalize(pca_r.transform(rq)), 0.6 * normalize(pca_r.transform(rp))]))
    Xt_r = normalize(np.hstack([normalize(pca_r.transform(rtq)), 0.6 * normalize(pca_r.transform(rtp))]))

    cca = CCA(n_components=32, max_iter=500).fit(X_s, X_r)
    u_s, u_r = cca.transform(X_s, X_r)
    ut_s, ut_r = cca.transform(Xt_s, Xt_r)
    X_cca = normalize(np.hstack([normalize(u_s), normalize(u_r)]).astype(np.float32))
    Xt_cca = normalize(np.hstack([normalize(ut_s), normalize(ut_r)]).astype(np.float32))

    # Spectral kNN Graph (K=24) with Nystrom TTA audit
    N = len(X_cca)
    n_nb = 20
    gamma = 10.0
    nn = NearestNeighbors(n_neighbors=n_nb + 1, metric="cosine").fit(X_cca)
    dists, idxs = nn.kneighbors(X_cca)
    rows = np.repeat(np.arange(N), n_nb)
    cols = idxs[:, 1:].ravel()
    vals = np.exp(-gamma * dists[:, 1:].ravel())
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = csr_matrix((inv_sd, (np.arange(N), np.arange(N))), shape=(N, N))
    S = D_inv @ W @ D_inv

    evals, evecs = eigsh(S, k=K, which="LA")
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U = normalize(evecs.astype(np.float32))

    # Nystrom TTA-300 projection
    d_t, i_t = nn.kneighbors(Xt_cca, n_neighbors=n_nb)
    w_t = np.exp(-gamma * d_t)
    deg_t = w_t.sum(axis=1, keepdims=True) + 1e-12
    U_t = np.zeros((len(Xt_cca), K), dtype=np.float64)
    for m in range(len(Xt_cca)):
        nb = i_t[m]
        weights = w_t[m] * inv_sd[nb] / np.sqrt(deg_t[m, 0])
        U_t[m] = (weights[:, None] * evecs[nb]).sum(axis=0) / np.maximum(evals, 1e-6)
    U_t = normalize(U_t.astype(np.float32))

    km = KMeans(n_clusters=K, n_init=50, random_state=SEED)
    lab = km.fit_predict(U)
    # Re-index clusters by size descending (cluster 00 = largest, cluster 23 = smallest) for easy inspection
    vc = pd.Series(lab).value_counts()
    old_to_new = {int(old): int(new) for new, old in enumerate(vc.index)}
    lab = np.array([old_to_new[int(c)] for c in lab], dtype=np.int64)
    lab_t = np.array([old_to_new[int(c)] for c in km.predict(U_t)], dtype=np.int64)

    clu_sil = float(silhouette_score(X_cca, lab, metric="cosine"))
    clu_tta_ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
    clu_tta_acc = float((lab[tta_idx] == lab_t).mean() * 100)
    print(f"[EXP-08 CCA_SAT_Reg4 Spectral K={K}] Sil(X_cca)={clu_sil:+.4f} | Clu-TTA-ARI={clu_tta_ari:.4f} ({clu_tta_acc:.1f}% exact!)")

    # Compute cosine similarity of each sample to its cluster centroid in X_cca
    cos_to_cent = np.zeros(N, dtype=np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    meta = []
    for k in range(K):
        idx_k = np.where(lab == k)[0]
        subX = X_cca[idx_k]
        cent = normalize(subX.mean(axis=0, keepdims=True))
        sims = (subX @ cent.T).ravel()
        cos_to_cent[idx_k] = sims
        coh = float(sims.mean())
        ord_s = np.argsort(sims)[::-1]  # descending similarity (0 = closest to centroid)
        n_k = len(idx_k)

        # Pick 4 centroid, 4 median-ring (~50%), 4 outer-ring (~80-90%)
        c_pos = np.arange(0, min(4, n_k))
        m_start = max(0, min(n_k - 4, n_k // 2 - 2))
        m_pos = np.arange(m_start, min(m_start + 4, n_k))
        o_start = max(0, min(n_k - 4, int(0.85 * n_k) - 2))
        o_pos = np.arange(o_start, min(o_start + 4, n_k))

        row_ids = [
            [ids[idx_k[ord_s[p]]] for p in c_pos],
            [ids[idx_k[ord_s[p]]] for p in m_pos],
            [ids[idx_k[ord_s[p]]] for p in o_pos],
        ]
        out_png = str(OUT_DIR / f"cluster_{k:02d}.png")
        tasks.append((k, n_k, n_k / N * 100.0, coh, row_ids, str(FEN_DIR), out_png))
        meta.append({"cluster": k, "n": n_k, "pct": round(n_k / N * 100.0, 2), "cohesion": round(coh, 4)})

    # Render all 24 PNGs in parallel
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        list(ex.map(render_one_montage, tasks))

    # Save frozen cluster assignments & model bundle
    df_out = pd.DataFrame({"Id": ids, "cluster": lab, "cos_to_centroid": cos_to_cent})
    df_out.to_parquet(DATA / "exp08_cca24_clusters.parquet", index=False)
    joblib.dump({
        "seed": SEED, "K": K, "pca_s": pca_s, "pca_r": pca_r, "cca": cca,
        "km": km, "old_to_new": old_to_new, "evals": evals, "evecs": evecs,
        "clu_sil": clu_sil, "clu_tta_ari": clu_tta_ari, "clu_tta_acc": clu_tta_acc,
        "cluster_meta": meta,
    }, MOD_DIR / "exp08_cca24_model.joblib")

    print(f"[DONE] Rendered {K} multi-quantile montages to {OUT_DIR}")
    print("Cluster sizes & cohesion:")
    for r in meta:
        print(f"  cluster_{r['cluster']:02d}.png | n={r['n']:3d} ({r['pct']:4.1f}%) | coh={r['cohesion']:.3f}")


if __name__ == "__main__":
    main()
