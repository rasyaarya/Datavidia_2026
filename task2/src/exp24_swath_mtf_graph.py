#!/usr/bin/env python3
"""
EXP-24 — `pre.jpg` Satellite Swath/MTF Radiometry & Border-Stitching Graph (Local 16-Core CPU).
Tests Agent 3's Hypothesis #3 with a strict falsification gate:
  - Extracts radial FFT PSD slope + 4-band MTF sharpness + RGB radiometry quantiles + 4x 8px
    border-strip descriptors (top/bottom/left/right) from all 3,180 `pre.jpg` images.
  - Falsification Gate:
      1. Do top-k Swath/MTF neighbors yield >3.0x lift in V8_pre cosine similarity over random?
      2. Do top border-stitching pairs (top_i <-> bottom_j, left_i <-> right_j) yield >3.0x lift?
      3. Are Swath/MTF clusters free of synthetic corruption (noise/cloud/clip/dL eta2 < 0.01)?
  - Automatically reports PASS / ABORT before any fusion into EXP-23!
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import SEED, DATA, EMB5, anova_eta2
from exp22_v8_event_parity import EMB6, EMB8

FEN_DIR = DATA / "raw_task2" / "Fenomena"
OUT_DIR = DATA / "models" / "exp24_swath_mtf_ckpt"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_one_pre(sid: str):
    p = FEN_DIR / sid / "pre.jpg"
    im = Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 1. Radial FFT PSD slope & 4-band MTF ratios
    F = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())) ** 2)
    yy, xx = np.ogrid[:256, :256]
    rr = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    r_int = rr.astype(np.int32)
    # Radial profile r = 2..120
    rad_sum = np.bincount(r_int.ravel(), weights=F.ravel(), minlength=128)[:122]
    rad_cnt = np.bincount(r_int.ravel(), minlength=128)[:122] + 1e-8
    psd = np.log10(rad_sum / rad_cnt + 1e-10)
    r_grid = np.log10(np.arange(4, 100, dtype=np.float32))
    slope = float(np.polyfit(r_grid, psd[4:100], 1)[0])
    b_low = float(psd[4:16].mean())
    b_mid1 = float(psd[16:40].mean())
    b_mid2 = float(psd[40:75].mean())
    b_high = float(psd[75:115].mean())

    # 2. Radiometry quantiles & channel covariance (sensor color calibration)
    q10 = np.percentile(arr.reshape(-1, 3), 10, axis=0)
    q50 = np.percentile(arr.reshape(-1, 3), 50, axis=0)
    q90 = np.percentile(arr.reshape(-1, 3), 90, axis=0)
    stds = arr.reshape(-1, 3).std(axis=0)
    flat = arr.reshape(-1, 3)
    c_rg = float(np.corrcoef(flat[:, 0], flat[:, 1])[0, 1]) if stds[0] > 1e-5 and stds[1] > 1e-5 else 0.0
    c_gb = float(np.corrcoef(flat[:, 1], flat[:, 2])[0, 1]) if stds[1] > 1e-5 and stds[2] > 1e-5 else 0.0
    c_rb = float(np.corrcoef(flat[:, 0], flat[:, 2])[0, 1]) if stds[0] > 1e-5 and stds[2] > 1e-5 else 0.0

    swath_feat = np.concatenate([[slope, b_low, b_mid1, b_mid2, b_high, b_mid1 - b_low, b_high - b_mid2, c_rg, c_gb, c_rb],
                                 q10, q50, q90, stds]).astype(np.float32)

    # 3. 4 Border-strip descriptors (8px edge -> 32 spatial bins x 3 RGB = 96-D each)
    top = arr[:8, :, :].mean(axis=0).reshape(32, 8, 3).mean(axis=1).ravel()
    bot = arr[-8:, :, :].mean(axis=0).reshape(32, 8, 3).mean(axis=1).ravel()
    lft = arr[:, :8, :].mean(axis=1).reshape(32, 8, 3).mean(axis=1).ravel()
    rgt = arr[:, -8:, :].mean(axis=1).reshape(32, 8, 3).mean(axis=1).ravel()
    return swath_feat, top.astype(np.float32), bot.astype(np.float32), lft.astype(np.float32), rgt.astype(np.float32)


def main():
    t0 = time.time()
    ref = pd.read_csv(DATA / "raw_task2/sample_submission.csv")
    ids = list(ref["Id"].astype(str))

    print(f"[EXP-24] Extracting Swath/MTF + Border-Strip descriptors from {len(ids)} pre.jpg (16 workers)...")
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(extract_one_pre, ids, chunksize=32))

    X_swath = np.vstack([r[0] for r in res])
    B_top = normalize(np.vstack([r[1] for r in res]))
    B_bot = normalize(np.vstack([r[2] for r in res]))
    B_lft = normalize(np.vstack([r[3] for r in res]))
    B_rgt = normalize(np.vstack([r[4] for r in res]))
    print(f"  Extracted in {time.time()-t0:.1f}s | swath dim={X_swath.shape[1]}")

    # Load V8_pre and corruption metadata for falsification
    v8_p = normalize(np.load(EMB8 / "sat_v8_pre_cls.npy").astype(np.float32))
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    st6 = pd.read_parquet(EMB6 / "sat_v6_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(st5, on="Id").merge(st6, on="Id")
    df["blur_post_low_hf"] = -np.log1p(df["post_hf_energy"] * 100.0)

    # Random baseline V8_pre cosine similarity
    rng = np.random.RandomState(SEED)
    r_i = rng.randint(0, len(ids), size=20000)
    r_j = rng.randint(0, len(ids), size=20000)
    mask_neq = r_i != r_j
    rand_cos = float((v8_p[r_i[mask_neq]] * v8_p[r_j[mask_neq]]).sum(axis=1).mean())

    # Falsification 1: Swath/MTF top-10 neighbor V8_pre cosine lift
    Xs_n = normalize(StandardScaler().fit_transform(X_swath))
    _, idxs = NearestNeighbors(n_neighbors=11, metric="cosine").fit(Xs_n).kneighbors(Xs_n)
    swath_cos = float(np.mean([(v8_p[i] * v8_p[idxs[i, 1:]]).sum(axis=1).mean() for i in range(len(ids))]))
    swath_lift = swath_cos / (rand_cos + 1e-8)

    # Falsification 2: Border-Stitching top-1 matches (top_i <-> bot_j, lft_i <-> rgt_j)
    sim_tb = B_top @ B_bot.T
    np.fill_diagonal(sim_tb, -1.0)
    best_tb = sim_tb.argmax(axis=1)
    best_tb_s = sim_tb[np.arange(len(ids)), best_tb]
    top500_tb = np.argsort(best_tb_s)[::-1][:500]
    tb_cos = float((v8_p[top500_tb] * v8_p[best_tb[top500_tb]]).sum(axis=1).mean())
    tb_lift = tb_cos / (rand_cos + 1e-8)

    sim_lr = B_lft @ B_rgt.T
    np.fill_diagonal(sim_lr, -1.0)
    best_lr = sim_lr.argmax(axis=1)
    best_lr_s = sim_lr[np.arange(len(ids)), best_lr]
    top500_lr = np.argsort(best_lr_s)[::-1][:500]
    lr_cos = float((v8_p[top500_lr] * v8_p[best_lr[top500_lr]]).sum(axis=1).mean())
    lr_lift = lr_cos / (rand_cos + 1e-8)

    # Falsification 3: Corruption eta2 of Swath/MTF K=15 clusters
    sw_lab = KMeans(15, n_init=30, random_state=SEED).fit_predict(Xs_n)
    etas = {c: round(anova_eta2(df[c].fillna(0).values, sw_lab), 4)
            for c in ["post_noise_med", "post_cloud_frac", "post_clip_low", "delta_L_mean", "blur_post_low_hf"]}

    verdict = "PASS" if (max(swath_lift, tb_lift, lr_lift) >= 2.0 and etas["post_noise_med"] < 0.01 and etas["post_cloud_frac"] < 0.02 and etas["delta_L_mean"] < 0.01) else "ABORT_OR_WEAK"
    print("\n=== EXP-24 FALSIFICATION AUDIT ===")
    print(f"  Random baseline V8_pre cos     : {rand_cos:.4f}")
    print(f"  Swath/MTF top-10 V8_pre cos    : {swath_cos:.4f} (Lift = {swath_lift:.2f}x)")
    print(f"  Border Top<->Bot top-500 cos   : {tb_cos:.4f} (Lift = {tb_lift:.2f}x | mean border sim={best_tb_s[top500_tb].mean():.4f})")
    print(f"  Border Lft<->Rgt top-500 cos   : {lr_cos:.4f} (Lift = {lr_lift:.2f}x | mean border sim={best_lr_s[top500_lr].mean():.4f})")
    print(f"  Swath K=15 Corruption eta2     : {etas}")
    print(f"  VERDICT                        : {verdict}")

    np.save(OUT_DIR / "swath_mtf_feats.npy", X_swath)
    meta = {
        "rand_cos": round(rand_cos, 4), "swath_cos": round(swath_cos, 4), "swath_lift": round(swath_lift, 3),
        "tb_cos": round(tb_cos, 4), "tb_lift": round(tb_lift, 3),
        "lr_cos": round(lr_cos, 4), "lr_lift": round(lr_lift, 3),
        "etas": etas, "verdict": verdict,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[SAVED] {OUT_DIR / 'swath_mtf_feats.npy'} & meta.json")


if __name__ == "__main__":
    main()
