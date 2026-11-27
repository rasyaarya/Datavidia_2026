"""Ekstraksi fitur pure-vision tahan-pergeseran warna & sudut pandang (color- & shift-invariant).

Menghitung:
1. Flag kualitas citra (nodata, awan, grayscale, global color tint).
2. Peta kerusakan struktural 12x12 berbasis korelasi lokal ter-normalisasi (z-score L) dengan toleransi geser +-4 px.
3. Konsentrasi spasial & peluruhan radial dari titik kerusakan puncak (membedakan ledakan radiatif vs kerusakan tersebar).
4. Rasio tekstur/tepi lokal (membedakan abu vulkanik yang menghaluskan vs puing gempa).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    s = x.sum()
    if s <= 1e-12 or x.size <= 1:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[1:-1, 1:-1] = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    ) * 0.25
    gy[1:-1, 1:-1] = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    ) * 0.25
    return np.hypot(gx, gy)


def _erode(mask: np.ndarray, r: int = 2) -> np.ndarray:
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xd = slice(max(0, -dx), w + min(0, -dx))
            shifted[yd, xd] = mask[ys, xs]
            out &= shifted
    return out


def process_one(args_tuple):
    idx, data_dir, size = args_tuple
    p_pre = os.path.join(data_dir, idx, "pre.jpg")
    p_post = os.path.join(data_dir, idx, "post.jpg")

    with Image.open(p_pre) as im:
        pre = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(p_post) as im:
        post = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0

    nodata0 = (pre[:, :, 0] < 0.04) & (pre[:, :, 1] < 0.04) & (pre[:, :, 2] < 0.04)
    nodata1 = (post[:, :, 0] < 0.04) & (post[:, :, 1] < 0.04) & (post[:, :, 2] < 0.04)
    both_valid = (~nodata0) & (~nodata1)

    max0, min0 = pre.max(axis=2), pre.min(axis=2)
    max1, min1 = post.max(axis=2), post.min(axis=2)
    sat0 = (max0 - min0) / (max0 + 1e-4)
    sat1 = (max1 - min1) / (max1 + 1e-4)

    cloud0 = (min0 > 0.78) & (sat0 < 0.16)
    cloud1 = (min1 > 0.78) & (sat1 < 0.16)
    clear = both_valid & (~cloud0) & (~cloud1)
    if clear.sum() < 128:
        clear = both_valid
    if clear.sum() < 32:
        clear = np.ones((size, size), dtype=bool)
    interior = _erode(clear, r=2)
    if interior.sum() < 32:
        interior = clear

    # Luminance & z-scored luminance (invariant to global brightness/contrast/tint)
    L0 = 0.299 * pre[:, :, 0] + 0.587 * pre[:, :, 1] + 0.114 * pre[:, :, 2]
    L1 = 0.299 * post[:, :, 0] + 0.587 * post[:, :, 1] + 0.114 * post[:, :, 2]

    m0, s0 = float(L0[clear].mean()), float(L0[clear].std()) + 1e-3
    m1, s1 = float(L1[clear].mean()), float(L1[clear].std()) + 1e-3
    Lz0 = (L0 - m0) / s0
    Lz1 = (L1 - m1) / s1

    # Grayscale & global tint flags
    sat0_mean = float(sat0[clear].mean())
    sat1_mean = float(sat1[clear].mean())
    is_gray0 = float(sat0_mean < 0.05)
    is_gray1 = float(sat1_mean < 0.05)

    # Edge magnitude on z-scored luminance (purely structural, tint/brightness invariant!)
    g0 = _sobel_mag(Lz0)
    g1 = _sobel_mag(Lz1)

    # 12x12 block structural comparison with +-4 px shift tolerance
    n_grid = 12
    bsz = size // n_grid  # 16 px
    pad = 4
    dmg_grid = np.zeros((n_grid, n_grid), dtype=np.float32)
    tex_ratio_grid = np.ones((n_grid, n_grid), dtype=np.float32)
    dark_drop_grid = np.zeros((n_grid, n_grid), dtype=np.float32)
    valid_grid = np.zeros((n_grid, n_grid), dtype=bool)

    shifts = (-4, 0, 4)
    for by in range(n_grid):
        y0, y1 = by * bsz, (by + 1) * bsz
        for bx in range(n_grid):
            x0, x1 = bx * bsz, (bx + 1) * bsz
            # Require block inside safe interior margins for shift search
            if y0 < pad or y1 > size - pad or x0 < pad or x1 > size - pad:
                continue
            m = interior[y0:y1, x0:x1]
            if m.sum() < (bsz * bsz * 0.55):
                continue
            p1 = Lz1[y0:y1, x0:x1][m]
            p1_c = p1 - p1.mean()
            p1_n = np.linalg.norm(p1_c) + 1e-4
            best_corr = -1.0
            best_dark_drop = 0.0
            for dy in shifts:
                for dx in shifts:
                    p0 = Lz0[y0 + dy : y1 + dy, x0 + dx : x1 + dx][m]
                    p0_c = p0 - p0.mean()
                    p0_n = np.linalg.norm(p0_c) + 1e-4
                    corr = float(np.dot(p0_c, p1_c) / (p0_n * p1_n))
                    if corr > best_corr:
                        best_corr = corr
                        best_dark_drop = float((p0.mean() - p1.mean()))

            valid_grid[by, bx] = True
            dmg_grid[by, bx] = 1.0 - max(-0.5, best_corr)
            dark_drop_grid[by, bx] = best_dark_drop

            std0_blk = float(Lz0[y0:y1, x0:x1][m].std()) + 1e-3
            std1_blk = float(Lz1[y0:y1, x0:x1][m].std()) + 1e-3
            tex_ratio_grid[by, bx] = float(np.clip(std1_blk / std0_blk, 0.05, 5.0))

    if valid_grid.sum() < 4:
        # Fallback without padding exclusion
        for by in range(1, n_grid - 1):
            for bx in range(1, n_grid - 1):
                y0, y1 = by * bsz, (by + 1) * bsz
                x0, x1 = bx * bsz, (bx + 1) * bsz
                m = clear[y0:y1, x0:x1]
                if m.sum() >= 16:
                    valid_grid[by, bx] = True
                    p0 = Lz0[y0:y1, x0:x1][m]
                    p1 = Lz1[y0:y1, x0:x1][m]
                    c = float(np.corrcoef(p0, p1)[0, 1]) if p0.std() > 1e-4 and p1.std() > 1e-4 else 0.0
                    dmg_grid[by, bx] = 1.0 - (0.0 if np.isnan(c) else c)

    dv = dmg_grid[valid_grid] if valid_grid.any() else np.array([0.0], dtype=np.float32)
    tv = tex_ratio_grid[valid_grid] if valid_grid.any() else np.array([1.0], dtype=np.float32)
    ddv = dark_drop_grid[valid_grid] if valid_grid.any() else np.array([0.0], dtype=np.float32)

    dv_sorted = np.sort(dv)[::-1]
    dv_sum = float(dv.sum()) + 1e-6
    dmg_gini = _gini(dv)
    top1_sh = float(dv_sorted[0] / dv_sum)
    top4_sh = float(dv_sorted[: min(4, len(dv_sorted))].sum() / dv_sum)
    top9_sh = float(dv_sorted[: min(9, len(dv_sorted))].sum() / dv_sum)
    dmg_max_med = float(dv_sorted[0] / (np.median(dv) + 1e-3))
    dmg_q90_q50 = float(np.quantile(dv, 0.90) / (np.median(dv) + 1e-3))
    dmg_skew_like = float((dv.mean() - np.median(dv)) / (dv.std() + 1e-4))

    # Peak-centered radial decay in 12x12 damage map
    if valid_grid.any():
        masked_d = np.where(valid_grid, dmg_grid, -1.0)
        py, px = np.unravel_index(np.argmax(masked_d), (n_grid, n_grid))
        yy, xx = np.mgrid[0:n_grid, 0:n_grid]
        dist_p = np.hypot(yy - py, xx - px)
        m_core = valid_grid & (dist_p <= 1.5)
        m_ring1 = valid_grid & (dist_p > 1.5) & (dist_p <= 3.0)
        m_ring2 = valid_grid & (dist_p > 3.0) & (dist_p <= 5.0)
        m_far = valid_grid & (dist_p > 5.0)
        d_core = float(dmg_grid[m_core].mean()) if m_core.any() else float(dv.mean())
        d_r1 = float(dmg_grid[m_ring1].mean()) if m_ring1.any() else d_core
        d_r2 = float(dmg_grid[m_ring2].mean()) if m_ring2.any() else d_r1
        d_far = float(dmg_grid[m_far].mean()) if m_far.any() else d_r2
        peak_decay_ratio = float(d_core / (d_far + 0.05))
        peak_drop_diff = float(d_core - d_far)
        peak_from_center = float(np.hypot(py - 5.5, px - 5.5) / 7.8)
    else:
        d_core = d_r1 = d_r2 = d_far = peak_decay_ratio = peak_drop_diff = peak_from_center = 0.0

    # Relative local darkening spots (invariant to global brightness shift!)
    dark_spots_frac = float((ddv > 0.8).mean())
    bright_spots_frac = float((ddv < -0.8).mean())
    smooth_spots_frac = float((tv < 0.55).mean())
    rough_spots_frac = float((tv > 1.55).mean())

    # Edge statistics on z-scored luminance
    g0v = g0[interior]
    g1v = g1[interior]
    g_ratio = float(g1v.mean() / (g0v.mean() + 1e-4))
    g_p90_ratio = float(np.quantile(g1v, 0.90) / (np.quantile(g0v, 0.90) + 1e-4))

    # Color-invariant only when NOT grayscale: relative vegetation & blue-water contrast inside clear pixels
    if (not is_gray0) and (not is_gray1):
        exg0 = 2.0 * pre[:, :, 1] - pre[:, :, 0] - pre[:, :, 2]
        exg1 = 2.0 * post[:, :, 1] - post[:, :, 0] - post[:, :, 2]
        # Z-scored ExG spatial preservation
        exg0_v = exg0[clear]
        exg1_v = exg1[clear]
        exg0_z = (exg0_v - exg0_v.mean()) / (exg0_v.std() + 1e-3)
        exg1_z = (exg1_v - exg1_v.mean()) / (exg1_v.std() + 1e-3)
        exg_spatial_corr = float(np.mean(exg0_z * exg1_z))
    else:
        exg_spatial_corr = 0.0

    feats = [
        float(cloud0[both_valid].mean()) if both_valid.any() else 0.0,
        float(cloud1[both_valid].mean()) if both_valid.any() else 0.0,
        is_gray0,
        is_gray1,
        sat0_mean,
        sat1_mean,
        float(dv.mean()),
        float(dv.std()),
        float(np.quantile(dv, 0.10)),
        float(np.quantile(dv, 0.25)),
        float(np.quantile(dv, 0.50)),
        float(np.quantile(dv, 0.75)),
        float(np.quantile(dv, 0.90)),
        float(dv.max()),
        dmg_gini,
        top1_sh,
        top4_sh,
        top9_sh,
        dmg_max_med,
        dmg_q90_q50,
        dmg_skew_like,
        d_core,
        d_r1,
        d_r2,
        d_far,
        peak_decay_ratio,
        peak_drop_diff,
        peak_from_center,
        float(tv.mean()),
        float(tv.std()),
        float(np.quantile(tv, 0.10)),
        float(np.quantile(tv, 0.50)),
        float(np.quantile(tv, 0.90)),
        smooth_spots_frac,
        rough_spots_frac,
        dark_spots_frac,
        bright_spots_frac,
        float(ddv.std()),
        float(g0v.mean()),
        float(g1v.mean()),
        g_ratio,
        g_p90_ratio,
        exg_spatial_corr,
    ]
    return np.array(feats, dtype=np.float32)


NAMES = [
    "inv_cloud0", "inv_cloud1", "is_gray0", "is_gray1", "sat0_mean", "sat1_mean",
    "dmg_mean", "dmg_std", "dmg_q10", "dmg_q25", "dmg_q50", "dmg_q75", "dmg_q90", "dmg_max",
    "dmg_gini", "dmg_top1_sh", "dmg_top4_sh", "dmg_top9_sh", "dmg_max_med", "dmg_q90_q50", "dmg_skew_like",
    "dmg_core", "dmg_r1", "dmg_r2", "dmg_far", "peak_decay_ratio", "peak_drop_diff", "peak_from_center",
    "tex_ratio_mean", "tex_ratio_std", "tex_ratio_q10", "tex_ratio_q50", "tex_ratio_q90",
    "smooth_spots_frac", "rough_spots_frac", "dark_spots_frac", "bright_spots_frac", "ddv_std",
    "lz_grad0_mean", "lz_grad1_mean", "lz_grad_ratio", "lz_grad_p90_ratio", "exg_spatial_corr",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datavidia-2/data/Task-2/Fenomena")
    p.add_argument("--out", default="datavidia-2/features/vision_invariant_192.npz")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    ids = sorted(os.listdir(args.data))
    t0 = time.time()
    tasks = [(idx, args.data, args.size) for idx in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_one, tasks, chunksize=32))
    X = np.stack(rows).astype(np.float32)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, ids=np.array(ids), features=X, names=np.array(NAMES))
    print(f"Saved {args.out}: shape={X.shape}, nan={np.isnan(X).sum()}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
