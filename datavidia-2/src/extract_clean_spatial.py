"""Ekstraksi fitur pure-vision rotasi-invarian & tahan-artefak (tint, grayscale, awan, nodata).

Menghitung:
1. Deteksi air/awan/vegetasi/hangus/abu yang tervalidasi tekstur (membedakan air halus vs tint cyan kota).
2. Statistik distribusi antar-blok 12x12 di dalam masing-masing citra (Gini, kurtosis, top-k share, Moran's I)
   untuk menangkap anomali terlokalisasi (ledakan radiatif) vs kerusakan menyebar tanpa perlu registrasi piksel pre-post.
3. Pergeseran kuantil spektral & gradien pre->post yang 100% invarian terhadap rotasi.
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


def _morans_i(grid: np.ndarray, valid: np.ndarray) -> float:
    if valid.sum() < 6:
        return 0.0
    vals = grid[valid]
    mu = vals.mean()
    z = grid - mu
    var = float(np.sum((vals - mu) ** 2))
    if var <= 1e-12:
        return 0.0
    num = 0.0
    w_sum = 0.0
    h, w = grid.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for y in range(h):
            ny = y + dy
            if not (0 <= ny < h):
                continue
            for x in range(w):
                nx = x + dx
                if not (0 <= nx < w):
                    continue
                if valid[y, x] and valid[ny, nx]:
                    num += float(z[y, x] * z[ny, nx])
                    w_sum += 1.0
    if w_sum <= 0:
        return 0.0
    return float((valid.sum() / w_sum) * (num / var))


def _single_image_stats(img: np.ndarray, size: int = 192):
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    nodata = (r < 0.04) & (g < 0.04) & (b < 0.04)
    mx, mn = img.max(axis=2), img.min(axis=2)
    sat = (mx - mn) / (mx + 1e-4)
    cloud = (mn > 0.78) & (sat < 0.16)
    valid = ~nodata
    clear = valid & (~cloud)
    if clear.sum() < 64:
        clear = valid
    if clear.sum() < 16:
        clear = np.ones((size, size), dtype=bool)

    L = 0.299 * r + 0.587 * g + 0.114 * b
    mL = float(L[clear].mean())
    sL = float(L[clear].std()) + 1e-3
    Lz = (L - mL) / sL
    grad = _sobel_mag(L)
    grad_z = _sobel_mag(Lz)

    sat_mean = float(sat[clear].mean())
    is_gray = float(sat_mean < 0.05)

    # Global extreme tint check (artificial color wash: high channel imbalance across almost entire image)
    rg_diff = float(np.abs(r[clear].mean() - g[clear].mean()))
    rb_diff = float(np.abs(r[clear].mean() - b[clear].mean()))
    gb_diff = float(np.abs(g[clear].mean() - b[clear].mean()))
    tint_strength = max(rg_diff, rb_diff, gb_diff)

    # Smooth-validated water (ocean/river is BOTH bluish/dark AND low local gradient!)
    smooth = grad < 0.035
    if not is_gray:
        true_water = clear & smooth & (b > r + 0.015) & (b >= g - 0.015) & (L < 0.58)
        exg = 2.0 * g - r - b
        true_veg = clear & (exg > 0.035) & (g > r + 0.01)
        dark_char = clear & (L < 0.22) & (sat < 0.30) & (~true_water)
        gray_ash = clear & (sat < 0.18) & (L >= 0.22) & (L <= 0.72) & (grad < 0.045)
    else:
        true_water = clear & smooth & (L < 0.28)
        true_veg = np.zeros_like(clear)
        dark_char = clear & (L < 0.18) & (~smooth)
        gray_ash = clear & (L >= 0.25) & (L <= 0.70) & (grad < 0.04)

    # 12x12 grid spatial heterogeneity within this single image
    n_grid = 12
    bsz = size // n_grid
    g_mean = np.zeros((n_grid, n_grid), dtype=np.float32)
    l_mean = np.zeros((n_grid, n_grid), dtype=np.float32)
    w_grid = np.zeros((n_grid, n_grid), dtype=np.float32)
    v_grid = np.zeros((n_grid, n_grid), dtype=bool)
    for by in range(n_grid):
        ys = slice(by * bsz, (by + 1) * bsz)
        for bx in range(n_grid):
            xs = slice(bx * bsz, (bx + 1) * bsz)
            m = clear[ys, xs]
            if m.sum() >= 64:
                v_grid[by, bx] = True
                g_mean[by, bx] = grad_z[ys, xs][m].mean()
                l_mean[by, bx] = Lz[ys, xs][m].mean()
                w_grid[by, bx] = true_water[ys, xs][m].mean()

    gv = g_mean[v_grid] if v_grid.any() else np.array([0.0], dtype=np.float32)
    lv = l_mean[v_grid] if v_grid.any() else np.array([0.0], dtype=np.float32)
    wv = w_grid[v_grid] if v_grid.any() else np.array([0.0], dtype=np.float32)

    # Localized anomaly inside image (e.g. crater/blast spot or localized fire scar)
    l_anom = np.abs(l_mean - np.median(lv))
    g_anom = np.abs(g_mean - np.median(gv))
    anom = l_anom + 0.8 * g_anom
    av = anom[v_grid] if v_grid.any() else np.array([0.0], dtype=np.float32)
    av_sorted = np.sort(av)[::-1]
    anom_gini = _gini(av)
    anom_top3_sh = float(av_sorted[: min(3, len(av_sorted))].sum() / (av.sum() + 1e-6))
    anom_max_med = float(av_sorted[0] / (np.median(av) + 1e-3))
    anom_moran = _morans_i(anom, v_grid)
    g_moran = _morans_i(g_mean, v_grid)
    w_moran = _morans_i(w_grid, v_grid)

    # Coastline span across grid quadrants
    half = n_grid // 2
    q_w = []
    for qs_y in (slice(0, half), slice(half, n_grid)):
        for qs_x in (slice(0, half), slice(half, n_grid)):
            qm = v_grid[qs_y, qs_x]
            if qm.any():
                q_w.append(float(w_grid[qs_y, qs_x][qm].mean()))
    water_coast_span = float(max(q_w) - min(q_w)) if len(q_w) >= 2 else 0.0

    # Quantiles of grad & Lz
    gq = np.quantile(grad[clear], [0.1, 0.5, 0.9])
    gzq = np.quantile(grad_z[clear], [0.1, 0.5, 0.9])
    Lq = np.quantile(L[clear], [0.1, 0.5, 0.9])

    return {
        "nodata": float(nodata.mean()),
        "cloud": float(cloud[valid].mean()) if valid.any() else 0.0,
        "is_gray": is_gray,
        "sat_mean": sat_mean,
        "tint": tint_strength,
        "L_mean": mL,
        "L_std": sL,
        "L_q10": float(Lq[0]), "L_q50": float(Lq[1]), "L_q90": float(Lq[2]),
        "grad_q10": float(gq[0]), "grad_q50": float(gq[1]), "grad_q90": float(gq[2]),
        "gz_q10": float(gzq[0]), "gz_q50": float(gzq[1]), "gz_q90": float(gzq[2]),
        "water_frac": float(true_water[clear].mean()),
        "veg_frac": float(true_veg[clear].mean()),
        "char_frac": float(dark_char[clear].mean()),
        "ash_frac": float(gray_ash[clear].mean()),
        "water_coast_span": water_coast_span,
        "g_block_gini": _gini(gv),
        "g_block_std": float(gv.std()),
        "g_moran": g_moran,
        "w_moran": w_moran,
        "anom_gini": anom_gini,
        "anom_top3_sh": anom_top3_sh,
        "anom_max_med": anom_max_med,
        "anom_moran": anom_moran,
    }


def process_one(args_tuple):
    idx, data_dir, size = args_tuple
    with Image.open(os.path.join(data_dir, idx, "pre.jpg")) as im:
        pre = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(os.path.join(data_dir, idx, "post.jpg")) as im:
        post = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0

    s0 = _single_image_stats(pre, size)
    s1 = _single_image_stats(post, size)

    keys = list(s0.keys())
    vec = [s0[k] for k in keys] + [s1[k] for k in keys]
    # Rotation-invariant distribution shifts pre -> post
    diff_keys = [
        "sat_mean", "L_mean", "L_std", "L_q10", "L_q50", "L_q90",
        "grad_q10", "grad_q50", "grad_q90", "gz_q50", "gz_q90",
        "water_frac", "veg_frac", "char_frac", "ash_frac",
        "water_coast_span", "g_block_gini", "g_block_std", "g_moran",
        "anom_gini", "anom_top3_sh", "anom_max_med", "anom_moran",
    ]
    for k in diff_keys:
        vec.append(s1[k] - s0[k])
    return np.array(vec, dtype=np.float32)


def get_names():
    sample_keys = [
        "nodata", "cloud", "is_gray", "sat_mean", "tint", "L_mean", "L_std",
        "L_q10", "L_q50", "L_q90", "grad_q10", "grad_q50", "grad_q90",
        "gz_q10", "gz_q50", "gz_q90", "water_frac", "veg_frac", "char_frac", "ash_frac",
        "water_coast_span", "g_block_gini", "g_block_std", "g_moran", "w_moran",
        "anom_gini", "anom_top3_sh", "anom_max_med", "anom_moran",
    ]
    diff_keys = [
        "sat_mean", "L_mean", "L_std", "L_q10", "L_q50", "L_q90",
        "grad_q10", "grad_q50", "grad_q90", "gz_q50", "gz_q90",
        "water_frac", "veg_frac", "char_frac", "ash_frac",
        "water_coast_span", "g_block_gini", "g_block_std", "g_moran",
        "anom_gini", "anom_top3_sh", "anom_max_med", "anom_moran",
    ]
    return [f"pre_{k}" for k in sample_keys] + [f"post_{k}" for k in sample_keys] + [f"d_{k}" for k in diff_keys]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datavidia-2/data/Task-2/Fenomena")
    p.add_argument("--out", default="datavidia-2/features/vision_clean_192.npz")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    ids = sorted(os.listdir(args.data))
    names = get_names()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_one, [(idx, args.data, args.size) for idx in ids], chunksize=32))
    X = np.nan_to_num(np.stack(rows).astype(np.float32), nan=0.0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, ids=np.array(ids), features=X, names=np.array(names))
    print(f"Saved {args.out}: shape={X.shape}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
