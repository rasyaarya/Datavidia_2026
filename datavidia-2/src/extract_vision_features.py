"""Ekstraksi fitur pure-vision berbasis perubahan spektral, tekstur, dan distribusi spasial.

Seluruh fitur dihitung langsung dari piksel pasangan pre.jpg dan post.jpg (tanpa prompt/label eksternal)
dengan masking piksel nodata (border hitam) dan awan agar artefak batas/awan tidak merusak statistik perubahan.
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
    # Vectorized 3x3 Sobel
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


def _erode_mask(mask: np.ndarray, r: int = 2) -> np.ndarray:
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


def _masked_stats(arr: np.ndarray, mask: np.ndarray) -> list[float]:
    vals = arr[mask]
    if vals.size < 16:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    q10, q50, q90 = np.quantile(vals, [0.10, 0.50, 0.90])
    return [float(vals.mean()), float(vals.std()), float(q10), float(q50), float(q90)]


def process_one(args_tuple):
    idx, data_dir, size = args_tuple
    p_pre = os.path.join(data_dir, idx, "pre.jpg")
    p_post = os.path.join(data_dir, idx, "post.jpg")

    with Image.open(p_pre) as im:
        pre = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(p_post) as im:
        post = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0

    # Nodata & cloud masks
    nodata_pre = (pre[:, :, 0] < 0.04) & (pre[:, :, 1] < 0.04) & (pre[:, :, 2] < 0.04)
    nodata_post = (post[:, :, 0] < 0.04) & (post[:, :, 1] < 0.04) & (post[:, :, 2] < 0.04)
    both_valid = (~nodata_pre) & (~nodata_post)

    max_pre, min_pre = pre.max(axis=2), pre.min(axis=2)
    max_post, min_post = post.max(axis=2), post.min(axis=2)
    sat_pre = (max_pre - min_pre) / (max_pre + 1e-4)
    sat_post = (max_post - min_post) / (max_post + 1e-4)

    cloud_pre = (min_pre > 0.78) & (sat_pre < 0.16)
    cloud_post = (min_post > 0.78) & (sat_post < 0.16)
    clear_both = both_valid & (~cloud_pre) & (~cloud_post)
    if clear_both.sum() < 64:
        clear_both = both_valid
    if clear_both.sum() < 16:
        clear_both = np.ones((size, size), dtype=bool)

    interior_clear = _erode_mask(clear_both, r=2)
    if interior_clear.sum() < 32:
        interior_clear = clear_both

    # Spectral components
    r0, g0, b0 = pre[:, :, 0], pre[:, :, 1], pre[:, :, 2]
    r1, g1, b1 = post[:, :, 0], post[:, :, 1], post[:, :, 2]

    L0 = (r0 + g0 + b0) / 3.0
    L1 = (r1 + g1 + b1) / 3.0
    exg0 = 2.0 * g0 - r0 - b0
    exg1 = 2.0 * g1 - r1 - b1
    grvi0 = (g0 - r0) / (g0 + r0 + 1e-3)
    grvi1 = (g1 - r1) / (g1 + r1 + 1e-3)
    br0 = (b0 - r0) / (b0 + r0 + 1e-3)
    br1 = (b1 - r1) / (b1 + r1 + 1e-3)
    bg0 = (b0 - g0) / (b0 + g0 + 1e-3)
    bg1 = (b1 - g1) / (b1 + g1 + 1e-3)

    # Differences
    dR = r1 - r0
    dG = g1 - g0
    dB = b1 - b0
    dL = L1 - L0
    dSat = sat_post - sat_pre
    dExG = exg1 - exg0
    dGRVI = grvi1 - grvi0
    dBR = br1 - br0
    rgb_l2 = np.sqrt(dR ** 2 + dG ** 2 + dB ** 2)

    # Gradients / edges (structure & rubble vs smoothing ash)
    grad0 = _sobel_mag(L0)
    grad1 = _sobel_mag(L1)
    dgrad = grad1 - grad0
    grad_abs_diff = np.abs(dgrad)

    # Physical disaster proxy masks (on clear_both)
    n_cb = float(clear_both.sum())
    n_bv = float(max(1, both_valid.sum()))

    # 1) Water / Ocean / Inundation
    water0 = (b0 > r0 + 0.02) & (b0 >= g0 - 0.02) & (L0 < 0.65)
    water1 = (b1 > r1 + 0.02) & (b1 >= g1 - 0.02) & (L1 < 0.65)
    dark_water0 = (L0 < 0.22) & (b0 >= r0) & (sat_pre < 0.45)
    dark_water1 = (L1 < 0.22) & (b1 >= r1) & (sat_post < 0.45)
    w0 = water0 | dark_water0
    w1 = water1 | dark_water1
    water_pre_frac = float((w0 & clear_both).sum() / n_cb)
    water_post_frac = float((w1 & clear_both).sum() / n_cb)
    water_gain_frac = float(((~w0) & w1 & clear_both).sum() / n_cb)
    water_loss_frac = float((w0 & (~w1) & clear_both).sum() / n_cb)

    # 2) Vegetation & loss
    veg0 = (exg0 > 0.04) & (g0 > r0)
    veg1 = (exg1 > 0.04) & (g1 > r1)
    veg_pre_frac = float((veg0 & clear_both).sum() / n_cb)
    veg_post_frac = float((veg1 & clear_both).sum() / n_cb)
    veg_loss_frac = float((veg0 & (~veg1) & clear_both).sum() / n_cb)

    # 3) Burn / Char (darkening + dark post + vegetation loss)
    burn_mask = (dL < -0.10) & (L1 < 0.30) & (sat_post < 0.35) & clear_both
    deep_burn = (dL < -0.18) & (L1 < 0.22) & clear_both
    flame_mask = (r1 > 0.65) & ((r1 - b1) > 0.30) & (r1 > g1) & clear_both
    burn_frac = float(burn_mask.sum() / n_cb)
    deep_burn_frac = float(deep_burn.sum() / n_cb)
    flame_frac = float(flame_mask.sum() / n_cb)

    # 4) Volcanic Ash / Gray-Tan Blanket (desaturation + veg drop + gray/brown post + texture smoothing)
    ash_mask = (dSat < -0.05) & (sat_post < 0.22) & (L1 > 0.22) & (L1 < 0.75) & (rgb_l2 > 0.12) & clear_both
    ash_frac = float(ash_mask.sum() / n_cb)
    tan_ash_mask = (dExG < -0.05) & (sat_post < 0.25) & (dgrad < -0.01) & clear_both
    tan_ash_frac = float(tan_ash_mask.sum() / n_cb)

    # 5) Urban / Brightening / Rubble (structural increase or bright debris)
    rubble_mask = (grad_abs_diff > 0.05) & (rgb_l2 > 0.10) & interior_clear
    rubble_frac = float(rubble_mask.sum() / max(1.0, float(interior_clear.sum())))

    # Spatial distribution of change (8x8 grid of 32x32 cells)
    change_map = np.where(interior_clear, rgb_l2 + 1.5 * grad_abs_diff, 0.0)
    cell_sz = size // 8
    grid_change = np.zeros((8, 8), dtype=np.float32)
    grid_valid = np.zeros((8, 8), dtype=np.float32)
    grid_water0 = np.zeros((8, 8), dtype=np.float32)
    for gy_i in range(8):
        for gx_i in range(8):
            ys = slice(gy_i * cell_sz, (gy_i + 1) * cell_sz)
            xs = slice(gx_i * cell_sz, (gx_i + 1) * cell_sz)
            m = interior_clear[ys, xs]
            cnt = m.sum()
            grid_valid[gy_i, gx_i] = cnt
            if cnt >= 16:
                grid_change[gy_i, gx_i] = change_map[ys, xs][m].mean()
                grid_water0[gy_i, gx_i] = (w0[ys, xs] & m).sum() / cnt

    valid_cells = grid_valid >= 16
    vc_vals = grid_change[valid_cells] if valid_cells.sum() > 0 else np.array([0.0], dtype=np.float32)
    change_gini = _gini(vc_vals)
    vc_sum = float(vc_vals.sum()) + 1e-8
    vc_sorted = np.sort(vc_vals)[::-1]
    top1_share = float(vc_sorted[0] / vc_sum)
    top4_share = float(vc_sorted[: min(4, len(vc_sorted))].sum() / vc_sum)
    top8_share = float(vc_sorted[: min(8, len(vc_sorted))].sum() / vc_sum)
    peak_to_median = float(vc_sorted[0] / (np.median(vc_vals) + 1e-4))
    p90_to_p50_cell = float(np.quantile(vc_vals, 0.90) / (np.median(vc_vals) + 1e-4))

    # Peak-centered radial decay (captures radiant blast / explosion regardless of position)
    if valid_cells.sum() > 0:
        masked_grid = np.where(valid_cells, grid_change, -1.0)
        py, px = np.unravel_index(np.argmax(masked_grid), (8, 8))
        yy, xx = np.mgrid[0:8, 0:8]
        dist_peak = np.hypot(yy - py, xx - px)
        near_mask = valid_cells & (dist_peak <= 1.5)
        mid_mask = valid_cells & (dist_peak > 1.5) & (dist_peak <= 3.0)
        far_mask = valid_cells & (dist_peak > 3.0)
        e_near = float(grid_change[near_mask].mean()) if near_mask.any() else 0.0
        e_mid = float(grid_change[mid_mask].mean()) if mid_mask.any() else e_near
        e_far = float(grid_change[far_mask].mean()) if far_mask.any() else e_mid
        peak_radial_ratio = float(e_near / (e_far + 1e-4))
        peak_center_dist = float(np.hypot(py - 3.5, px - 3.5) / 5.0)
    else:
        e_near = e_mid = e_far = peak_radial_ratio = peak_center_dist = 0.0

    # Image-center radial profile
    yy_img, xx_img = np.mgrid[0:size, 0:size]
    rad_img = np.hypot((yy_img - size / 2.0) / (size / 2.0), (xx_img - size / 2.0) / (size / 2.0))
    m_inner = interior_clear & (rad_img <= 0.35)
    m_mid = interior_clear & (rad_img > 0.35) & (rad_img <= 0.70)
    m_outer = interior_clear & (rad_img > 0.70)
    e_img_inner = float(change_map[m_inner].mean()) if m_inner.sum() >= 16 else 0.0
    e_img_mid = float(change_map[m_mid].mean()) if m_mid.sum() >= 16 else 0.0
    e_img_outer = float(change_map[m_outer].mean()) if m_outer.sum() >= 16 else 0.0
    img_center_edge_ratio = float(e_img_inner / (e_img_outer + 1e-4))

    # Coastline asymmetry (max quadrant water - min quadrant water)
    q_waters = []
    half = size // 2
    for ys in (slice(0, half), slice(half, size)):
        for xs in (slice(0, half), slice(half, size)):
            qm = clear_both[ys, xs]
            if qm.sum() >= 16:
                q_waters.append(float((w0[ys, xs] & qm).sum() / qm.sum()))
    water_quad_span = float(max(q_waters) - min(q_waters)) if len(q_waters) >= 2 else 0.0

    # Assemble feature vector
    feats = [
        float(nodata_pre.mean()),
        float(nodata_post.mean()),
        float(both_valid.mean()),
        float((cloud_pre & both_valid).sum() / n_bv),
        float((cloud_post & both_valid).sum() / n_bv),
        water_pre_frac,
        water_post_frac,
        water_gain_frac,
        water_loss_frac,
        water_quad_span,
        veg_pre_frac,
        veg_post_frac,
        veg_loss_frac,
        burn_frac,
        deep_burn_frac,
        flame_frac,
        ash_frac,
        tan_ash_frac,
        rubble_frac,
        change_gini,
        top1_share,
        top4_share,
        top8_share,
        peak_to_median,
        p90_to_p50_cell,
        e_near,
        e_mid,
        e_far,
        peak_radial_ratio,
        peak_center_dist,
        e_img_inner,
        e_img_mid,
        e_img_outer,
        img_center_edge_ratio,
    ]

    for arr in (
        r0, g0, b0, L0, sat_pre, exg0, grvi0, br0, bg0,
        r1, g1, b1, L1, sat_post, exg1, grvi1, br1, bg1,
        dR, dG, dB, dL, dSat, dExG, dGRVI, dBR, rgb_l2,
    ):
        feats.extend(_masked_stats(arr, clear_both))

    for arr in (grad0, grad1, dgrad, grad_abs_diff, change_map):
        feats.extend(_masked_stats(arr, interior_clear))

    return np.array(feats, dtype=np.float32)


def get_feature_names() -> list[str]:
    names = [
        "nodata_pre", "nodata_post", "both_valid", "cloud_pre", "cloud_post",
        "water_pre_frac", "water_post_frac", "water_gain_frac", "water_loss_frac", "water_quad_span",
        "veg_pre_frac", "veg_post_frac", "veg_loss_frac",
        "burn_frac", "deep_burn_frac", "flame_frac",
        "ash_frac", "tan_ash_frac", "rubble_frac",
        "change_gini", "top1_share", "top4_share", "top8_share",
        "peak_to_median", "p90_to_p50_cell",
        "e_near", "e_mid", "e_far", "peak_radial_ratio", "peak_center_dist",
        "e_img_inner", "e_img_mid", "e_img_outer", "img_center_edge_ratio",
    ]
    stat_names = ["mean", "std", "q10", "q50", "q90"]
    for base in (
        "r0", "g0", "b0", "L0", "sat0", "exg0", "grvi0", "br0", "bg0",
        "r1", "g1", "b1", "L1", "sat1", "exg1", "grvi1", "br1", "bg1",
        "dR", "dG", "dB", "dL", "dSat", "dExG", "dGRVI", "dBR", "rgb_l2",
        "grad0", "grad1", "dgrad", "grad_abs_diff", "change_map",
    ):
        for st in stat_names:
            names.append(f"{base}_{st}")
    return names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datavidia-2/data/Task-2/Fenomena")
    p.add_argument("--out", default="datavidia-2/features/vision_change_256.npz")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    ids = sorted(os.listdir(args.data))
    names = get_feature_names()
    t0 = time.time()
    tasks = [(idx, args.data, args.size) for idx in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_one, tasks, chunksize=32))
    X = np.stack(rows).astype(np.float32)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, ids=np.array(ids), features=X, names=np.array(names))
    print(f"Saved {args.out}: shape={X.shape}, nan={np.isnan(X).sum()}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
