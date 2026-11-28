#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Cloud-Masked & Illumination-Invariant Physical/Spectral/Texture Feature Extractor (v2).
100% Pure-Vision / Signal-Processing, Zero-Label, Deterministic SEED = 42.

Key improvements over Phase 0 preview:
  1. Explicit cloud/haze masking (pixels with V > 0.80 & S < 0.16 excluded from surface stats!).
  2. CIE-Lab perceptual color space (L*, a* green-red, b* blue-yellow) with quantiles (p10, p50, p90).
  3. Dedicated disaster-domain RGB physical proxies:
     - Fire / Burn Scar: dark low-chroma char + ExG/VARI drop + brownish-black post shift
     - Tsunami / Coastal: blue-teal water mask + border-ring water + water-land boundary length (coastline!) + smooth low-texture water + muddy/brownish inundation
     - Volcano / Ash / Lava: mid-bright neutral grey ash blanket (low S, mid-high L*) + vegetation burial + high-red/orange lava/hot-spot tail (p99 of R-G & R-B)
     - Earthquake / Rubble: dense urban structural edges + high-frequency FFT energy + local variance/texture entropy + concrete/dust grey-tan color
     - Hurricane / Wind-Storm: high pre-vegetation (ExG) + widespread foliage loss + moisture/cloud/flood presence + scattered edge drop
     - Explosion / Blast: spatial concentration & radial decay (combined with DINOv2 Patch-OT in downstream)
"""

import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

SEED = 42


def rgb_to_lab_fast(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sRGB [0,1] -> CIE Lab (L* in [0,100], a*, b* in ~[-128,128])."""
    # Linearize sRGB
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # XYZ (D65)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return L, a, b_ch


def rgb_to_hsv_fast(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / (maxc + 1e-6), 0.0)
    h = np.zeros_like(maxc)
    mask = deltac > 1e-6
    rmask = mask & (maxc == r)
    gmask = mask & (maxc == g)
    bmask = mask & (maxc == b)
    h[rmask] = ((g[rmask] - b[rmask]) / (deltac[rmask] + 1e-6)) % 6.0
    h[gmask] = ((b[gmask] - r[gmask]) / (deltac[gmask] + 1e-6)) + 2.0
    h[bmask] = ((r[bmask] - g[bmask]) / (deltac[bmask] + 1e-6)) + 4.0
    return h / 6.0, s, v


def single_image_physics(rgb: np.ndarray) -> dict:
    """Extract cloud-masked physical/spectral/texture features from a 384x384 RGB [0,1] image."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    h, s, v = rgb_to_hsv_fast(rgb)
    L, a_ch, b_ch = rgb_to_lab_fast(rgb)
    chroma = np.hypot(a_ch, b_ch)

    # Cloud & haze mask
    cloud_mask = (v > 0.80) & (s < 0.16)
    cloud_frac = float(cloud_mask.mean())
    valid = ~cloud_mask
    if valid.mean() < 0.10:
        valid = np.ones_like(cloud_mask, dtype=bool)

    # RGB Vegetation indices
    exg = 2.0 * g - r - b
    ngrdi = (g - r) / (g + r + 1e-5)
    vari = np.clip((g - r) / (g + r - b + 1e-4), -2.0, 2.0)

    # Texture: Sobel edge + local std (5x5 window)
    sx = ndimage.sobel(gray, axis=1)
    sy = ndimage.sobel(gray, axis=0)
    edge = np.hypot(sx, sy)
    # Local variance via uniform filter
    mean_loc = ndimage.uniform_filter(gray, size=7)
    sq_loc = ndimage.uniform_filter(gray * gray, size=7)
    loc_std = np.sqrt(np.maximum(sq_loc - mean_loc * mean_loc, 0.0))

    # Material proxies (evaluated on non-cloud valid pixels)
    # 1. Char / Burned dark surface: very dark + low saturation (or dark brown) + NOT smooth blue water
    char_mask = (L < 24.0) & (b <= r + 0.03) & valid
    # 2. Volcanic Ash / Grey blanket: desaturated low-chroma neutral grey, mid-to-bright L* (28..76)
    ash_mask = (chroma < 8.5) & (L >= 28.0) & (L <= 76.0) & valid
    # 3. Water (Ocean/River/Flood): blue-dominant or dark smooth low-texture cyan/blue
    water_blue = (b > r + 0.025) & (b >= g - 0.02) & (L < 62.0) & valid
    smooth_water = water_blue & (loc_std < 0.045)
    # Muddy / turbid floodwater: low texture, brownish-grey-green, dark-mid L
    mud_water = (loc_std < 0.025) & (L >= 18.0) & (L <= 55.0) & (chroma < 16.0) & valid

    # Coastline proxy: border water & boundary perimeter of water_blue
    H, W = gray.shape
    m = max(1, int(0.15 * H))
    border = np.zeros((H, W), dtype=bool)
    border[:m, :] = True
    border[-m:, :] = True
    border[:, :m] = True
    border[:, -m:] = True
    border_water_frac = float(water_blue[border].mean())
    # Water-land edge (coastline length proxy)
    w_erode = ndimage.binary_erosion(water_blue, iterations=2)
    coast_edge_frac = float((water_blue & ~w_erode).mean())

    # 4. Lava / Active fire / Hot orange-red spot proxy
    red_excess = r - np.maximum(g, b)
    lava_mask = (r > 0.55) & (r > g + 0.12) & (r > b + 0.22) & valid
    # 5. Green vegetation fraction
    veg_mask = (exg > 0.06) & (a_ch < -4.0) & valid
    # 6. Urban / Rubble high-texture proxy
    high_tex_mask = (loc_std > 0.09) & valid
    # Edge directionality (intact buildings have orthogonal 0/90 deg edges; rubble has isotropic edges)
    ang = np.arctan2(sy, sx)  # [-pi, pi]
    # Circular variance of 4*angle (orthogonal edges align under 4*angle!)
    w_e = edge * valid
    w_sum = float(w_e.sum()) + 1e-8
    ortho_coherence = float(
        np.hypot((w_e * np.cos(4.0 * ang)).sum(), (w_e * np.sin(4.0 * ang)).sum()) / w_sum
    )

    # High-frequency FFT energy
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    dist = np.hypot(yy - cy, xx - cx)
    hf_energy = float(fft_mag[dist > (0.25 * H)].sum() / (fft_mag.sum() + 1e-8))

    v_L = L[valid]
    v_a = a_ch[valid]
    v_b = b_ch[valid]
    v_c = chroma[valid]
    v_exg = exg[valid]
    v_ngrdi = ngrdi[valid]
    v_vari = vari[valid]
    v_edge = edge[valid]
    v_lstd = loc_std[valid]

    return {
        "cloud_frac": cloud_frac,
        "L_mean": float(v_L.mean()), "L_std": float(v_L.std()),
        "L_p10": float(np.percentile(v_L, 10)), "L_p90": float(np.percentile(v_L, 90)),
        "a_mean": float(v_a.mean()), "a_std": float(v_a.std()),
        "b_mean": float(v_b.mean()), "b_std": float(v_b.std()),
        "chroma_mean": float(v_c.mean()), "chroma_std": float(v_c.std()),
        "sat_mean": float(s[valid].mean()),
        "exg_mean": float(v_exg.mean()), "exg_p90": float(np.percentile(v_exg, 90)),
        "ngrdi_mean": float(v_ngrdi.mean()),
        "vari_mean": float(v_vari.mean()),
        "veg_frac": float(veg_mask.mean()),
        "char_frac": float(char_mask.mean()),
        "ash_frac": float(ash_mask.mean()),
        "water_frac": float(water_blue.mean()),
        "smooth_water_frac": float(smooth_water.mean()),
        "mud_water_frac": float(mud_water.mean()),
        "border_water_frac": border_water_frac,
        "coast_edge_frac": coast_edge_frac,
        "lava_frac": float(lava_mask.mean()),
        "red_excess_p99": float(np.percentile(red_excess[valid], 99)),
        "edge_mean": float(v_edge.mean()), "edge_std": float(v_edge.std()),
        "loc_std_mean": float(v_lstd.mean()), "high_tex_frac": float(high_tex_mask.mean()),
        "ortho_coherence": ortho_coherence,
        "hf_energy": hf_energy,
    }


def process_one(args: tuple[str, str]) -> dict:
    sid, fen_dir_str = args
    folder = Path(fen_dir_str) / sid
    with Image.open(folder / "pre.jpg") as im_pre, Image.open(folder / "post.jpg") as im_post:
        pre_rgb = np.asarray(im_pre.convert("RGB").resize((384, 384), Image.BILINEAR), dtype=np.float32) / 255.0
        post_rgb = np.asarray(im_post.convert("RGB").resize((384, 384), Image.BILINEAR), dtype=np.float32) / 255.0

    sp = single_image_physics(pre_rgb)
    sq = single_image_physics(post_rgb)
    rec = {"Id": sid}
    for k, v in sp.items():
        rec[f"pre_{k}"] = v
    for k, v in sq.items():
        rec[f"post_{k}"] = v
    for k in sp:
        rec[f"delta_{k}"] = sq[k] - sp[k]

    # Distribution-level Earth Mover's (Wasserstein-1) distance on sorted Lab quantiles (alignment-invariant!)
    # Approximated via 32-quantile L1 distance
    q = np.linspace(0.05, 0.95, 19)
    for ch_i, cname in enumerate(["r", "g", "b"]):
        qp = np.quantile(pre_rgb[..., ch_i], q)
        qq = np.quantile(post_rgb[..., ch_i], q)
        rec[f"w1_{cname}"] = float(np.abs(qq - qp).mean())
    return rec


def main():
    t0 = time.time()
    data_dir = Path("/mnt/windows/datavidia_task2_data")
    sub = pd.read_csv(data_dir / "raw_task2" / "sample_submission.csv")
    ids = list(sub["Id"].astype(str))
    fen_dir = str(data_dir / "raw_task2" / "Fenomena")

    n_workers = min(14, os.cpu_count() or 4)
    print(f"[INFO] Extracting v2 cloud-masked Lab/RGB physics for {len(ids)} pairs on {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(process_one, [(sid, fen_dir) for sid in ids], chunksize=24))

    df = pd.DataFrame(rows)
    out_path = data_dir / "physics_v2.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[DONE] Saved {out_path} ({df.shape}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
