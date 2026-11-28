#!/usr/bin/env python3
"""
Phase 0 Image Forensics & Physical Feature EDA for Datavidia 11.0 Task 2.
Zero-label, pure-vision + physical/spectral/spatial diagnostics across all 3,180 pairs.
"""

import os
import sys
import json
import time
import glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats

SEED = 42
np.random.seed(SEED)


def find_dataset_root(base_dir: Path) -> tuple[Path, Path]:
    """Locate sample_submission.csv and Fenomena/ directory."""
    subs = list(base_dir.rglob("sample_submission.csv"))
    if not subs:
        raise FileNotFoundError(f"sample_submission.csv not found under {base_dir}")
    sub_path = subs[0]
    root = sub_path.parent
    # Find Fenomena directory (case-insensitive search if needed)
    fen_dir = None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() in ("fenomena", "phenomena", "images", "test"):
            # check if it contains subdirs with pre.jpg
            sample_children = list(p.iterdir())[:5]
            if any((c / "pre.jpg").exists() for c in sample_children if c.is_dir()):
                fen_dir = p
                break
    if fen_dir is None:
        # fallback: look for any dir containing pre.jpg
        pres = list(root.rglob("pre.jpg"))
        if pres:
            fen_dir = pres[0].parent.parent
        else:
            raise FileNotFoundError(f"Could not find Fenomena/<Id>/pre.jpg under {root}")
    return sub_path, fen_dir


def rgb_to_hsv_np(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized RGB [0,1] -> HSV [0,1]."""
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
    h = h / 6.0
    return h, s, v


def phase_correlation_shift(gray1: np.ndarray, gray2: np.ndarray) -> tuple[float, float, float]:
    """Estimate (dy, dx) translation shift and correlation peak via 2D FFT phase correlation."""
    g1 = gray1 - gray1.mean()
    g2 = gray2 - gray2.mean()
    # Apply Hann window to reduce edge artifacts
    h, w = g1.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f1 = np.fft.fft2(g1 * win)
    f2 = np.fft.fft2(g2 * win)
    cross = f1 * np.conj(f2)
    denom = np.abs(cross) + 1e-8
    r = np.fft.ifft2(cross / denom)
    r_abs = np.abs(r)
    max_idx = np.unravel_index(np.argmax(r_abs), r_abs.shape)
    peak = float(r_abs[max_idx])
    dy, dx = int(max_idx[0]), int(max_idx[1])
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dy), float(dx), peak


def sobel_edge_mag(gray: np.ndarray) -> np.ndarray:
    sx = ndimage.sobel(gray, axis=1)
    sy = ndimage.sobel(gray, axis=0)
    return np.hypot(sx, sy)


def extract_single_stats(rgb: np.ndarray) -> dict:
    """Compute physical/spectral/texture features for a single RGB [0,1] image (resized to 256x256)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    h, s, v = rgb_to_hsv_np(rgb)

    # RGB vegetation indices
    exg = 2.0 * g - r - b
    ngrdi = (g - r) / (g + r + 1e-5)

    # Cloud / haze proxy: very bright & desaturated
    cloud_mask = (v > 0.80) & (s < 0.15)
    # Dark / burn / shadow proxy
    dark_mask = v < 0.20
    # Grey ash / concrete / desaturated mid-bright proxy
    ash_mask = (s < 0.12) & (v >= 0.25) & (v <= 0.75)
    # Water proxy: blue > red, relatively dark/mid, low-to-mid saturation or blue hue
    water_mask = (b > r + 0.03) & (b > g - 0.02) & (v < 0.65)
    # Border water proxy (outer 15% ring of image - coastline indicator)
    H, W = gray.shape
    m = max(1, int(0.15 * H))
    border = np.zeros((H, W), dtype=bool)
    border[:m, :] = True
    border[-m:, :] = True
    border[:, :m] = True
    border[:, -m:] = True
    border_water_frac = float(water_mask[border].mean())

    # Red/orange hot/lava/soil proxy
    red_dom_mask = (r > g + 0.08) & (r > b + 0.10) & (v > 0.25)

    # Texture: Sobel edge magnitude & local std
    edge = sobel_edge_mag(gray)
    # High-freq FFT energy ratio
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    dist = np.hypot(yy - cy, xx - cx)
    hf_energy = float(fft_mag[dist > (0.25 * H)].sum() / (fft_mag.sum() + 1e-8))

    return {
        "r_mean": float(r.mean()), "g_mean": float(g.mean()), "b_mean": float(b.mean()),
        "r_std": float(r.std()), "g_std": float(g.std()), "b_std": float(b.std()),
        "gray_mean": float(gray.mean()), "gray_std": float(gray.std()),
        "sat_mean": float(s.mean()), "sat_std": float(s.std()),
        "val_mean": float(v.mean()), "val_std": float(v.std()),
        "exg_mean": float(exg.mean()), "exg_pos_frac": float((exg > 0.05).mean()),
        "ngrdi_mean": float(ngrdi.mean()),
        "cloud_frac": float(cloud_mask.mean()),
        "dark_frac": float(dark_mask.mean()),
        "ash_frac": float(ash_mask.mean()),
        "water_frac": float(water_mask.mean()),
        "border_water_frac": border_water_frac,
        "red_dom_frac": float(red_dom_mask.mean()),
        "edge_mean": float(edge.mean()), "edge_std": float(edge.std()),
        "hf_energy": hf_energy,
        "near_black_frac": float((v < 0.02).mean()),
        "near_white_frac": float((v > 0.98).mean()),
    }


def process_pair(args: tuple[str, str]) -> dict:
    sample_id, fen_dir_str = args
    folder = Path(fen_dir_str) / sample_id
    pre_path = folder / "pre.jpg"
    post_path = folder / "post.jpg"

    rec = {
        "Id": sample_id,
        "pre_exists": pre_path.exists(),
        "post_exists": post_path.exists(),
        "corrupt": False,
        "error": "",
    }
    if not (rec["pre_exists"] and rec["post_exists"]):
        rec["corrupt"] = True
        rec["error"] = "missing_file"
        return rec

    try:
        rec["pre_kb"] = pre_path.stat().st_size / 1024.0
        rec["post_kb"] = post_path.stat().st_size / 1024.0
        with Image.open(pre_path) as im_pre, Image.open(post_path) as im_post:
            rec["pre_w"], rec["pre_h"] = im_pre.size
            rec["post_w"], rec["post_h"] = im_post.size
            rec["pre_mode"] = im_pre.mode
            rec["post_mode"] = im_post.mode
            rec["same_size"] = (im_pre.size == im_post.size)

            # Resize to 256x256 for fast uniform physical/alignment forensics
            pre_rgb = np.asarray(im_pre.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            post_rgb = np.asarray(im_post.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    except Exception as e:
        rec["corrupt"] = True
        rec["error"] = str(e)[:120]
        return rec

    s_pre = extract_single_stats(pre_rgb)
    s_post = extract_single_stats(post_rgb)
    for k, v in s_pre.items():
        rec[f"pre_{k}"] = v
    for k, v in s_post.items():
        rec[f"post_{k}"] = v
    for k in s_pre:
        rec[f"delta_{k}"] = s_post[k] - s_pre[k]

    # Grayscale & illumination-normalized difference
    g_pre = 0.299 * pre_rgb[..., 0] + 0.587 * pre_rgb[..., 1] + 0.114 * pre_rgb[..., 2]
    g_post = 0.299 * post_rgb[..., 0] + 0.587 * post_rgb[..., 1] + 0.114 * post_rgb[..., 2]

    # Alignment check via phase correlation
    dy, dx, pc_peak = phase_correlation_shift(g_pre, g_post)
    rec["shift_dy"] = dy
    rec["shift_dx"] = dx
    rec["shift_mag"] = float(np.hypot(dy, dx))
    rec["pc_peak"] = pc_peak

    # Raw pixel difference
    diff_raw = np.abs(post_rgb - pre_rgb).mean(axis=2)
    rec["raw_mae"] = float(diff_raw.mean())
    rec["raw_p90"] = float(np.percentile(diff_raw, 90))
    rec["raw_std"] = float(diff_raw.std())

    # Illumination-normalized difference (z-score each channel independently)
    pre_z = (pre_rgb - pre_rgb.mean(axis=(0, 1), keepdims=True)) / (pre_rgb.std(axis=(0, 1), keepdims=True) + 1e-5)
    post_z = (post_rgb - post_rgb.mean(axis=(0, 1), keepdims=True)) / (post_rgb.std(axis=(0, 1), keepdims=True) + 1e-5)
    diff_norm = np.abs(post_z - pre_z).mean(axis=2)
    rec["norm_mae"] = float(diff_norm.mean())
    rec["norm_p95"] = float(np.percentile(diff_norm, 95))

    # Global Pearson correlation between pre and post grayscale
    if g_pre.std() > 1e-5 and g_post.std() > 1e-5:
        rec["gray_corr"] = float(np.corrcoef(g_pre.ravel(), g_post.ravel())[0, 1])
    else:
        rec["gray_corr"] = 0.0

    # Spatial concentration & radiality of change map (key for Explosion vs widespread disasters)
    # Smooth change map slightly
    c_map = ndimage.gaussian_filter(diff_norm, sigma=3.0)
    c_pos = np.maximum(c_map - np.median(c_map), 0.0)
    total_c = float(c_pos.sum()) + 1e-8
    H, W = c_map.shape
    yy, xx = np.mgrid[:H, :W]
    # Center of mass of excess change
    cy = float((yy * c_pos).sum() / total_c)
    cx = float((xx * c_pos).sum() / total_c)
    dist = np.hypot(yy - cy, xx - cx)
    # Radius of gyration normalized by half-diagonal
    r_gyr = float(np.sqrt(((dist ** 2) * c_pos).sum() / total_c) / (np.hypot(H, W) * 0.5))
    # Top-10% change concentration: fraction of excess change inside radius 0.25*H of peak
    peak_y, peak_x = np.unravel_index(np.argmax(c_map), c_map.shape)
    dist_peak = np.hypot(yy - peak_y, xx - peak_x)
    core_frac = float(c_pos[dist_peak < 0.25 * H].sum() / total_c)
    # Radial decay correlation (negative = strong localized radial falloff from peak)
    r_corr = float(np.corrcoef(dist_peak.ravel(), c_map.ravel())[0, 1]) if c_map.std() > 1e-5 else 0.0
    # Peak-to-median ratio
    peak_to_med = float(c_map.max() / (np.median(c_map) + 1e-5))

    rec["change_r_gyr"] = r_gyr
    rec["change_core_frac"] = core_frac
    rec["change_radial_corr"] = r_corr
    rec["change_peak_to_med"] = peak_to_med

    return rec


def main():
    t0 = time.time()
    data_dir = Path("/mnt/windows/datavidia_task2_data")
    sub_path, fen_dir = find_dataset_root(data_dir)
    print(f"[INFO] sample_submission: {sub_path}")
    print(f"[INFO] Fenomena dir:      {fen_dir}")

    sub = pd.read_csv(sub_path)
    print(f"[INFO] sample_submission shape: {sub.shape}, cols: {list(sub.columns)}")
    print(f"[INFO] NaNs: {sub.isna().sum().to_dict()}")
    print(f"[INFO] Unique IDs: {sub['Id'].nunique()} / {len(sub)}")
    print(f"[INFO] Value counts Phenomenon: {sub['Phenomenon'].value_counts(dropna=False).to_dict()}")

    disk_ids = sorted([p.name for p in fen_dir.iterdir() if p.is_dir()])
    sub_ids = list(sub["Id"].astype(str))
    set_disk = set(disk_ids)
    set_sub = set(sub_ids)
    print(f"[INFO] Disk folders: {len(disk_ids)} | Missing in disk: {len(set_sub - set_disk)} | Extra in disk: {len(set_disk - set_sub)}")

    # Run parallel forensics (or load cached parquet if --from-parquet)
    out_parquet = data_dir / "phase0_features.parquet"
    if "--from-parquet" in sys.argv and out_parquet.exists():
        df = pd.read_parquet(out_parquet)
        print(f"[INFO] Loaded cached {out_parquet} ({len(df)} rows, {len(df.columns)} cols)")
    else:
        n_workers = min(14, os.cpu_count() or 4)
        print(f"[INFO] Extracting Phase 0 forensics across {len(sub_ids)} pairs using {n_workers} workers...")
        tasks = [(sid, str(fen_dir)) for sid in sub_ids]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            rows = list(ex.map(process_pair, tasks, chunksize=32))
        df = pd.DataFrame(rows)
        df.to_parquet(out_parquet, index=False)
        print(f"[INFO] Saved {out_parquet} ({len(df)} rows, {len(df.columns)} cols) in {time.time()-t0:.1f}s")

    # Summary JSON for audit report
    valid = df[~df["corrupt"]]
    summary = {
        "n_sub": int(len(sub)),
        "n_unique_ids": int(sub["Id"].nunique()),
        "sub_cols": list(sub.columns),
        "sub_phenom_counts": sub["Phenomenon"].value_counts(dropna=False).to_dict(),
        "id_len_counts": sub["Id"].astype(str).str.len().value_counts().to_dict(),
        "n_disk_folders": int(len(disk_ids)),
        "missing_in_disk": int(len(set_sub - set_disk)),
        "extra_in_disk": int(len(set_disk - set_sub)),
        "n_corrupt": int(df["corrupt"].sum()),
        "pre_modes": valid["pre_mode"].value_counts().to_dict(),
        "post_modes": valid["post_mode"].value_counts().to_dict(),
        "same_size_pct": float(valid["same_size"].mean() * 100),
        "pre_res_top10": (valid["pre_w"].astype(str) + "x" + valid["pre_h"].astype(str)).value_counts().head(10).to_dict(),
        "post_res_top10": (valid["post_w"].astype(str) + "x" + valid["post_h"].astype(str)).value_counts().head(10).to_dict(),
        "pre_w_stats": valid["pre_w"].describe().to_dict(),
        "pre_h_stats": valid["pre_h"].describe().to_dict(),
        "pre_kb_stats": valid["pre_kb"].describe().to_dict(),
        "post_kb_stats": valid["post_kb"].describe().to_dict(),
        "near_blank_pre": int((valid["pre_gray_std"] < 0.02).sum()),
        "near_blank_post": int((valid["post_gray_std"] < 0.02).sum()),
        "high_cloud_pre_gt20pct": int((valid["pre_cloud_frac"] > 0.20).sum()),
        "high_cloud_post_gt20pct": int((valid["post_cloud_frac"] > 0.20).sum()),
        "high_cloud_delta_gt15pct": int((valid["delta_cloud_frac"].abs() > 0.15).sum()),
        "shift_mag_quantiles": {
            "p50": float(valid["shift_mag"].quantile(0.50)),
            "p75": float(valid["shift_mag"].quantile(0.75)),
            "p90": float(valid["shift_mag"].quantile(0.90)),
            "p95": float(valid["shift_mag"].quantile(0.95)),
            "gt_2px_pct": float((valid["shift_mag"] > 2.0).mean() * 100),
            "gt_5px_pct": float((valid["shift_mag"] > 5.0).mean() * 100),
            "gt_15px_pct": float((valid["shift_mag"] > 15.0).mean() * 100),
        },
        "pc_peak_quantiles": {
            "p10": float(valid["pc_peak"].quantile(0.10)),
            "p25": float(valid["pc_peak"].quantile(0.25)),
            "p50": float(valid["pc_peak"].quantile(0.50)),
            "p75": float(valid["pc_peak"].quantile(0.75)),
        },
        "key_metrics": {},
    }

    for col in [
        "raw_mae", "norm_mae", "gray_corr", "delta_val_mean", "delta_sat_mean",
        "delta_exg_mean", "delta_dark_frac", "delta_ash_frac", "delta_water_frac",
        "pre_water_frac", "post_water_frac", "pre_border_water_frac", "post_border_water_frac",
        "delta_edge_mean", "delta_hf_energy",
        "change_r_gyr", "change_core_frac", "change_radial_corr", "change_peak_to_med"
    ]:
        s = valid[col]
        summary["key_metrics"][col] = {
            "mean": float(s.mean()), "std": float(s.std()),
            "p10": float(s.quantile(0.10)), "p50": float(s.quantile(0.50)), "p90": float(s.quantile(0.90)),
        }

    # Quick PCA + KMeans (K=6) preview on physical features to check natural separability
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score

    feat_cols = [
        c for c in valid.columns
        if c.startswith(("pre_", "post_", "delta_", "raw_", "norm_", "gray_corr", "change_"))
        and pd.api.types.is_numeric_dtype(valid[c])
        and valid[c].dtype != bool
        and c not in ("pre_exists", "post_exists", "pre_w", "pre_h", "post_w", "post_h", "pre_kb", "post_kb")
    ]
    X = valid[feat_cols].fillna(0.0).values
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=15, random_state=SEED)
    Xp = pca.fit_transform(Xs)
    km = KMeans(n_clusters=6, n_init=20, random_state=SEED)
    labels = km.fit_predict(Xp)
    # Inspect physical profile of each preview cluster
    prof_cols = [
        "raw_mae", "norm_mae", "gray_corr", "shift_mag",
        "pre_exg_mean", "delta_exg_mean", "delta_dark_frac", "delta_ash_frac",
        "pre_water_frac", "post_water_frac", "delta_water_frac", "post_border_water_frac",
        "delta_val_mean", "delta_sat_mean", "delta_edge_mean", "post_cloud_frac",
        "change_r_gyr", "change_core_frac", "change_radial_corr", "change_peak_to_med"
    ]
    valid_c = valid.copy()
    valid_c["cluster"] = labels
    cluster_profiles = valid_c.groupby("cluster")[prof_cols].mean().round(4).to_dict(orient="index")
    summary["phys_preview"] = {
        "n_features": len(feat_cols),
        "pca15_var_explained": float(pca.explained_variance_ratio_.sum()),
        "kmeans6_silhouette": float(silhouette_score(Xp, labels)),
        "kmeans6_dbi": float(davies_bouldin_score(Xp, labels)),
        "kmeans6_sizes": {int(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()},
        "cluster_profiles": {int(k): v for k, v in cluster_profiles.items()},
    }

    out_json = data_dir / "phase0_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
