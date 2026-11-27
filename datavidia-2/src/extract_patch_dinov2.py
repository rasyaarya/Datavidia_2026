"""Ekstraksi fitur DINOv2 tingkat patch (pure-vision, tanpa prompt) yang tahan-rotasi & tahan-awan/nodata.

Model: timm `vit_base_patch14_dinov2.lvd142m` (publik, Meta AI DINOv2, tanpa modifikasi).
Fitur per pasangan (pre, post):
- CLS & masked mean-patch untuk pre & post (mengabaikan patch awan dan border hitam nodata)
- Novelty-weighted post patch embedding & displacement-weighted pre patch embedding
  (berbasis pencocokan nearest-neighbor antar-patch sehingga invarian terhadap rotasi & geseran)
- Statistik konsentrasi spasial kerusakan (Gini, Moran's I, peluruhan radial dari puncak, intra-image uniformity)
"""
import argparse
import os
import time
import numpy as np
import torch
import timm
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
    return float((valid.sum() / w_sum) * (num / var)) if w_sum > 0 else 0.0


def _softmax(x: np.ndarray, temp: float = 0.12) -> np.ndarray:
    z = (x - x.max()) / temp
    e = np.exp(z)
    return e / (e.sum() + 1e-12)


def load_image_and_patch_masks(path: str, size: int, crop: float, patch_sz: int = 14):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        c = int(w * crop)
        l = (w - c) // 2
        im = im.crop((l, l, l + c, l + c)).resize((size, size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0

    # Patch-level valid mask (non-nodata & non-cloud)
    g = size // patch_sz
    nodata = (arr[:, :, 0] < 0.04) & (arr[:, :, 1] < 0.04) & (arr[:, :, 2] < 0.04)
    mx, mn = arr.max(axis=2), arr.min(axis=2)
    sat = (mx - mn) / (mx + 1e-4)
    cloud = (mn > 0.78) & (sat < 0.16)
    valid_px = (~nodata) & (~cloud)

    # Reshape into (g, patch_sz, g, patch_sz) -> patch valid fraction
    vp = valid_px.reshape(g, patch_sz, g, patch_sz).mean(axis=(1, 3))
    nd = nodata.reshape(g, patch_sz, g, patch_sz).mean(axis=(1, 3))
    cl = cloud.reshape(g, patch_sz, g, patch_sz).mean(axis=(1, 3))
    clear_patch = vp >= 0.45
    if clear_patch.sum() < 8:
        clear_patch = (1.0 - nd) >= 0.45
    if clear_patch.sum() < 4:
        clear_patch = np.ones((g, g), dtype=bool)

    ten = torch.from_numpy(arr.copy()).permute(2, 0, 1).float()
    return ten, clear_patch.ravel(), (1.0 - nd).mean(), cl.mean()


def compute_pair_stats(p_pre: np.ndarray, p_post: np.ndarray, m_pre: np.ndarray, m_post: np.ndarray, g: int):
    # L2-normalize patch tokens
    p0 = p_pre / (np.linalg.norm(p_pre, axis=1, keepdims=True) + 1e-8)
    p1 = p_post / (np.linalg.norm(p_post, axis=1, keepdims=True) + 1e-8)

    v0 = p0[m_pre]
    v1 = p1[m_post]
    mean0 = v0.mean(axis=0)
    mean1 = v1.mean(axis=0)

    # Cross-patch cosine similarity matrix (n_post_valid, n_pre_valid)
    sim = v1 @ v0.T
    nov1 = 1.0 - sim.max(axis=1)  # how novel each post patch is compared to ANY pre patch
    disp0 = 1.0 - sim.max(axis=0)  # how much each pre patch disappeared in post

    w1 = _softmax(nov1, temp=0.12)[:, None]
    w0 = _softmax(disp0, temp=0.12)[:, None]
    post_nov_attn = (w1 * v1).sum(axis=0)
    pre_disp_attn = (w0 * v0).sum(axis=0)

    # Map nov1 back onto (g, g) grid for spatial Moran's I & radial decay
    nov_grid = np.zeros((g, g), dtype=np.float32)
    m_grid = m_post.reshape(g, g)
    nov_grid.ravel()[m_post] = nov1

    nov_sorted = np.sort(nov1)[::-1]
    n_sum = float(nov1.sum()) + 1e-8
    nov_gini = _gini(nov1)
    top1_sh = float(nov_sorted[0] / n_sum)
    top4_sh = float(nov_sorted[: min(4, len(nov_sorted))].sum() / n_sum)
    top9_sh = float(nov_sorted[: min(9, len(nov_sorted))].sum() / n_sum)
    nov_max_med = float(nov_sorted[0] / (np.median(nov1) + 1e-4))
    nov_q90_q50 = float(np.quantile(nov1, 0.90) / (np.median(nov1) + 1e-4))
    nov_moran = _morans_i(nov_grid, m_grid)

    # Peak-centered radial decay
    masked_ng = np.where(m_grid, nov_grid, -1.0)
    py, px = np.unravel_index(np.argmax(masked_ng), (g, g))
    yy, xx = np.mgrid[0:g, 0:g]
    dp = np.hypot(yy - py, xx - px)
    mc = m_grid & (dp <= 1.5)
    mf = m_grid & (dp > 3.5)
    core_v = float(nov_grid[mc].mean()) if mc.any() else float(nov1.mean())
    far_v = float(nov_grid[mf].mean()) if mf.any() else float(nov1.mean())
    peak_decay = float(core_v / (far_v + 0.05))
    peak_drop = float(core_v - far_v)

    # Intra-image patch homogeneity (mean pairwise cosine among valid patches)
    intra0 = float((v0 @ v0.T).mean()) if len(v0) > 1 else 1.0
    intra1 = float((v1 @ v1.T).mean()) if len(v1) > 1 else 1.0

    # Symmetric disp spatial Moran
    disp_grid = np.zeros((g, g), dtype=np.float32)
    disp_grid.ravel()[m_pre] = disp0
    disp_moran = _morans_i(disp_grid, m_pre.reshape(g, g))

    stats = np.array([
        float(nov1.mean()), float(nov1.std()),
        float(np.quantile(nov1, 0.10)), float(np.quantile(nov1, 0.25)),
        float(np.quantile(nov1, 0.50)), float(np.quantile(nov1, 0.75)),
        float(np.quantile(nov1, 0.90)), float(nov1.max()),
        nov_gini, top1_sh, top4_sh, top9_sh, nov_max_med, nov_q90_q50,
        nov_moran, core_v, far_v, peak_decay, peak_drop,
        float(disp0.mean()), float(disp0.std()), _gini(disp0), disp_moran,
        intra0, intra1, intra1 - intra0,
        float(m_pre.mean()), float(m_post.mean()),
    ], dtype=np.float32)
    return mean0.astype(np.float32), mean1.astype(np.float32), pre_disp_attn.astype(np.float32), post_nov_attn.astype(np.float32), stats


STAT_NAMES = [
    "nov_mean", "nov_std", "nov_q10", "nov_q25", "nov_q50", "nov_q75", "nov_q90", "nov_max",
    "nov_gini", "nov_top1_sh", "nov_top4_sh", "nov_top9_sh", "nov_max_med", "nov_q90_q50",
    "nov_moran", "nov_core", "nov_far", "nov_peak_decay", "nov_peak_drop",
    "disp_mean", "disp_std", "disp_gini", "disp_moran",
    "intra_sim_pre", "intra_sim_post", "d_intra_sim",
    "valid_patch_pre", "valid_patch_post",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datavidia-2/data/Task-2/Fenomena")
    p.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--size", type=int, default=140)
    p.add_argument("--crop", type=float, default=0.88)
    p.add_argument("--out", default="datavidia-2/features/dinov2_patch140.npz")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(os.cpu_count() or 8)
    model = timm.create_model(a.model, pretrained=True, num_classes=0, img_size=a.size).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    g = a.size // 14

    ids = sorted(os.listdir(a.data))
    if a.limit:
        ids = ids[: a.limit]

    pre_cls_l, post_cls_l = [], []
    pre_mean_l, post_mean_l = [], []
    pre_disp_l, post_nov_l = [], []
    stats_l = []

    t0 = time.time()
    for i in range(0, len(ids), a.bs):
        b = ids[i : i + a.bs]
        t_pre, m_pre = [], []
        t_post, m_post = [], []
        for idx in b:
            tp, mp, _, _ = load_image_and_patch_masks(f"{a.data}/{idx}/pre.jpg", a.size, a.crop)
            tq, mq, _, _ = load_image_and_patch_masks(f"{a.data}/{idx}/post.jpg", a.size, a.crop)
            t_pre.append(tp)
            m_pre.append(mp)
            t_post.append(tq)
            m_post.append(mq)

        x0 = (torch.stack(t_pre) - mean) / std
        x1 = (torch.stack(t_post) - mean) / std
        with torch.inference_mode():
            f0 = model.forward_features(x0).numpy()
            f1 = model.forward_features(x1).numpy()

        npref = model.num_prefix_tokens
        pre_cls_l.append(f0[:, 0].astype(np.float32))
        post_cls_l.append(f1[:, 0].astype(np.float32))

        for j in range(len(b)):
            m0, m1, pd_a, pn_a, st = compute_pair_stats(
                f0[j, npref:], f1[j, npref:], m_pre[j], m_post[j], g
            )
            pre_mean_l.append(m0)
            post_mean_l.append(m1)
            pre_disp_l.append(pd_a)
            post_nov_l.append(pn_a)
            stats_l.append(st)

        if (i // a.bs) % 10 == 0 or (i + len(b)) == len(ids):
            print(f"{i + len(b)}/{len(ids)} {time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(
        a.out,
        ids=np.array(ids),
        pre_cls=np.concatenate(pre_cls_l),
        post_cls=np.concatenate(post_cls_l),
        pre_mean=np.stack(pre_mean_l),
        post_mean=np.stack(post_mean_l),
        pre_disp=np.stack(pre_disp_l),
        post_nov=np.stack(post_nov_l),
        stats=np.stack(stats_l),
        stat_names=np.array(STAT_NAMES),
    )
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
