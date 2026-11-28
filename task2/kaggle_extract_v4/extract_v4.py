#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Kaggle GPU V4:
  Part 1: Pure-Vision Satellite SSL Backbone `vit_large_patch16_dinov3.sat493m` (512x512 -> 32x32=1024 patches)
          - Global pre/post CLS (3180 x 1024, float16)
          - Change-Attended Patch Pooling: impact_top20, bg_bot50, pre_matched20 (3180 x 1024, float16)
          - Patch-OT radiality, dispersion, smoothness, connected components (parquet)
          - Identical TTA-300 subset (SEED = 42) for honest rotation+flip Stability ARI
  Part 2: Empirical SIFT + RANSAC Homography/Affine Registration Audit on 200 deterministic pairs
          - Quantifies exact % of pairs that can be geometrically registered & before/after gray_corr.

100% COMPLIANT: Pure-vision SSL satellite model (public HTTP 200, no text/CLIP/VLM/SAM/external labels).
"""

import gc
import json
import time
import random
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

SEED = 42


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_data_paths() -> tuple[Path, Path]:
    base = Path("/kaggle/input")
    sub_path = list(base.rglob("sample_submission.csv"))[0]
    root = sub_path.parent
    fen_dir = None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() in ("fenomena", "phenomena"):
            fen_dir = p
            break
    if fen_dir is None:
        fen_dir = list(root.rglob("pre.jpg"))[0].parent.parent
    return sub_path, fen_dir


def run_sift_ransac_audit(ids: list[str], fen_dir: Path, out_dir: Path, n_sample: int = 200):
    """Test local keypoint SIFT + Lowe ratio + RANSAC Affine/Homography on 200 deterministic pairs."""
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sample_ids = [ids[i] for i in np.sort(rng.choice(len(ids), size=n_sample, replace=False))]
    sift = cv2.SIFT_create(nfeatures=2000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    rows = []
    for sid in sample_ids:
        folder = fen_dir / sid
        g1 = cv2.imread(str(folder / "pre.jpg"), cv2.IMREAD_GRAYSCALE)
        g2 = cv2.imread(str(folder / "post.jpg"), cv2.IMREAD_GRAYSCALE)
        g1 = cv2.resize(g1, (512, 512), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(g2, (512, 512), interpolation=cv2.INTER_AREA)

        raw_corr = float(np.corrcoef(g1.ravel(), g2.ravel())[0, 1]) if g1.std() > 1 and g2.std() > 1 else 0.0
        kp1, des1 = sift.detectAndCompute(g1, None)
        kp2, des2 = sift.detectAndCompute(g2, None)

        good = []
        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            matches = bf.knnMatch(des1, des2, k=2)
            for m_pair in matches:
                if len(m_pair) == 2 and m_pair[0].distance < 0.75 * m_pair[1].distance:
                    good.append(m_pair[0])

        inliers_aff, inliers_hom, warp_corr_aff, warp_corr_hom, scale_est, rot_deg = 0, 0, raw_corr, raw_corr, 1.0, 0.0
        if len(good) >= 6:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            # Affine RANSAC (robust against degenerate homography)
            M_aff, mask_a = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            if M_aff is not None and mask_a is not None:
                inliers_aff = int(mask_a.sum())
                scale_est = float(np.hypot(M_aff[0, 0], M_aff[0, 1]))
                rot_deg = float(np.degrees(np.arctan2(M_aff[1, 0], M_aff[0, 0])))
                if inliers_aff >= 10 and 0.5 <= scale_est <= 2.0:
                    w2 = cv2.warpAffine(g2, M_aff, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    valid = w2 > 0
                    if valid.mean() > 0.35 and g1[valid].std() > 1 and w2[valid].std() > 1:
                        warp_corr_aff = float(np.corrcoef(g1[valid], w2[valid])[0, 1])

            # Homography RANSAC
            H, mask_h = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
            if H is not None and mask_h is not None:
                inliers_hom = int(mask_h.sum())
                if inliers_hom >= 12:
                    w2h = cv2.warpPerspective(g2, H, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    valid = w2h > 0
                    if valid.mean() > 0.35 and g1[valid].std() > 1 and w2h[valid].std() > 1:
                        warp_corr_hom = float(np.corrcoef(g1[valid], w2h[valid])[0, 1])

        rows.append({
            "Id": sid, "n_good": len(good), "inliers_aff": inliers_aff, "inliers_hom": inliers_hom,
            "raw_corr": raw_corr, "warp_corr_aff": warp_corr_aff, "warp_corr_hom": warp_corr_hom,
            "scale_est": scale_est, "rot_deg": rot_deg,
        })

    df_r = pd.DataFrame(rows)
    df_r.to_parquet(out_dir / "ransac_audit_200.parquet", index=False)
    print(f"[RANSAC AUDIT 200 pairs in {time.time()-t0:.1f}s]")
    print(f"  raw_corr > 0.3: {(df_r['raw_corr']>0.3).mean()*100:.1f}% | median={df_r['raw_corr'].median():.3f}")
    print(f"  aff inliers>=15: {(df_r['inliers_aff']>=15).mean()*100:.1f}% | warp_corr_aff > 0.3: {(df_r['warp_corr_aff']>0.3).mean()*100:.1f}% | median={df_r['warp_corr_aff'].median():.3f}")
    print(f"  hom inliers>=15: {(df_r['inliers_hom']>=15).mean()*100:.1f}% | warp_corr_hom > 0.3: {(df_r['warp_corr_hom']>0.3).mean()*100:.1f}% | median={df_r['warp_corr_hom'].median():.3f}")


class PairImageDataset(Dataset):
    def __init__(self, ids: list[str], fen_dir: Path, img_size: int, mean, std, tta_mode: bool = False):
        self.ids = ids
        self.fen_dir = fen_dir
        self.tta_mode = tta_mode
        self.tf = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        folder = self.fen_dir / sid
        pre = Image.open(folder / "pre.jpg").convert("RGB")
        post = Image.open(folder / "post.jpg").convert("RGB")
        if self.tta_mode:
            pre = pre.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
            post = post.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
        return idx, self.tf(pre), self.tf(post)


SAT_PATCH_COLS = [
    "sat_anom_mean", "sat_anom_std", "sat_anom_p90", "sat_anom_max", "sat_anom_peak_to_med",
    "sat_anom_r_gyr", "sat_anom_core25", "sat_anom_core15", "sat_anom_radial_corr",
    "sat_anom_gini", "sat_anom_n_comp15", "sat_anom_largest_comp_frac", "sat_sym_chamfer",
    "sat_pre_disp", "sat_post_disp", "sat_delta_disp",
    "sat_pre_smooth", "sat_post_smooth", "sat_delta_smooth",
]


@torch.no_grad()
def extract_dinov3_sat(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    t0 = time.time()
    model_name = "vit_large_patch16_dinov3.sat493m"
    img_size = 512  # 32x32 = 1024 patches
    print(f"\n[START] DINOv3-SAT ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    dim = model.num_features
    print(f"  dim={dim}, num_prefix_tokens={n_prefix}, mean={mean}, std={std}")

    def run_pass(run_ids: list[str], tta_mode: bool):
        ds = PairImageDataset(run_ids, fen_dir, img_size, mean, std, tta_mode=tta_mode)
        dl = DataLoader(ds, batch_size=12, shuffle=False, num_workers=4, pin_memory=True)
        pre_cls = np.zeros((len(run_ids), dim), dtype=np.float16)
        post_cls = np.zeros((len(run_ids), dim), dtype=np.float16)
        imp20 = np.zeros((len(run_ids), dim), dtype=np.float16)
        bg50 = np.zeros((len(run_ids), dim), dtype=np.float16)
        pre_m20 = np.zeros((len(run_ids), dim), dtype=np.float16)
        stats = np.zeros((len(run_ids), len(SAT_PATCH_COLS)), dtype=np.float32)

        for step, (idxs, x_pre, x_post) in enumerate(dl):
            x_pre = x_pre.to(device, non_blocking=True)
            x_post = x_post.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                tok_pre = model.forward_features(x_pre)
                tok_post = model.forward_features(x_post)

            idx_np = idxs.numpy()
            pre_cls[idx_np] = tok_pre[:, 0, :].float().cpu().numpy().astype(np.float16)
            post_cls[idx_np] = tok_post[:, 0, :].float().cpu().numpy().astype(np.float16)

            p_pre = F.normalize(tok_pre[:, n_prefix:, :].float(), dim=-1)
            p_post = F.normalize(tok_post[:, n_prefix:, :].float(), dim=-1)
            B, N, D = p_post.shape
            G = int(round(N ** 0.5))
            assert G * G == N, f"Non-square patches: N={N}, n_prefix={n_prefix}"

            sim = torch.bmm(p_post, p_pre.transpose(1, 2))
            max_sim, best_pre_idx = sim.max(dim=2)
            d_post = (1.0 - max_sim).clamp(min=0.0)
            d_pre = (1.0 - sim.max(dim=1).values).clamp(min=0.0)

            k20 = max(1, int(0.20 * N))
            k50 = max(1, int(0.50 * N))
            vals20, idx20 = torch.topk(d_post, k=k20, dim=1)
            w20 = F.softmax(vals20 / 0.05, dim=1).unsqueeze(-1)
            g_post20 = torch.gather(p_post, 1, idx20.unsqueeze(-1).expand(-1, -1, D))
            imp20[idx_np] = (w20 * g_post20).sum(dim=1).cpu().numpy().astype(np.float16)

            m_idx20 = torch.gather(best_pre_idx, 1, idx20)
            g_pre20 = torch.gather(p_pre, 1, m_idx20.unsqueeze(-1).expand(-1, -1, D))
            pre_m20[idx_np] = (w20 * g_pre20).sum(dim=1).cpu().numpy().astype(np.float16)

            _, idx50 = torch.topk(d_post, k=k50, dim=1, largest=False)
            g_bg = torch.gather(p_post, 1, idx50.unsqueeze(-1).expand(-1, -1, D))
            bg50[idx_np] = g_bg.mean(dim=1).cpu().numpy().astype(np.float16)

            # Spatial dispersion & local smoothness
            pre_cent = F.normalize(p_pre.mean(dim=1, keepdim=True), dim=-1)
            post_cent = F.normalize(p_post.mean(dim=1, keepdim=True), dim=-1)
            pre_disp = (1.0 - (p_pre * pre_cent).sum(dim=-1)).mean(dim=1).cpu().numpy()
            post_disp = (1.0 - (p_post * post_cent).sum(dim=-1)).mean(dim=1).cpu().numpy()
            pg = p_pre.view(B, G, G, D)
            qg = p_post.view(B, G, G, D)
            pre_sm = 0.5 * ((pg[:, :-1, :, :] * pg[:, 1:, :, :]).sum(dim=-1).mean(dim=(1, 2)) +
                            (pg[:, :, :-1, :] * pg[:, :, 1:, :]).sum(dim=-1).mean(dim=(1, 2))).cpu().numpy()
            post_sm = 0.5 * ((qg[:, :-1, :, :] * qg[:, 1:, :, :]).sum(dim=-1).mean(dim=(1, 2)) +
                             (qg[:, :, :-1, :] * qg[:, :, 1:, :]).sum(dim=-1).mean(dim=(1, 2))).cpu().numpy()

            dm_np = d_post.cpu().numpy().reshape(B, G, G)
            dpre_np = d_pre.cpu().numpy()
            yy, xx = np.mgrid[:G, :G]
            half_diag = np.hypot(G, G) * 0.5

            for b in range(B):
                dm = dm_np[b]
                flat = dm.ravel()
                mean_d = float(flat.mean())
                std_d = float(flat.std())
                med_d = float(np.median(flat))
                p90_d = float(np.percentile(flat, 90))
                max_d = float(flat.max())
                peak_to_med = max_d / (med_d + 1e-5)
                exc = np.maximum(dm - med_d, 0.0)
                tot_exc = float(exc.sum()) + 1e-8
                py, px = np.unravel_index(np.argmax(dm), dm.shape)
                dp = np.hypot(yy - py, xx - px)
                r_gyr = float(np.sqrt(((dp ** 2) * exc).sum() / tot_exc) / half_diag)
                c25 = float(exc[dp <= 0.25 * G].sum() / tot_exc)
                c15 = float(exc[dp <= 0.15 * G].sum() / tot_exc)
                rcorr = float(np.corrcoef(dp.ravel(), flat)[0, 1]) if std_d > 1e-6 else 0.0
                sf = np.sort(flat)
                ia = np.arange(1, N + 1, dtype=np.float64)
                gini = float((2.0 * (ia * sf).sum()) / (N * sf.sum() + 1e-8) - (N + 1.0) / N)

                top15 = dm >= float(np.percentile(flat, 85))
                lab_c, n_c = ndimage.label(top15)
                csz = ndimage.sum(top15, lab_c, range(1, n_c + 1)) if n_c > 0 else [0]
                lcf = float(max(csz) / (top15.sum() + 1e-8))
                sym_c = 0.5 * (mean_d + float(dpre_np[b].mean()))

                stats[idx_np[b]] = [
                    mean_d, std_d, p90_d, max_d, peak_to_med,
                    r_gyr, c25, c15, rcorr, gini, float(n_c), lcf, sym_c,
                    float(pre_disp[b]), float(post_disp[b]), float(post_disp[b] - pre_disp[b]),
                    float(pre_sm[b]), float(post_sm[b]), float(post_sm[b] - pre_sm[b]),
                ]

            if (step + 1) % 50 == 0 or (step + 1) == len(dl):
                tag = "TTA" if tta_mode else "FULL"
                print(f"  [DINOv3-SAT {tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

        return pre_cls, post_cls, imp20, bg50, pre_m20, stats

    p_c, q_c, imp, bg, pm, st = run_pass(ids, tta_mode=False)
    np.save(out_dir / "sat_pre_cls.npy", p_c)
    np.save(out_dir / "sat_post_cls.npy", q_c)
    np.save(out_dir / "sat_impact_top20.npy", imp)
    np.save(out_dir / "sat_bg_bot50.npy", bg)
    np.save(out_dir / "sat_pre_matched20.npy", pm)
    df_st = pd.DataFrame(st, columns=SAT_PATCH_COLS)
    df_st.insert(0, "Id", ids)
    df_st.to_parquet(out_dir / "sat_patch_stats.parquet", index=False)

    tp_c, tq_c, timp, tbg, tpm, tst = run_pass(tta_ids, tta_mode=True)
    np.save(out_dir / "sat_tta300_pre_cls.npy", tp_c)
    np.save(out_dir / "sat_tta300_post_cls.npy", tq_c)
    np.save(out_dir / "sat_tta300_impact_top20.npy", timp)
    np.save(out_dir / "sat_tta300_bg_bot50.npy", tbg)
    np.save(out_dir / "sat_tta300_pre_matched20.npy", tpm)
    pd.DataFrame(tst, columns=SAT_PATCH_COLS).to_parquet(out_dir / "sat_tta300_patch_stats.parquet", index=False)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] DINOv3-SAT in {time.time()-t0:.1f}s")


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__}, timm={timm.__version__}, cv2={cv2.__version__}, device={device}")

    out_dir = Path("/kaggle/working")
    sub_path, fen_dir = find_data_paths()
    ids = list(pd.read_csv(sub_path)["Id"].astype(str))
    assert len(ids) == 3180

    rng = np.random.default_rng(SEED)
    tta_indices = np.sort(rng.choice(len(ids), size=300, replace=False))
    tta_ids = [ids[i] for i in tta_indices]
    np.save(out_dir / "tta300_indices.npy", tta_indices)

    run_sift_ransac_audit(ids, fen_dir, out_dir, n_sample=200)
    extract_dinov3_sat(ids, tta_ids, fen_dir, out_dir, device)

    files_info = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix in (".npy", ".parquet"):
            files_info[p.name] = {"size_mb": round(p.stat().st_size / (1024 * 1024), 3), "md5": md5_file(p)}
    manifest = {
        "seed": SEED, "n_samples": len(ids), "model": "timm/vit_large_patch16_dinov3.sat493m", "img_size": 512,
        "total_seconds": round(time.time() - t_all, 1), "files": files_info,
    }
    (out_dir / "extraction_v4_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[ALL DONE V4] Total time: {time.time()-t_all:.1f}s | Files: {len(files_info)}")


if __name__ == "__main__":
    main()
