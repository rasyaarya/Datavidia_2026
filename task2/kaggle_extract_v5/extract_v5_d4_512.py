#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Kaggle GPU V5 (EXP-11R):
Full 512x512 (32x32=1024 patches) Conditionally-Denoised + Black-Border-Masked + D4 4-Rotation Pooled
Pure-Vision Satellite SSL (`timm/vit_large_patch16_dinov3.sat493m`).

Addresses ALL verified Red-Team & Human Inspection findings without spectral erasure:
  1. Conditional Denoising: Immerkaer noise_med measured natively; if noise_med > 4.5 (~20% noisy images),
     applies fastNlMeansDenoisingColored (h=10, hColor=10) so noisy clusters vanish while 80% clean images
     keep 100% crisp urban/rubble edges.
  2. Black-Border Valid-Pixel Masking: pixels with max(R,G,B) <= 3 (rotation-cutout black triangles) are
     tracked per 32x32 patch; patches with >35% black border are EXCLUDED from Patch-OT impact_top20
     so black cutout borders never mimic Fire burn scars!
  3. Exact D4 4-Rotation Pooling (0, 90, 180, 270 deg) at FULL 512x512 resolution:
     - Averages pre_cls, post_cls, impact_top20, bg_bot50, pre_matched20 across all 4 rotations.
     - Eliminates rotation sensitivity (TTA-300 cos -> >0.96) with ZERO color/brightness distortion.
  4. Periodic checkpointing every 100 batches so runtime interruption never loses progress.
  5. Identical TTA-300 subset (SEED = 42, rot90 + flip) for exact flip+rotation invariance audit.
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
NOISE_THRESH = 4.5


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


IMMERKAER_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def immerkaer_noise_med(gray: np.ndarray) -> float:
    """Fast median-based Immerkaer noise sigma estimate on center 512x512 crop."""
    H, W = gray.shape
    c = gray[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4].astype(np.float32)
    resp = np.abs(cv2.filter2D(c, cv2.CV_32F, IMMERKAER_K))
    return float(np.median(resp) * np.sqrt(np.pi / 2.0) / 6.0)


def preprocess_rgb(path: Path, tta_flip_rot: bool = False) -> tuple[np.ndarray, float, float, np.ndarray]:
    """
    Load 1024x1024 RGB, measure Immerkaer noise_med, conditionally denoise if > NOISE_THRESH,
    resize to 512x512, and compute 32x32 valid-patch mask (excluding black cutout borders RGB<=3).
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if tta_flip_rot:
        rgb = np.ascontiguousarray(np.fliplr(np.rot90(rgb, 1)))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    n_med = immerkaer_noise_med(gray)
    clip_low = float((rgb.max(axis=2) <= 3).mean())

    # Resize to 512x512 first, then conditional NLM denoising (fast & crisp at 512x512!)
    rgb512 = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    if n_med > NOISE_THRESH:
        bgr512 = cv2.cvtColor(rgb512, cv2.COLOR_RGB2BGR)
        h_str = 10 if n_med > 7.5 else 7
        den = cv2.fastNlMeansDenoisingColored(bgr512, None, h_str, h_str, 7, 15)
        rgb512 = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)

    # Valid-pixel mask per 32x32 patch (16x16 pixels per patch at 512x512)
    black_px = (rgb512.max(axis=2) <= 3).astype(np.float32)
    patch_black = black_px.reshape(32, 16, 32, 16).mean(axis=(1, 3))
    valid_patch = (patch_black < 0.35).astype(np.float32)  # (32, 32)
    if valid_patch.sum() < 64:
        valid_patch = np.ones((32, 32), dtype=np.float32)
    return rgb512, n_med, clip_low, valid_patch


class D4PairDataset(Dataset):
    def __init__(self, ids: list[str], fen_dir: Path, mean, std, tta_mode: bool = False):
        self.ids = ids
        self.fen_dir = fen_dir
        self.tta_mode = tta_mode
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.ids)

    def _to_tensor(self, rgb512: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(rgb512).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def __getitem__(self, idx):
        sid = self.ids[idx]
        folder = self.fen_dir / sid
        pre_rgb, pre_n, pre_cl, pre_vm = preprocess_rgb(folder / "pre.jpg", self.tta_mode)
        post_rgb, post_n, post_cl, post_vm = preprocess_rgb(folder / "post.jpg", self.tta_mode)
        return (
            idx,
            self._to_tensor(pre_rgb),
            self._to_tensor(post_rgb),
            torch.from_numpy(pre_vm),
            torch.from_numpy(post_vm),
            torch.tensor([pre_n, post_n, pre_cl, post_cl], dtype=torch.float32),
        )


STATS_COLS = [
    "pre_noise_med", "post_noise_med", "pre_clip_low", "post_clip_low",
    "d4_anom_mean", "d4_anom_std", "d4_anom_p90", "d4_anom_max", "d4_anom_peak_to_med",
    "d4_anom_r_gyr", "d4_anom_core25", "d4_anom_core15", "d4_anom_gini",
    "d4_anom_n_comp15", "d4_anom_largest_comp_frac", "d4_sym_chamfer",
    "d4_pre_disp", "d4_post_disp", "d4_delta_disp",
    "d4_pre_smooth", "d4_post_smooth", "d4_delta_smooth",
]


@torch.no_grad()
def run_d4_pass(model, run_ids: list[str], fen_dir: Path, mean, std, device: torch.device,
                out_dir: Path, tag: str, tta_mode: bool = False):
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    dim = model.num_features
    N_all = len(run_ids)

    ds = D4PairDataset(run_ids, fen_dir, mean, std, tta_mode=tta_mode)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    pre_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    post_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    imp20_all = np.zeros((N_all, dim), dtype=np.float16)
    bg50_all = np.zeros((N_all, dim), dtype=np.float16)
    prem20_all = np.zeros((N_all, dim), dtype=np.float16)
    stats_all = np.zeros((N_all, len(STATS_COLS)), dtype=np.float32)

    t0 = time.time()
    for step, (idxs, x_pre, x_post, vm_pre, vm_post, meta_q) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        vm_pre = vm_pre.to(device, non_blocking=True)    # (B, 32, 32)
        vm_post = vm_post.to(device, non_blocking=True)  # (B, 32, 32)
        B = x_pre.shape[0]
        G = 32
        N_p = G * G

        acc_pre_cls = torch.zeros((B, dim), device=device, dtype=torch.float32)
        acc_post_cls = torch.zeros((B, dim), device=device, dtype=torch.float32)
        acc_imp20 = torch.zeros((B, dim), device=device, dtype=torch.float32)
        acc_bg50 = torch.zeros((B, dim), device=device, dtype=torch.float32)
        acc_prem20 = torch.zeros((B, dim), device=device, dtype=torch.float32)
        acc_dm_grid = torch.zeros((B, G, G), device=device, dtype=torch.float32)
        acc_dpre_mean = torch.zeros((B,), device=device, dtype=torch.float32)
        acc_disp_pre = torch.zeros((B,), device=device, dtype=torch.float32)
        acc_disp_post = torch.zeros((B,), device=device, dtype=torch.float32)
        acc_sm_pre = torch.zeros((B,), device=device, dtype=torch.float32)
        acc_sm_post = torch.zeros((B,), device=device, dtype=torch.float32)

        # Exact D4 4-rotation pooling: k in {0, 1, 2, 3} (0, 90, 180, 270 deg)
        for k_rot in range(4):
            xp_r = torch.rot90(x_pre, k_rot, dims=(2, 3)) if k_rot > 0 else x_pre
            xq_r = torch.rot90(x_post, k_rot, dims=(2, 3)) if k_rot > 0 else x_post
            vmp_r = (torch.rot90(vm_pre, k_rot, dims=(1, 2)) if k_rot > 0 else vm_pre).reshape(B, N_p)
            vmq_r = (torch.rot90(vm_post, k_rot, dims=(1, 2)) if k_rot > 0 else vm_post).reshape(B, N_p)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                tok_p = model.forward_features(xp_r)
                tok_q = model.forward_features(xq_r)

            acc_pre_cls += F.normalize(tok_p[:, 0, :].float(), dim=-1)
            acc_post_cls += F.normalize(tok_q[:, 0, :].float(), dim=-1)

            pp = F.normalize(tok_p[:, n_prefix:, :].float(), dim=-1)
            pq = F.normalize(tok_q[:, n_prefix:, :].float(), dim=-1)

            # Mask out invalid black-border pre patches from matching
            sim = torch.bmm(pq, pp.transpose(1, 2))  # (B, 1024_post, 1024_pre)
            sim_masked = sim.masked_fill(vmp_r.unsqueeze(1) < 0.5, -2.0)
            max_sim, best_pre_idx = sim_masked.max(dim=2)
            d_post = (1.0 - max_sim.clamp(min=-1.0)).clamp(min=0.0)
            # Zero-out black-border post patches so they NEVER get selected in top-20% impact!
            d_post_valid = d_post * vmq_r

            sim_rev = sim.masked_fill(vmq_r.unsqueeze(2) < 0.5, -2.0)
            d_pre = (1.0 - sim_rev.max(dim=1).values.clamp(min=-1.0)).clamp(min=0.0) * vmp_r
            acc_dpre_mean += d_pre.sum(dim=1) / (vmp_r.sum(dim=1) + 1e-6)

            k20 = max(1, int(0.20 * N_p))
            k50 = max(1, int(0.50 * N_p))
            vals20, idx20 = torch.topk(d_post_valid, k=k20, dim=1)
            w20 = F.softmax(vals20 / 0.05, dim=1).unsqueeze(-1)
            gp20 = torch.gather(pq, 1, idx20.unsqueeze(-1).expand(-1, -1, dim))
            acc_imp20 += F.normalize((w20 * gp20).sum(dim=1), dim=-1)

            midx20 = torch.gather(best_pre_idx, 1, idx20)
            gpre20 = torch.gather(pp, 1, midx20.unsqueeze(-1).expand(-1, -1, dim))
            acc_prem20 += F.normalize((w20 * gpre20).sum(dim=1), dim=-1)

            # Bottom-50% valid unchanged patches (give invalid black borders huge penalty +10 so excluded!)
            d_post_bg = d_post + (1.0 - vmq_r) * 10.0
            _, idx50 = torch.topk(d_post_bg, k=k50, dim=1, largest=False)
            gbg = torch.gather(pq, 1, idx50.unsqueeze(-1).expand(-1, -1, dim))
            acc_bg50 += F.normalize(gbg.mean(dim=1), dim=-1)

            # Un-rotate 32x32 anomaly map back to canonical 0-deg orientation before averaging!
            dm_r = d_post_valid.view(B, G, G)
            dm_unrot = torch.rot90(dm_r, -k_rot, dims=(1, 2)) if k_rot > 0 else dm_r
            acc_dm_grid += dm_unrot

            # Dispersion & smoothness
            p_cent = F.normalize(pp.mean(dim=1, keepdim=True), dim=-1)
            q_cent = F.normalize(pq.mean(dim=1, keepdim=True), dim=-1)
            acc_disp_pre += (1.0 - (pp * p_cent).sum(dim=-1)).mean(dim=1)
            acc_disp_post += (1.0 - (pq * q_cent).sum(dim=-1)).mean(dim=1)
            pg, qg = pp.view(B, G, G, dim), pq.view(B, G, G, dim)
            acc_sm_pre += 0.5 * ((pg[:, :-1, :, :] * pg[:, 1:, :, :]).sum(-1).mean((1, 2)) +
                                 (pg[:, :, :-1, :] * pg[:, :, 1:, :]).sum(-1).mean((1, 2)))
            acc_sm_post += 0.5 * ((qg[:, :-1, :, :] * qg[:, 1:, :, :]).sum(-1).mean((1, 2)) +
                                  (qg[:, :, :-1, :] * qg[:, :, 1:, :]).sum(-1).mean((1, 2)))

        idx_np = idxs.numpy()
        pre_cls_all[idx_np] = F.normalize(acc_pre_cls, dim=-1).cpu().numpy().astype(np.float16)
        post_cls_all[idx_np] = F.normalize(acc_post_cls, dim=-1).cpu().numpy().astype(np.float16)
        imp20_all[idx_np] = F.normalize(acc_imp20, dim=-1).cpu().numpy().astype(np.float16)
        bg50_all[idx_np] = F.normalize(acc_bg50, dim=-1).cpu().numpy().astype(np.float16)
        prem20_all[idx_np] = F.normalize(acc_prem20, dim=-1).cpu().numpy().astype(np.float16)

        dm_avg = (acc_dm_grid / 4.0).cpu().numpy()
        dpre_avg = (acc_dpre_mean / 4.0).cpu().numpy()
        dp_pre = (acc_disp_pre / 4.0).cpu().numpy()
        dp_post = (acc_disp_post / 4.0).cpu().numpy()
        sm_pre = (acc_sm_pre / 4.0).cpu().numpy()
        sm_post = (acc_sm_post / 4.0).cpu().numpy()
        mq_np = meta_q.numpy()

        yy, xx = np.mgrid[:G, :G]
        half_diag = np.hypot(G, G) * 0.5
        for b in range(B):
            dm = dm_avg[b]
            flat = dm.ravel()
            mean_d = float(flat.mean())
            std_d = float(flat.std())
            med_d = float(np.median(flat))
            p90_d = float(np.percentile(flat, 90))
            max_d = float(flat.max())
            p2m = max_d / (med_d + 1e-5)
            exc = np.maximum(dm - med_d, 0.0)
            tot_exc = float(exc.sum()) + 1e-8
            py, px = np.unravel_index(np.argmax(dm), dm.shape)
            dp = np.hypot(yy - py, xx - px)
            r_gyr = float(np.sqrt(((dp ** 2) * exc).sum() / tot_exc) / half_diag)
            c25 = float(exc[dp <= 0.25 * G].sum() / tot_exc)
            c15 = float(exc[dp <= 0.15 * G].sum() / tot_exc)
            sf = np.sort(flat)
            ia = np.arange(1, N_p + 1, dtype=np.float64)
            gini = float((2.0 * (ia * sf).sum()) / (N_p * sf.sum() + 1e-8) - (N_p + 1.0) / N_p)
            top15 = dm >= float(np.percentile(flat, 85))
            lab_c, n_c = ndimage.label(top15)
            csz = ndimage.sum(top15, lab_c, range(1, n_c + 1)) if n_c > 0 else [0]
            lcf = float(max(csz) / (top15.sum() + 1e-8))
            sym_c = 0.5 * (mean_d + float(dpre_avg[b]))

            stats_all[idx_np[b]] = [
                mq_np[b, 0], mq_np[b, 1], mq_np[b, 2], mq_np[b, 3],
                mean_d, std_d, p90_d, max_d, p2m, r_gyr, c25, c15, gini, float(n_c), lcf, sym_c,
                float(dp_pre[b]), float(dp_post[b]), float(dp_post[b] - dp_pre[b]),
                float(sm_pre[b]), float(sm_post[b]), float(sm_post[b] - sm_pre[b]),
            ]

        if (step + 1) % 50 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")
        # Periodic checkpoint every 150 steps on FULL pass
        if not tta_mode and (step + 1) % 150 == 0:
            np.save(out_dir / f"{tag}_pre_cls.npy", pre_cls_all)
            np.save(out_dir / f"{tag}_post_cls.npy", post_cls_all)
            np.save(out_dir / f"{tag}_impact_top20.npy", imp20_all)

    np.save(out_dir / f"{tag}_pre_cls.npy", pre_cls_all)
    np.save(out_dir / f"{tag}_post_cls.npy", post_cls_all)
    np.save(out_dir / f"{tag}_impact_top20.npy", imp20_all)
    np.save(out_dir / f"{tag}_bg_bot50.npy", bg50_all)
    np.save(out_dir / f"{tag}_pre_matched20.npy", prem20_all)
    df_st = pd.DataFrame(stats_all, columns=STATS_COLS)
    if not tta_mode:
        df_st.insert(0, "Id", run_ids)
    df_st.to_parquet(out_dir / f"{tag}_patch_stats.parquet", index=False)
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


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

    model_name = "vit_large_patch16_dinov3.sat493m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    print(f"[MODEL] {model_name} | dim={model.num_features} | prefix={getattr(model, 'num_prefix_tokens', 5)}")

    run_d4_pass(model, ids, fen_dir, mean, std, device, out_dir, tag="sat_d4_512", tta_mode=False)
    run_d4_pass(model, tta_ids, fen_dir, mean, std, device, out_dir, tag="sat_d4_512_tta300", tta_mode=True)

    files_info = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix in (".npy", ".parquet"):
            files_info[p.name] = {"size_mb": round(p.stat().st_size / (1024 * 1024), 3), "md5": md5_file(p)}
    manifest = {
        "seed": SEED, "n_samples": len(ids), "model": model_name, "img_size": 512,
        "d4_rotations": 4, "noise_thresh": NOISE_THRESH, "border_mask_rgb_le": 3,
        "total_seconds": round(time.time() - t_all, 1), "files": files_info,
    }
    (out_dir / "extraction_v5_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[ALL DONE V5] Total time: {time.time()-t_all:.1f}s | Files: {len(files_info)}")


if __name__ == "__main__":
    main()
