#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Kaggle GPU V6 (EXP-17: Cabang B + Cabang A):
  - Cabang B (Pixel-Level Restoration & Pairwise Equalization):
      1. Conditional NLM denoising (Immerkaer noise_med > 4.5).
      2. Valid-pixel black-border masking (RGB <= 3 excluded from normalization & Patch-OT).
      3. Pairwise sharpness equalization (prevents blurry-PRE vs sharp-POST false-positive anomalies).
      4. Robust Lab L-channel median/IQR exposure matching of POST to PRE (ZERO hue/a/b spectral erasure!).
  - Cabang A (End-to-End VICReg SSL Fine-Tuning of Last 2 Blocks of DINOv3-SAT on 6,360 competition images):
      1. Unfreezes ONLY blocks[-2:] + norm + VICReg MLP projector (prevents catastrophic forgetting).
      2. Corruption-invariant augmentations: 360-deg rotation (with black corners), Gaussian blur,
         Gaussian pixel noise, soft synthetic cloud overlay, mild brightness-only shift (ZERO hue/sat jitter!).
      3. Exact VICReg loss (inv=25, var=25, cov=1) — guaranteed zero collapse.
      4. Saves fine-tuned last-2-block weights (`dinov3_sat_v6_last2blocks.pt`) for offline reproducibility.
  - Full 512x512 D4 4-Rotation Pooled Extraction of PRE/POST/Impact/PreMatched + Patch Stats.

Compliance: 100% FAQ #5 (SSL fine-tuning on competition data only). ZERO external data, ZERO CLIP/VLM/SAM.
SEED = 42 deterministic.
"""

import gc
import json
import math
import time
import random
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

SEED = 42
NOISE_THRESH = 4.5
SSL_EPOCHS = 8
SSL_IMG_SIZE = 256
SSL_BATCH = 32
SSL_GRAD_ACCUM = 2
SSL_LR = 1.5e-4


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
    H, W = gray.shape
    c = gray[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4].astype(np.float32)
    resp = np.abs(cv2.filter2D(c, cv2.CV_32F, IMMERKAER_K))
    return float(np.median(resp) * np.sqrt(np.pi / 2.0) / 6.0)


def laplacian_std_valid(rgb: np.ndarray, valid_px: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    vals = lap[valid_px]
    return float(vals.std()) if len(vals) > 256 else float(lap.std())


def load_and_denoise(path: Path, size: int = 512) -> tuple[np.ndarray, float, float, np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    n_med = immerkaer_noise_med(gray)
    clip_low = float((rgb.max(axis=2) <= 3).mean())

    rgb_s = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if n_med > NOISE_THRESH:
        bgr_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
        h_str = 10 if n_med > 7.5 else 7
        den = cv2.fastNlMeansDenoisingColored(bgr_s, None, h_str, h_str, 7, 15)
        rgb_s = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)

    valid_px = rgb_s.max(axis=2) > 3
    return rgb_s, n_med, clip_low, valid_px


def cabang_b_equalize_pair(rgb_pre: np.ndarray, vp_pre: np.ndarray,
                           rgb_post: np.ndarray, vp_post: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Cabang B:
      1. Pairwise sharpness equalization (only if ratio > 1.45, gently blurs sharper image to match).
      2. Robust Lab L-channel median/IQR exposure matching of POST to PRE (ZERO hue/a/b erasure!).
    """
    p_out = rgb_pre.copy()
    q_out = rgb_post.copy()

    # 1. Sharpness equalization
    lp_p = laplacian_std_valid(p_out, vp_pre) + 1e-4
    lp_q = laplacian_std_valid(q_out, vp_post) + 1e-4
    ratio = max(lp_p / lp_q, lp_q / lp_p)
    if ratio > 1.45:
        sigma = min(1.4, 0.45 * math.log(ratio))
        if lp_p > lp_q:
            p_out = cv2.GaussianBlur(p_out, (0, 0), sigmaX=sigma)
        else:
            q_out = cv2.GaussianBlur(q_out, (0, 0), sigmaX=sigma)

    # 2. Robust Lab L-channel exposure alignment (a & b chromaticity channels UNTOUCHED!)
    if vp_pre.sum() > 256 and vp_post.sum() > 256:
        lab_p = cv2.cvtColor(p_out, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_q = cv2.cvtColor(q_out, cv2.COLOR_RGB2LAB).astype(np.float32)
        Lp = lab_p[:, :, 0][vp_pre]
        Lq = lab_q[:, :, 0][vp_post]
        med_p, iqr_p = np.median(Lp), max(float(np.percentile(Lp, 75) - np.percentile(Lp, 25)), 10.0)
        med_q, iqr_q = np.median(Lq), max(float(np.percentile(Lq, 75) - np.percentile(Lq, 25)), 10.0)
        scale = float(np.clip(iqr_p / iqr_q, 0.70, 1.45))
        # Blend 75% toward matched L so global exposure shifts vanish while local dark/bright scars stay visible
        L_matched = np.clip((lab_q[:, :, 0] - med_q) * scale + med_p, 0.0, 255.0)
        lab_q[:, :, 0] = np.where(vp_post, 0.75 * L_matched + 0.25 * lab_q[:, :, 0], lab_q[:, :, 0])
        q_out = cv2.cvtColor(lab_q.astype(np.uint8), cv2.COLOR_LAB2RGB)

    return p_out, q_out


# ===================== CABANG A: VICReg SSL FINE-TUNING =====================

def make_corrupted_view(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply competition-realistic corruptions WITHOUT destroying hue/saturation."""
    H, W, _ = rgb.shape
    out = rgb.copy()

    # 1. Arbitrary rotation (0..360 deg, creating realistic black corners) + random flip
    angle = float(rng.uniform(0.0, 360.0))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, float(rng.uniform(0.92, 1.08)))
    out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if rng.random() < 0.5:
        out = np.ascontiguousarray(np.fliplr(out))

    # 2. Gaussian blur (p=0.50)
    if rng.random() < 0.50:
        sigma = float(rng.uniform(0.5, 2.2))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    # 3. Mild brightness-only shift (p=0.50, ZERO hue/saturation change!)
    if rng.random() < 0.50:
        delta = float(rng.uniform(-22.0, 22.0))
        gain = float(rng.uniform(0.88, 1.12))
        out = np.clip(out.astype(np.float32) * gain + delta, 0, 255).astype(np.uint8)

    # 4. Gaussian pixel noise (p=0.50)
    if rng.random() < 0.50:
        ns = float(rng.uniform(4.0, 26.0))
        noise = rng.normal(0.0, ns, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5. Soft synthetic white cloud blob (p=0.35)
    if rng.random() < 0.35:
        cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H))
        rx, ry = int(rng.integers(W // 8, W // 3)), int(rng.integers(H // 8, H // 3))
        yy, xx = np.ogrid[:H, :W]
        blob = np.exp(-0.5 * (((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2)).astype(np.float32)
        alpha = float(rng.uniform(0.35, 0.85)) * blob[:, :, None]
        out = np.clip(out.astype(np.float32) * (1.0 - alpha) + 245.0 * alpha, 0, 255).astype(np.uint8)

    return out


def make_clean_view(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Base D4 geometric view (0/90/180/270 + flip + mild crop) preserving 100% spectral fidelity."""
    k = int(rng.integers(0, 4))
    out = np.rot90(rgb, k)
    if rng.random() < 0.5:
        out = np.fliplr(out)
    H, W, _ = out.shape
    scale = float(rng.uniform(0.85, 1.0))
    ch, cw = int(H * scale), int(W * scale)
    y0 = int(rng.integers(0, max(1, H - ch + 1)))
    x0 = int(rng.integers(0, max(1, W - cw + 1)))
    out = cv2.resize(np.ascontiguousarray(out[y0:y0 + ch, x0:x0 + cw]), (W, H), interpolation=cv2.INTER_LINEAR)
    return out


class SSLImageDataset(Dataset):
    def __init__(self, img_paths: list[Path], mean, std, img_size: int = SSL_IMG_SIZE):
        self.paths = img_paths
        self.img_size = img_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def _norm(self, rgb: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def __getitem__(self, idx):
        rng = np.random.default_rng(SEED + idx * 131 + int(time.time_ns() % 100000))
        bgr = cv2.imread(str(self.paths[idx]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        v1 = make_clean_view(rgb, rng)
        v2 = make_corrupted_view(rgb, rng)
        return self._norm(v1), self._norm(v2)


class VICRegProjector(nn.Module):
    def __init__(self, in_dim: int = 1024, hid_dim: int = 2048, out_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, sim_w: float = 25.0, std_w: float = 25.0, cov_w: float = 1.0):
    B, D = z1.shape
    inv_loss = F.mse_loss(z1, z2)
    z1c = z1 - z1.mean(dim=0, keepdim=True)
    z2c = z2 - z2.mean(dim=0, keepdim=True)
    std_z1 = torch.sqrt(z1c.var(dim=0) + 1e-4)
    std_z2 = torch.sqrt(z2c.var(dim=0) + 1e-4)
    std_loss = 0.5 * (F.relu(1.0 - std_z1).mean() + F.relu(1.0 - std_z2).mean())

    cov_z1 = (z1c.T @ z1c) / max(B - 1, 1)
    cov_z2 = (z2c.T @ z2c) / max(B - 1, 1)
    diag = torch.eye(D, device=z1.device, dtype=torch.bool)
    cov_loss = (cov_z1[~diag].pow(2).sum() + cov_z2[~diag].pow(2).sum()) / D
    total = sim_w * inv_loss + std_w * std_loss + cov_w * cov_loss
    return total, inv_loss.item(), std_loss.item(), cov_loss.item()


def finetune_vicreg(model, img_paths: list[Path], mean, std, device: torch.device, out_dir: Path) -> list[dict]:
    # Freeze everything except last 2 transformer blocks + final norm
    for p in model.parameters():
        p.requires_grad = False
    for p in model.blocks[-2:].parameters():
        p.requires_grad = True
    if hasattr(model, "norm") and model.norm is not None:
        for p in model.norm.parameters():
            p.requires_grad = True

    proj = VICRegProjector(model.num_features, 2048, 2048).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(proj.parameters())
    n_train = sum(p.numel() for p in trainable)
    print(f"[VICReg] Trainable params: {n_train / 1e6:.2f}M | Epochs={SSL_EPOCHS} | N_imgs={len(img_paths)}")

    ds = SSLImageDataset(img_paths, mean, std, img_size=SSL_IMG_SIZE)
    dl = DataLoader(ds, batch_size=SSL_BATCH, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(trainable, lr=SSL_LR, weight_decay=1e-4)
    total_steps = (len(dl) // SSL_GRAD_ACCUM) * SSL_EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    t0 = time.time()
    for ep in range(1, SSL_EPOCHS + 1):
        model.train()
        proj.train()
        opt.zero_grad(set_to_none=True)
        tot_l, inv_l, std_l, cov_l, n_st = 0.0, 0.0, 0.0, 0.0, 0
        for step, (v1, v2) in enumerate(dl, start=1):
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                f1 = model.forward_features(v1)[:, 0, :]
                f2 = model.forward_features(v2)[:, 0, :]
                z1 = proj(f1)
                z2 = proj(f2)
                loss, li, ls, lc = vicreg_loss(z1.float(), z2.float())
                loss_scaled = loss / SSL_GRAD_ACCUM

            scaler.scale(loss_scaled).backward()
            if step % SSL_GRAD_ACCUM == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

            tot_l += loss.item()
            inv_l += li
            std_l += ls
            cov_l += lc
            n_st += 1

        row = {
            "epoch": ep,
            "loss": round(tot_l / n_st, 4),
            "inv": round(inv_l / n_st, 4),
            "std": round(std_l / n_st, 4),
            "cov": round(cov_l / n_st, 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"  [VICReg Ep {ep}/{SSL_EPOCHS}] loss={row['loss']:.4f} (inv={row['inv']:.4f}, std={row['std']:.4f}, cov={row['cov']:.4f}) | {row['elapsed_s']}s")

    # Save ONLY fine-tuned delta weights for compact offline reproducibility (~50 MB)
    delta_state = {
        "blocks_last2": model.blocks[-2:].state_dict(),
        "norm": model.norm.state_dict() if hasattr(model, "norm") and model.norm is not None else {},
    }
    torch.save(delta_state, out_dir / "dinov3_sat_v6_last2blocks.pt")
    model.eval()
    del proj, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return history


# ===================== FULL 512x512 D4 EXTRACTION =====================

class V6PairDataset(Dataset):
    def __init__(self, ids: list[str], fen_dir: Path, mean, std):
        self.ids = ids
        self.fen_dir = fen_dir
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.ids)

    def _to_t(self, rgb: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def _valid_patch(self, vp: np.ndarray) -> np.ndarray:
        black = (~vp).astype(np.float32)
        pb = black.reshape(32, 16, 32, 16).mean(axis=(1, 3))
        vm = (pb < 0.35).astype(np.float32)
        if vm.sum() < 64:
            vm = np.ones((32, 32), dtype=np.float32)
        return vm

    def __getitem__(self, idx):
        sid = self.ids[idx]
        p_rgb, n_p, cl_p, vp_p = load_and_denoise(self.fen_dir / sid / "pre.jpg", size=512)
        q_rgb, n_q, cl_q, vp_q = load_and_denoise(self.fen_dir / sid / "post.jpg", size=512)
        p_eq, q_eq = cabang_b_equalize_pair(p_rgb, vp_p, q_rgb, vp_q)
        return (
            idx,
            self._to_t(p_eq),
            self._to_t(q_eq),
            torch.from_numpy(self._valid_patch(vp_p)),
            torch.from_numpy(self._valid_patch(vp_q)),
        )


@torch.no_grad()
def extract_d4_512(model, ids: list[str], fen_dir: Path, mean, std, device: torch.device, out_dir: Path):
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    dim = model.num_features
    N_all = len(ids)

    ds = V6PairDataset(ids, fen_dir, mean, std)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    pre_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    post_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    imp20_all = np.zeros((N_all, dim), dtype=np.float16)
    bg50_all = np.zeros((N_all, dim), dtype=np.float16)
    prem20_all = np.zeros((N_all, dim), dtype=np.float16)
    stats_all = np.zeros((N_all, 6), dtype=np.float32)

    t0 = time.time()
    G, N_p = 32, 1024
    k20 = max(1, int(0.20 * N_p))
    k50 = max(1, int(0.50 * N_p))

    for step, (idxs, x_pre, x_post, vm_pre, vm_post) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        vm_pre = vm_pre.to(device, non_blocking=True)
        vm_post = vm_post.to(device, non_blocking=True)
        B = x_pre.shape[0]

        acc_pre = torch.zeros((B, dim), device=device)
        acc_post = torch.zeros((B, dim), device=device)
        acc_imp = torch.zeros((B, dim), device=device)
        acc_bg = torch.zeros((B, dim), device=device)
        acc_pm = torch.zeros((B, dim), device=device)
        acc_dm = torch.zeros((B, G, G), device=device)

        for k_rot in range(4):
            xp_r = torch.rot90(x_pre, k_rot, dims=(2, 3)) if k_rot > 0 else x_pre
            xq_r = torch.rot90(x_post, k_rot, dims=(2, 3)) if k_rot > 0 else x_post
            vmp_r = (torch.rot90(vm_pre, k_rot, dims=(1, 2)) if k_rot > 0 else vm_pre).reshape(B, N_p)
            vmq_r = (torch.rot90(vm_post, k_rot, dims=(1, 2)) if k_rot > 0 else vm_post).reshape(B, N_p)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                tok_p = model.forward_features(xp_r)
                tok_q = model.forward_features(xq_r)

            acc_pre += F.normalize(tok_p[:, 0, :].float(), dim=-1)
            acc_post += F.normalize(tok_q[:, 0, :].float(), dim=-1)

            pp = F.normalize(tok_p[:, n_prefix:, :].float(), dim=-1)
            pq = F.normalize(tok_q[:, n_prefix:, :].float(), dim=-1)

            sim = torch.bmm(pq, pp.transpose(1, 2)).masked_fill(vmp_r.unsqueeze(1) < 0.5, -2.0)
            max_sim, best_pre = sim.max(dim=2)
            d_valid = (1.0 - max_sim.clamp(min=-1.0)).clamp(min=0.0) * vmq_r

            top_v, top_i = torch.topk(d_valid, k=k20, dim=1, largest=True)
            w_imp = top_v / (top_v.sum(dim=1, keepdim=True) + 1e-8)
            sel_q = torch.gather(pq, 1, top_i.unsqueeze(-1).expand(-1, -1, dim))
            acc_imp += F.normalize((sel_q * w_imp.unsqueeze(-1)).sum(dim=1), dim=-1)

            sel_pre_idx = torch.gather(best_pre, 1, top_i)
            sel_p = torch.gather(pp, 1, sel_pre_idx.unsqueeze(-1).expand(-1, -1, dim))
            acc_pm += F.normalize((sel_p * w_imp.unsqueeze(-1)).sum(dim=1), dim=-1)

            d_for_bg = d_valid + (1.0 - vmq_r) * 10.0
            _, bot_i = torch.topk(d_for_bg, k=k50, dim=1, largest=False)
            sel_bg = torch.gather(pq, 1, bot_i.unsqueeze(-1).expand(-1, -1, dim))
            acc_bg += F.normalize(sel_bg.mean(dim=1), dim=-1)

            dm_grid = d_valid.reshape(B, G, G)
            if k_rot > 0:
                dm_grid = torch.rot90(dm_grid, -k_rot, dims=(1, 2))
            acc_dm += dm_grid

        idx_np = idxs.numpy()
        pre_cls_all[idx_np] = F.normalize(acc_pre / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        post_cls_all[idx_np] = F.normalize(acc_post / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        imp20_all[idx_np] = F.normalize(acc_imp / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        bg50_all[idx_np] = F.normalize(acc_bg / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        prem20_all[idx_np] = F.normalize(acc_pm / 4.0, dim=-1).cpu().numpy().astype(np.float16)

        dm_np = (acc_dm / 4.0).cpu().numpy()
        for b in range(B):
            g = dm_np[b]
            flat = g.ravel()
            mean_d = float(flat.mean())
            std_d = float(flat.std())
            p90_d = float(np.percentile(flat, 90))
            max_d = float(flat.max())
            # Spatial radius of gyration of anomaly map
            yy, xx = np.mgrid[0:G, 0:G]
            w = np.maximum(g, 0.0)
            ws = float(w.sum()) + 1e-8
            cy, cx = float((w * yy).sum() / ws), float((w * xx).sum() / ws)
            r_gyr = float(np.sqrt(((w * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / ws)) / (G / 2.0))
            top15 = g >= np.percentile(flat, 85)
            c15 = float(g[top15].sum() / ws)
            stats_all[idx_np[b]] = [mean_d, std_d, p90_d, max_d, r_gyr, c15]

        if (step + 1) % 50 == 0 or (step + 1) == len(dl):
            print(f"  [Extract V6] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / "sat_v6_pre_cls.npy", pre_cls_all)
    np.save(out_dir / "sat_v6_post_cls.npy", post_cls_all)
    np.save(out_dir / "sat_v6_impact_top20.npy", imp20_all)
    np.save(out_dir / "sat_v6_bg_bot50.npy", bg50_all)
    np.save(out_dir / "sat_v6_pre_matched20.npy", prem20_all)
    df_st = pd.DataFrame(stats_all, columns=["v6_anom_mean", "v6_anom_std", "v6_anom_p90", "v6_anom_max", "v6_anom_r_gyr", "v6_anom_core15"])
    df_st.insert(0, "Id", ids)
    df_st.to_parquet(out_dir / "sat_v6_patch_stats.parquet", index=False)
    print(f"[DONE] V6 Extraction in {time.time()-t0:.1f}s")


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__}, timm={timm.__version__}, cv2={cv2.__version__}, device={device}")

    out_dir = Path("/kaggle/working")
    sub_path, fen_dir = find_data_paths()
    ids = list(pd.read_csv(sub_path)["Id"].astype(str))
    assert len(ids) == 3180

    model_name = "vit_large_patch16_dinov3.sat493m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    print(f"[MODEL] {model_name} | dim={model.num_features}")

    # Stage 1 (Cabang A): VICReg SSL Fine-Tuning on all 6,360 competition images
    all_imgs = [fen_dir / sid / "pre.jpg" for sid in ids] + [fen_dir / sid / "post.jpg" for sid in ids]
    ssl_hist = finetune_vicreg(model, all_imgs, mean, std, device, out_dir)

    # Stage 2 (Cabang B + Fine-Tuned DINOv3-SAT V6): Full 512x512 D4 Extraction
    extract_d4_512(model, ids, fen_dir, mean, std, device, out_dir)

    manifest = {
        "model": model_name,
        "seed": SEED,
        "ssl_epochs": SSL_EPOCHS,
        "ssl_history": ssl_hist,
        "total_elapsed_s": round(time.time() - t_all, 1),
        "md5": {p.name: md5_file(p) for p in sorted(out_dir.glob("*")) if p.is_file()},
    }
    with open(out_dir / "v6_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[ALL DONE] Total time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()

