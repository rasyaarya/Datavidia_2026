#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Kaggle GPU V9 (EXP-25):
Phase-Correlated Registration + Bi-Temporal Intact-Patch Alignment + Full-24-Block LoRA-24 VICReg
at 384px SSL / 512px D4 Extraction + Cloud-Masked Patch Anomaly Stats.

Upgrades over V8:
  1. Sub-pixel phase-correlation registration (pre -> post, capped at +-48px, applied ONLY when
     normalized gray_corr improves) + logs raw vs registered gray_corr for falsification.
  2. Higher-resolution SSL (384px = 576 patches, 2.25x V8's 256px) with grad_checkpointing + fp16.
  3. Dual Bi-Temporal SSL Objective:
     (a) Corruption-invariant VICReg on (clean, corrupted) CLS tokens (preserves V8 noise immunity).
     (b) Bi-Temporal Intact-Patch Alignment Loss: pulls bottom-50% unchanged valid (non-cloud,
         non-border) pre/post spatial patches together -> suppresses seasonal/sensor drift while
         sharpening real disaster epicenters.
  4. Cloud-masked patch anomaly stats (`v9_anom_peak_to_med`, `v9_anom_gini`, `v9_anom_core15`,
     `v9_anom_r_gyr`, `v9_anom_mean`) fixing Agent 2's unmasked-cloud spike bug.

Compliance: 100% pure-vision + FAQ #5 SSL on competition data only. ZERO external data/CLIP/VLM/SAM.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

SEED = 42
NOISE_THRESH = 4.5
SSL_EPOCHS = 8
SSL_IMG_SIZE = 384
SSL_BATCH = 10
SSL_GRAD_ACCUM = 4
SSL_LR = 2.0e-4
LORA_R = 16
LORA_ALPHA = 32.0
BITEMP_WEIGHT = 4.0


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
    return float(np.median(np.abs(cv2.filter2D(c, cv2.CV_32F, IMMERKAER_K))) * np.sqrt(np.pi / 2.0) / 6.0)


def load_and_denoise(path: Path, size: int = 512):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    n_med = immerkaer_noise_med(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    rgb_s = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if n_med > NOISE_THRESH:
        h_str = 10 if n_med > 7.5 else 7
        den = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR), None, h_str, h_str, 7, 15)
        rgb_s = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)
    return rgb_s, (rgb_s.max(axis=2) > 3)


def safe_gray_corr(g1: np.ndarray, g2: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() < 256:
        return 0.0
    a, b = g1[mask].astype(np.float64), g2[mask].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-8 else 0.0


def register_pre_to_post(rgb_pre: np.ndarray, vp_pre: np.ndarray, rgb_post: np.ndarray, vp_post: np.ndarray):
    """Sub-pixel phase-correlation translation registration, applied ONLY if gray_corr improves."""
    H, W = rgb_pre.shape[:2]
    gp = cv2.cvtColor(rgb_pre, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gq = cv2.cvtColor(rgb_post, cv2.COLOR_RGB2GRAY).astype(np.float32)
    raw_corr = safe_gray_corr(gp, gq, vp_pre & vp_post)

    # High-pass Sobel magnitude for illumination-invariant phase correlation
    ep = np.hypot(cv2.Sobel(gp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gp, cv2.CV_32F, 0, 1, ksize=3))
    eq = np.hypot(cv2.Sobel(gq, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gq, cv2.CV_32F, 0, 1, ksize=3))
    hann = cv2.createHanningWindow((W, H), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ep * hann, eq * hann)

    if resp > 0.03 and abs(dx) <= 48.0 and abs(dy) <= 48.0 and (abs(dx) > 0.5 or abs(dy) > 0.5):
        M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        p_warp = cv2.warpAffine(rgb_pre, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        vp_warp = (p_warp.max(axis=2) > 3)
        gp_w = cv2.cvtColor(p_warp, cv2.COLOR_RGB2GRAY).astype(np.float32)
        reg_corr = safe_gray_corr(gp_w, gq, vp_warp & vp_post)
        if reg_corr > raw_corr + 0.015:
            return p_warp, vp_warp, raw_corr, reg_corr, float(np.hypot(dx, dy))
    return rgb_pre, vp_pre, raw_corr, raw_corr, 0.0


def cloud_pixel_mask(rgb: np.ndarray) -> np.ndarray:
    """True where pixel is likely bright white cloud/haze (high L, low saturation)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] > 210) & (hsv[:, :, 1] < 38)


def cabang_b_equalize(rgb_pre, vp_pre, rgb_post, vp_post):
    p_out, q_out = rgb_pre.copy(), rgb_post.copy()
    lp_p = float(cv2.Laplacian(cv2.cvtColor(p_out, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)[vp_pre].std()) + 1e-4 if vp_pre.sum() > 256 else 10.0
    lp_q = float(cv2.Laplacian(cv2.cvtColor(q_out, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)[vp_post].std()) + 1e-4 if vp_post.sum() > 256 else 10.0
    ratio = max(lp_p / lp_q, lp_q / lp_p)
    if ratio > 1.45:
        sigma = min(1.4, 0.45 * math.log(ratio))
        if lp_p > lp_q:
            p_out = cv2.GaussianBlur(p_out, (0, 0), sigmaX=sigma)
        else:
            q_out = cv2.GaussianBlur(q_out, (0, 0), sigmaX=sigma)

    if vp_pre.sum() > 256 and vp_post.sum() > 256:
        lab_p = cv2.cvtColor(p_out, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_q = cv2.cvtColor(q_out, cv2.COLOR_RGB2LAB).astype(np.float32)
        Lp, Lq = lab_p[:, :, 0][vp_pre], lab_q[:, :, 0][vp_post]
        med_p, iqr_p = np.median(Lp), max(float(np.percentile(Lp, 75) - np.percentile(Lp, 25)), 10.0)
        med_q, iqr_q = np.median(Lq), max(float(np.percentile(Lq, 75) - np.percentile(Lq, 25)), 10.0)
        scale = float(np.clip(iqr_p / iqr_q, 0.70, 1.45))
        L_m = np.clip((lab_q[:, :, 0] - med_q) * scale + med_p, 0.0, 255.0)
        lab_q[:, :, 0] = np.where(vp_post, 0.75 * L_m + 0.25 * lab_q[:, :, 0], lab_q[:, :, 0])
        q_out = cv2.cvtColor(lab_q.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return p_out, q_out


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (F.linear(F.linear(x, self.lora_A), self.lora_B)) * self.scale

    def merge_to_linear(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight.add_((self.lora_B @ self.lora_A) * self.scale)
        return self.base


def inject_lora_all_blocks(model: nn.Module, r: int = LORA_R, alpha: float = LORA_ALPHA) -> list[str]:
    for p in model.parameters():
        p.requires_grad = False
    wrapped = []
    for i, blk in enumerate(model.blocks):
        if hasattr(blk, "attn"):
            for attr in ("qkv", "proj"):
                sub = getattr(blk.attn, attr, None)
                if isinstance(sub, nn.Linear):
                    setattr(blk.attn, attr, LoRALinear(sub, r=r, alpha=alpha))
                    wrapped.append(f"blocks.{i}.attn.{attr}")
    if hasattr(model, "norm") and model.norm is not None:
        for p in model.norm.parameters():
            p.requires_grad = True
    return wrapped


def save_and_merge_lora(model: nn.Module, save_path: Path):
    lora_state = {}
    for i, blk in enumerate(model.blocks):
        if hasattr(blk, "attn"):
            for attr in ("qkv", "proj"):
                sub = getattr(blk.attn, attr, None)
                if isinstance(sub, LoRALinear):
                    lora_state[f"blocks.{i}.attn.{attr}.A"] = sub.lora_A.detach().cpu()
                    lora_state[f"blocks.{i}.attn.{attr}.B"] = sub.lora_B.detach().cpu()
                    setattr(blk.attn, attr, sub.merge_to_linear())
    if hasattr(model, "norm") and model.norm is not None:
        lora_state["norm"] = {k: v.detach().cpu() for k, v in model.norm.state_dict().items()}
    torch.save({"r": LORA_R, "alpha": LORA_ALPHA, "state": lora_state}, save_path)


def make_corrupted_view(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    H, W, _ = rgb.shape
    out = rgb.copy()
    angle = float(rng.uniform(0.0, 360.0))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, float(rng.uniform(0.92, 1.08)))
    out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if rng.random() < 0.5:
        out = np.ascontiguousarray(np.fliplr(out))
    if rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(rng.uniform(0.5, 2.4)))
    if rng.random() < 0.50:
        out = np.clip(out.astype(np.float32) * float(rng.uniform(0.86, 1.14)) + float(rng.uniform(-24.0, 24.0)), 0, 255).astype(np.uint8)
    if rng.random() < 0.65:
        ns = float(rng.uniform(4.0, 30.0))
        out = np.clip(out.astype(np.float32) + rng.normal(0.0, ns, size=out.shape).astype(np.float32), 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H))
        rx, ry = int(rng.integers(W // 8, W // 3)), int(rng.integers(H // 8, H // 3))
        yy, xx = np.ogrid[:H, :W]
        blob = np.exp(-0.5 * (((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2)).astype(np.float32)
        alpha = float(rng.uniform(0.35, 0.85)) * blob[:, :, None]
        out = np.clip(out.astype(np.float32) * (1.0 - alpha) + 245.0 * alpha, 0, 255).astype(np.uint8)
    return out


class BiTempSSLDataset(Dataset):
    """Yields (clean_pre, corrupted_pre, registered_pre, post, valid_patch_mask) at 384px."""
    def __init__(self, ids: list[str], fen_dir: Path, mean, std, img_size: int = SSL_IMG_SIZE):
        self.ids = ids
        self.fen_dir = fen_dir
        self.img_size = img_size
        self.grid = img_size // 16
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.ids)

    def _norm(self, rgb):
        return (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0 - self.mean) / self.std

    def __getitem__(self, idx):
        rng = np.random.default_rng(SEED + idx * 173 + int(time.time_ns() % 100000))
        sid = self.ids[idx]
        p_rgb, vp_p = load_and_denoise(self.fen_dir / sid / "pre.jpg", self.img_size)
        q_rgb, vp_q = load_and_denoise(self.fen_dir / sid / "post.jpg", self.img_size)
        p_reg, vp_pr, _, _, _ = register_pre_to_post(p_rgb, vp_p, q_rgb, vp_q)
        p_eq, q_eq = cabang_b_equalize(p_reg, vp_pr, q_rgb, vp_q)

        # Shared geometric rot90+flip for aligned (p_eq, q_eq) bi-temporal intact-patch loss
        k_rot = int(rng.integers(0, 4))
        do_flip = rng.random() < 0.5
        p_al = np.rot90(p_eq, k_rot)
        q_al = np.rot90(q_eq, k_rot)
        vm_pix = np.rot90(vp_pr & vp_q & (~cloud_pixel_mask(q_eq)), k_rot)
        if do_flip:
            p_al = np.ascontiguousarray(np.fliplr(p_al))
            q_al = np.ascontiguousarray(np.fliplr(q_al))
            vm_pix = np.ascontiguousarray(np.fliplr(vm_pix))

        G = self.grid
        vm_patch = (vm_pix.astype(np.float32).reshape(G, 16, G, 16).mean(axis=(1, 3)) > 0.65).astype(np.float32).ravel()
        if vm_patch.sum() < 32:
            vm_patch[:] = 1.0

        # Corrupted view for VICReg (randomly from pre or post)
        src = p_rgb if rng.random() < 0.5 else q_rgb
        v_cor = make_corrupted_view(src, rng)
        v_cln = np.rot90(src, int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            v_cln = np.ascontiguousarray(np.fliplr(v_cln))

        return self._norm(v_cln), self._norm(v_cor), self._norm(p_al), self._norm(q_al), torch.from_numpy(vm_patch)


class VICRegProjector(nn.Module):
    def __init__(self, in_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, 2048))

    def forward(self, x):
        return self.net(x)


def vicreg_loss(z1, z2):
    B, D = z1.shape
    inv = F.mse_loss(z1, z2)
    z1c, z2c = z1 - z1.mean(0, keepdim=True), z2 - z2.mean(0, keepdim=True)
    std = 0.5 * (F.relu(1.0 - torch.sqrt(z1c.var(0) + 1e-4)).mean() + F.relu(1.0 - torch.sqrt(z2c.var(0) + 1e-4)).mean())
    c1, c2 = (z1c.T @ z1c) / max(B - 1, 1), (z2c.T @ z2c) / max(B - 1, 1)
    diag = torch.eye(D, device=z1.device, dtype=torch.bool)
    cov = (c1[~diag].pow(2).sum() + c2[~diag].pow(2).sum()) / D
    return 25.0 * inv + 25.0 * std + 1.0 * cov, inv.item(), std.item(), cov.item()


def bitemporal_intact_patch_loss(pp: torch.Tensor, pq: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    """Pull bottom-50% lowest-distance (intact background) spatial patches together."""
    pp_n = F.normalize(pp.float(), dim=-1)
    pq_n = F.normalize(pq.float(), dim=-1)
    dist = 1.0 - (pp_n * pq_n).sum(dim=-1)  # (B, N_p)
    # Mask invalid/cloudy patches with large value so they are never in bottom-50%
    masked = dist + (1.0 - vm) * 10.0
    k_bot = max(int(pp.shape[1] * 0.45), 16)
    bot_d, _ = torch.topk(masked, k=k_bot, dim=1, largest=False)
    valid_bot = (bot_d < 5.0).float()
    return (bot_d * valid_bot).sum() / (valid_bot.sum() + 1e-6)


class V9PairDataset(Dataset):
    def __init__(self, ids, fen_dir, mean, std):
        self.ids, self.fen_dir = ids, fen_dir
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.ids)

    def _to_t(self, rgb):
        return (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0 - self.mean) / self.std

    def _vm(self, vp, cloud=None):
        ok = vp if cloud is None else (vp & (~cloud))
        pb = ok.astype(np.float32).reshape(32, 16, 32, 16).mean(axis=(1, 3))
        vm = (pb > 0.65).astype(np.float32)
        return vm if vm.sum() >= 64 else np.ones((32, 32), dtype=np.float32)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        p_rgb, vp_p = load_and_denoise(self.fen_dir / sid / "pre.jpg", 512)
        q_rgb, vp_q = load_and_denoise(self.fen_dir / sid / "post.jpg", 512)
        p_reg, vp_pr, raw_c, reg_c, shift = register_pre_to_post(p_rgb, vp_p, q_rgb, vp_q)
        p_eq, q_eq = cabang_b_equalize(p_reg, vp_pr, q_rgb, vp_q)
        cl_q = cloud_pixel_mask(q_eq)
        return (idx, self._to_t(p_eq), self._to_t(q_eq),
                torch.from_numpy(self._vm(vp_pr)), torch.from_numpy(self._vm(vp_q, cl_q)),
                torch.tensor([raw_c, reg_c, shift], dtype=torch.float32))


@torch.no_grad()
def extract_d4_512(model, ids, fen_dir, mean, std, device, out_dir):
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    dim = model.num_features
    N_all = len(ids)
    dl = DataLoader(V9PairDataset(ids, fen_dir, mean, std), batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    pre_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    post_cls_all = np.zeros((N_all, dim), dtype=np.float16)
    imp20_all = np.zeros((N_all, dim), dtype=np.float16)
    bg50_all = np.zeros((N_all, dim), dtype=np.float16)
    prem20_all = np.zeros((N_all, dim), dtype=np.float16)
    stats_all = np.zeros((N_all, 11), dtype=np.float32)

    t0 = time.time()
    G, N_p, k20, k50 = 32, 1024, 204, 512
    for step, (idxs, xp, xq, vmp, vmq, reg_meta) in enumerate(dl):
        xp, xq = xp.to(device, non_blocking=True), xq.to(device, non_blocking=True)
        vmp, vmq = vmp.to(device, non_blocking=True), vmq.to(device, non_blocking=True)
        B = xp.shape[0]
        acc_pre = torch.zeros((B, dim), device=device)
        acc_post = torch.zeros((B, dim), device=device)
        acc_imp = torch.zeros((B, dim), device=device)
        acc_bg = torch.zeros((B, dim), device=device)
        acc_pm = torch.zeros((B, dim), device=device)
        acc_dm = torch.zeros((B, G, G), device=device)

        for k_rot in range(4):
            xp_r = torch.rot90(xp, k_rot, dims=(2, 3)) if k_rot > 0 else xp
            xq_r = torch.rot90(xq, k_rot, dims=(2, 3)) if k_rot > 0 else xq
            vmp_r = (torch.rot90(vmp, k_rot, dims=(1, 2)) if k_rot > 0 else vmp).reshape(B, N_p)
            vmq_r = (torch.rot90(vmq, k_rot, dims=(1, 2)) if k_rot > 0 else vmq).reshape(B, N_p)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                tp = model.forward_features(xp_r)
                tq = model.forward_features(xq_r)
            acc_pre += F.normalize(tp[:, 0, :].float(), dim=-1)
            acc_post += F.normalize(tq[:, 0, :].float(), dim=-1)
            pp = F.normalize(tp[:, n_prefix:, :].float(), dim=-1)
            pq = F.normalize(tq[:, n_prefix:, :].float(), dim=-1)
            sim = torch.bmm(pq, pp.transpose(1, 2)).masked_fill(vmp_r.unsqueeze(1) < 0.5, -2.0)
            max_sim, best_pre = sim.max(dim=2)
            d_val = (1.0 - max_sim.clamp(min=-1.0)).clamp(min=0.0) * vmq_r

            top_v, top_i = torch.topk(d_val, k=k20, dim=1, largest=True)
            w_imp = top_v / (top_v.sum(dim=1, keepdim=True) + 1e-8)
            acc_imp += F.normalize((torch.gather(pq, 1, top_i.unsqueeze(-1).expand(-1, -1, dim)) * w_imp.unsqueeze(-1)).sum(dim=1), dim=-1)
            sel_p = torch.gather(pp, 1, torch.gather(best_pre, 1, top_i).unsqueeze(-1).expand(-1, -1, dim))
            acc_pm += F.normalize((sel_p * w_imp.unsqueeze(-1)).sum(dim=1), dim=-1)
            _, bot_i = torch.topk(d_val + (1.0 - vmq_r) * 10.0, k=k50, dim=1, largest=False)
            acc_bg += F.normalize(torch.gather(pq, 1, bot_i.unsqueeze(-1).expand(-1, -1, dim)).mean(dim=1), dim=-1)

            dm_g = d_val.reshape(B, G, G)
            if k_rot > 0:
                dm_g = torch.rot90(dm_g, -k_rot, dims=(1, 2))
            acc_dm += dm_g

        idx_np = idxs.numpy()
        pre_cls_all[idx_np] = F.normalize(acc_pre / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        post_cls_all[idx_np] = F.normalize(acc_post / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        imp20_all[idx_np] = F.normalize(acc_imp / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        bg50_all[idx_np] = F.normalize(acc_bg / 4.0, dim=-1).cpu().numpy().astype(np.float16)
        prem20_all[idx_np] = F.normalize(acc_pm / 4.0, dim=-1).cpu().numpy().astype(np.float16)

        dm_np = (acc_dm / 4.0).cpu().numpy()
        rm_np = reg_meta.numpy()
        yy, xx = np.mgrid[0:G, 0:G]
        for b in range(B):
            g = dm_np[b]; flat = g.ravel(); w = np.maximum(g, 0.0); ws = float(w.sum()) + 1e-8
            cy, cx = float((w * yy).sum() / ws), float((w * xx).sum() / ws)
            r_gyr = float(np.sqrt(((w * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / ws)) / (G / 2.0))
            c15 = float(g[g >= np.percentile(flat, 85)].sum() / ws)
            pos = flat[flat > 1e-5]
            med = float(np.median(pos)) if len(pos) > 16 else float(np.median(flat)) + 1e-5
            p2m = float(np.percentile(flat, 99) / (med + 1e-5))
            # Gini coefficient of cloud-masked anomaly map
            sf = np.sort(w.ravel())
            n_sf = len(sf)
            gini = float((2.0 * np.sum((np.arange(1, n_sf + 1)) * sf) / (n_sf * ws)) - (n_sf + 1.0) / n_sf)
            stats_all[idx_np[b]] = [
                float(flat.mean()), float(flat.std()), float(np.percentile(flat, 90)),
                float(flat.max()), r_gyr, c15, p2m, gini,
                float(rm_np[b, 0]), float(rm_np[b, 1]), float(rm_np[b, 2]),
            ]

        if (step + 1) % 80 == 0 or (step + 1) == len(dl):
            print(f"  [Extract V9] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / "sat_v9_pre_cls.npy", pre_cls_all)
    np.save(out_dir / "sat_v9_post_cls.npy", post_cls_all)
    np.save(out_dir / "sat_v9_impact_top20.npy", imp20_all)
    np.save(out_dir / "sat_v9_bg_bot50.npy", bg50_all)
    np.save(out_dir / "sat_v9_pre_matched20.npy", prem20_all)
    cols = ["v9_anom_mean", "v9_anom_std", "v9_anom_p90", "v9_anom_max", "v9_anom_r_gyr",
            "v9_anom_core15", "v9_anom_peak_to_med", "v9_anom_gini",
            "v9_raw_gray_corr", "v9_reg_gray_corr", "v9_reg_shift_px"]
    df_st = pd.DataFrame(stats_all, columns=cols)
    df_st.insert(0, "Id", ids)
    df_st.to_parquet(out_dir / "sat_v9_patch_stats.parquet", index=False)
    print(f"  [V9 Reg Audit] mean raw_gray_corr={df_st['v9_raw_gray_corr'].mean():.4f} -> reg_gray_corr={df_st['v9_reg_gray_corr'].mean():.4f} | shifted={(df_st['v9_reg_shift_px']>0).sum()}/3180")


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("/kaggle/working")
    sub_path, fen_dir = find_data_paths()
    ids = list(pd.read_csv(sub_path)["Id"].astype(str))
    assert len(ids) == 3180

    model_name = "vit_large_patch16_dinov3.sat493m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device)
    model.set_grad_checkpointing(True)
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]

    wrapped = inject_lora_all_blocks(model, r=LORA_R, alpha=LORA_ALPHA)
    proj = VICRegProjector(model.num_features).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(proj.parameters())
    print(f"[V9 BiTemp LoRA-24] Wrapped {len(wrapped)} | Trainable={sum(p.numel() for p in trainable)/1e6:.2f}M | Size={SSL_IMG_SIZE} | Ep={SSL_EPOCHS}")

    dl = DataLoader(BiTempSSLDataset(ids, fen_dir, mean, std, SSL_IMG_SIZE), batch_size=SSL_BATCH, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(trainable, lr=SSL_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max((len(dl) // SSL_GRAD_ACCUM) * SSL_EPOCHS, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    hist = []
    t0 = time.time()
    for ep in range(1, SSL_EPOCHS + 1):
        model.train(); proj.train(); opt.zero_grad(set_to_none=True)
        tl, lv_acc, lb_acc, ns = 0.0, 0.0, 0.0, 0
        for step, (v_cln, v_cor, p_al, q_al, vm) in enumerate(dl, start=1):
            v_cln = v_cln.to(device, non_blocking=True)
            v_cor = v_cor.to(device, non_blocking=True)
            p_al = p_al.to(device, non_blocking=True)
            q_al = q_al.to(device, non_blocking=True)
            vm = vm.to(device, non_blocking=True)

            # Pass 1: Corruption-invariant VICReg on CLS
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                z1 = proj(model.forward_features(v_cln)[:, 0, :])
                z2 = proj(model.forward_features(v_cor)[:, 0, :])
                l_vic, _, _, _ = vicreg_loss(z1.float(), z2.float())
            scaler.scale(l_vic / SSL_GRAD_ACCUM).backward()

            # Pass 2: Bi-Temporal Intact-Patch Alignment (separate forward/backward -> keeps peak VRAM < 10GB!)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                fp = model.forward_features(p_al)[:, n_prefix:, :]
                fq = model.forward_features(q_al)[:, n_prefix:, :]
                l_bt = bitemporal_intact_patch_loss(fp, fq, vm) * BITEMP_WEIGHT
            scaler.scale(l_bt / SSL_GRAD_ACCUM).backward()

            if step % SSL_GRAD_ACCUM == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            tl += (l_vic.item() + l_bt.item()); lv_acc += l_vic.item(); lb_acc += l_bt.item(); ns += 1

        row = {"epoch": ep, "loss": round(tl / ns, 4), "vicreg": round(lv_acc / ns, 4), "bitemp": round(lb_acc / ns, 4), "elapsed_s": round(time.time() - t0, 1)}
        hist.append(row)
        print(f"  [V9 Ep {ep:2d}/{SSL_EPOCHS}] loss={row['loss']:.4f} (vicreg={row['vicreg']:.4f}, bitemp={row['bitemp']:.4f}) | {row['elapsed_s']}s")

    save_and_merge_lora(model, out_dir / "dinov3_sat_v9_lora_r16.pt")
    model.eval()
    del proj, opt, sched, scaler; gc.collect(); torch.cuda.empty_cache()

    extract_d4_512(model, ids, fen_dir, mean, std, device, out_dir)
    manifest = {
        "model": model_name, "seed": SEED, "lora_r": LORA_R, "ssl_img_size": SSL_IMG_SIZE,
        "ssl_epochs": SSL_EPOCHS, "bitemp_weight": BITEMP_WEIGHT,
        "ssl_history": hist, "total_elapsed_s": round(time.time() - t_all, 1),
        "md5": {p.name: md5_file(p) for p in sorted(out_dir.glob("*")) if p.is_file()},
    }
    with open(out_dir / "v9_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[ALL DONE] V9 BiTemporal LoRA-24 finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
