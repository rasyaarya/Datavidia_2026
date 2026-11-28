#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Kaggle GPU V7 (EXP-19: Cabang C — 32x32 Spatial Topology + SwAV/Sinkhorn Online Clustering):
  1. Loads our fine-tuned V6 DINOv3-SAT weights (`dinov3_sat_v6_last2blocks.pt`) + V6 embeddings from kernel_sources.
  2. Extracts full 5-channel 32x32 spatial change-topology maps for all 3,180 pairs using Cabang B restored images:
       ch0: DINOv3-SAT V6 Patch-OT anomaly map (32x32)
       ch1: Local inside-vs-outside burn/char map on post (32x32)
       ch2: Local inside-vs-outside volcanic ash map on post (32x32)
       ch3: Local inside-vs-outside water/flood map on post (32x32)
       ch4: Local inside-vs-outside vegetation (ExG) drop map on post (32x32)
  3. Trains a D4-rotation-invariant 2D Spatial Topology CNN + V6 Change Fusion Encoder with
     SwAV / Sinkhorn-Knopp Online Balanced Clustering (K=6 and K=12) on GPU (~5 min).
  4. Saves `v7_spatial_maps_5x32x32.npy`, `v7_spatial_topo_emb.npy`, `v7_swav_probs_k6.npy`,
     `v7_swav_probs_k12.npy`, `v7_spatial_swav_model.pt`, and `v7_manifest.json`.

Compliance: 100% pure-vision + FAQ #5 SSL on competition data only. ZERO external data/CLIP/VLM/SAM.
SEED = 42 deterministic.
"""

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
SWAV_EPOCHS = 60
SWAV_BATCH = 64
SWAV_LR = 1e-3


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


def find_paths() -> tuple[Path, Path, Path]:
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
    v6_pt = list(base.rglob("dinov3_sat_v6_last2blocks.pt"))[0]
    return sub_path, fen_dir, v6_pt.parent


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
    vp = rgb_s.max(axis=2) > 3
    return rgb_s, vp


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


def compute_4ch_physics_32x32(rgb512: np.ndarray, vp512: np.ndarray) -> np.ndarray:
    """Same-image centered 4-channel physical material map at 32x32: [char, ash, water, exg]."""
    arr = rgb512.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = (arr.max(axis=2) - arr.min(axis=2)) / (arr.max(axis=2) + 1e-5)

    # Material indices (masked by valid pixels, centered by image median to remove global tint!)
    m_char = (1.0 - lum) * (1.0 - 0.5 * sat)          # dark low-sat burn scar
    m_ash = lum * (1.0 - sat) * (lum < 0.85)          # mid-bright low-sat gray ash (excluding pure white cloud)
    m_water = (b - r) * (1.0 - lum * 0.5)             # blue-dominant dark water
    m_exg = 2.0 * g - r - b                           # excess green vegetation

    out = np.zeros((4, 32, 32), dtype=np.float32)
    vp_f = vp512.astype(np.float32)
    for c_i, m in enumerate([m_char, m_ash, m_water, m_exg]):
        med = float(np.median(m[vp512])) if vp512.sum() > 64 else float(np.median(m))
        mc = (m - med) * vp_f
        grid = mc.reshape(32, 16, 32, 16).mean(axis=(1, 3))
        out[c_i] = grid
    return out


class SpatialPairDataset(Dataset):
    def __init__(self, ids: list[str], fen_dir: Path, mean, std):
        self.ids = ids
        self.fen_dir = fen_dir
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.ids)

    def _to_t(self, rgb):
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def _vm(self, vp):
        pb = (~vp).astype(np.float32).reshape(32, 16, 32, 16).mean(axis=(1, 3))
        vm = (pb < 0.35).astype(np.float32)
        return vm if vm.sum() >= 64 else np.ones((32, 32), dtype=np.float32)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        p_rgb, vp_p = load_and_denoise(self.fen_dir / sid / "pre.jpg", 512)
        q_rgb, vp_q = load_and_denoise(self.fen_dir / sid / "post.jpg", 512)
        p_eq, q_eq = cabang_b_equalize(p_rgb, vp_p, q_rgb, vp_q)
        phys_4ch = compute_4ch_physics_32x32(q_eq, vp_q)
        return idx, self._to_t(p_eq), self._to_t(q_eq), torch.from_numpy(self._vm(vp_p)), torch.from_numpy(self._vm(vp_q)), torch.from_numpy(phys_4ch)


@torch.no_grad()
def extract_spatial_maps(model, ids, fen_dir, mean, std, device):
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    ds = SpatialPairDataset(ids, fen_dir, mean, std)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    maps = np.zeros((len(ids), 5, 32, 32), dtype=np.float16)
    t0 = time.time()
    for step, (idxs, xp, xq, vmp, vmq, phys4) in enumerate(dl):
        xp, xq = xp.to(device, non_blocking=True), xq.to(device, non_blocking=True)
        vmp, vmq = vmp.to(device, non_blocking=True), vmq.to(device, non_blocking=True)
        B = xp.shape[0]
        acc_dm = torch.zeros((B, 32, 32), device=device)

        # 2-rotation average (0 & 90 deg) for crisp speed (~10 min on T4)
        for k_rot in [0, 1]:
            xp_r = torch.rot90(xp, k_rot, dims=(2, 3)) if k_rot > 0 else xp
            xq_r = torch.rot90(xq, k_rot, dims=(2, 3)) if k_rot > 0 else xq
            vmp_r = (torch.rot90(vmp, k_rot, dims=(1, 2)) if k_rot > 0 else vmp).reshape(B, 1024)
            vmq_r = (torch.rot90(vmq, k_rot, dims=(1, 2)) if k_rot > 0 else vmq).reshape(B, 1024)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                tp = model.forward_features(xp_r)
                tq = model.forward_features(xq_r)
            pp = F.normalize(tp[:, n_prefix:, :].float(), dim=-1)
            pq = F.normalize(tq[:, n_prefix:, :].float(), dim=-1)
            sim = torch.bmm(pq, pp.transpose(1, 2)).masked_fill(vmp_r.unsqueeze(1) < 0.5, -2.0)
            d_val = (1.0 - sim.max(dim=2).values.clamp(min=-1.0)).clamp(min=0.0) * vmq_r
            dm = d_val.reshape(B, 32, 32)
            if k_rot > 0:
                dm = torch.rot90(dm, -k_rot, dims=(1, 2))
            acc_dm += dm / 2.0

        idx_np = idxs.numpy()
        dm_np = acc_dm.cpu().numpy()
        p4_np = phys4.numpy()
        maps[idx_np, 0] = dm_np.astype(np.float16)
        maps[idx_np, 1:5] = p4_np.astype(np.float16)
        if (step + 1) % 80 == 0 or (step + 1) == len(dl):
            print(f"  [SpatialMaps] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")
    return maps


# ===================== SWAV / SINKHORN SPATIAL TOPOLOGY ENCODER =====================

class SpatialTopologySwAV(nn.Module):
    def __init__(self, v6_dim: int = 1024, emb_dim: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),     # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(),  # 8x8
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
        )
        self.topo_proj = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128),
        )
        self.v6_proj = nn.Sequential(
            nn.Linear(v6_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128),
        )
        self.head_k6 = nn.Linear(emb_dim, 6, bias=False)
        self.head_k12 = nn.Linear(emb_dim, 12, bias=False)

    def encode(self, sp_map: torch.Tensor, v6_vec: torch.Tensor) -> torch.Tensor:
        h = self.cnn(sp_map)
        h_avg = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        z_topo = F.normalize(self.topo_proj(torch.cat([h_avg, h_max], dim=1)), dim=-1)
        z_v6 = F.normalize(self.v6_proj(v6_vec), dim=-1)
        return F.normalize(torch.cat([z_topo, z_v6], dim=1), dim=-1)

    def forward(self, sp_map, v6_vec):
        z = self.encode(sp_map, v6_vec)
        w6 = F.normalize(self.head_k6.weight, dim=-1)
        w12 = F.normalize(self.head_k12.weight, dim=-1)
        return z, F.linear(z, w6), F.linear(z, w12)


@torch.no_grad()
def sinkhorn_knopp_gpu(scores: torch.Tensor, eps: float = 0.05, n_iters: int = 5) -> torch.Tensor:
    Q = torch.exp((scores - scores.max(dim=1, keepdim=True).values) / eps).T  # (K, B)
    Q /= Q.sum()
    K, B = Q.shape
    for _ in range(n_iters):
        Q /= (Q.sum(dim=1, keepdim=True) + 1e-8)
        Q /= K
        Q /= (Q.sum(dim=0, keepdim=True) + 1e-8)
        Q /= B
    Q *= B
    return Q.T  # (B, K)


def augment_spatial_map(m: torch.Tensor) -> torch.Tensor:
    """D4 rotation/flip + mild spatial dropout/noise for rotation-invariant SwAV topology learning."""
    k = random.randint(0, 3)
    out = torch.rot90(m, k, dims=(2, 3)) if k > 0 else m.clone()
    if random.random() < 0.5:
        out = torch.flip(out, dims=(3,))
    if random.random() < 0.5:
        out = out + 0.03 * torch.randn_like(out)
    return out


def train_swav(maps_np: np.ndarray, v6_chg_np: np.ndarray, device: torch.device, out_dir: Path):
    # Standardize each channel globally
    m_f = maps_np.astype(np.float32)
    ch_mean = m_f.mean(axis=(0, 2, 3), keepdims=True)
    ch_std = m_f.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    m_norm = (m_f - ch_mean) / ch_std

    X_m = torch.from_numpy(m_norm).float()
    X_v = torch.from_numpy(v6_chg_np.astype(np.float32))
    X_v = F.normalize(X_v, dim=-1)

    model = SpatialTopologySwAV(v6_dim=X_v.shape[1], emb_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=SWAV_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SWAV_EPOCHS, eta_min=1e-5)

    N = len(X_m)
    hist = []
    t0 = time.time()
    for ep in range(1, SWAV_EPOCHS + 1):
        model.train()
        perm = torch.randperm(N)
        tot_loss, nb = 0.0, 0
        for i in range(0, N - SWAV_BATCH + 1, SWAV_BATCH):
            idx = perm[i:i + SWAV_BATCH]
            m1 = X_m[idx].to(device)
            v1 = X_v[idx].to(device)
            m2 = augment_spatial_map(m1)
            v2 = F.normalize(v1 + 0.05 * torch.randn_like(v1), dim=-1)

            z1, s6_1, s12_1 = model(m1, v1)
            z2, s6_2, s12_2 = model(m2, v2)

            q6_1 = sinkhorn_knopp_gpu(s6_1.detach(), eps=0.05)
            q6_2 = sinkhorn_knopp_gpu(s6_2.detach(), eps=0.05)
            q12_1 = sinkhorn_knopp_gpu(s12_1.detach(), eps=0.05)
            q12_2 = sinkhorn_knopp_gpu(s12_2.detach(), eps=0.05)

            temp = 0.10
            l6 = -0.5 * ((q6_2 * F.log_softmax(s6_1 / temp, dim=1)).sum(dim=1).mean() +
                         (q6_1 * F.log_softmax(s6_2 / temp, dim=1)).sum(dim=1).mean())
            l12 = -0.5 * ((q12_2 * F.log_softmax(s12_1 / temp, dim=1)).sum(dim=1).mean() +
                          (q12_1 * F.log_softmax(s12_2 / temp, dim=1)).sum(dim=1).mean())
            loss = l6 + 0.5 * l12

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item()
            nb += 1
        sched.step()
        if ep % 10 == 0 or ep == 1:
            row = {"epoch": ep, "swav_loss": round(tot_loss / nb, 4), "elapsed_s": round(time.time() - t0, 1)}
            hist.append(row)
            print(f"  [SwAV Ep {ep:2d}/{SWAV_EPOCHS}] loss={row['swav_loss']:.4f} ({row['elapsed_s']}s)")

    # Exact D4 4-rotation inference pooling for final embeddings & SwAV probabilities
    model.eval()
    emb_all = np.zeros((N, 256), dtype=np.float32)
    p6_all = np.zeros((N, 6), dtype=np.float32)
    p12_all = np.zeros((N, 12), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, 128):
            mb = X_m[i:i + 128].to(device)
            vb = X_v[i:i + 128].to(device)
            ez, es6, es12 = 0.0, 0.0, 0.0
            for k_rot in range(4):
                mr = torch.rot90(mb, k_rot, dims=(2, 3)) if k_rot > 0 else mb
                z, s6, s12 = model(mr, vb)
                ez = ez + z / 4.0
                es6 = es6 + F.softmax(s6 / 0.10, dim=1) / 4.0
                es12 = es12 + F.softmax(s12 / 0.10, dim=1) / 4.0
            emb_all[i:i + 128] = F.normalize(ez, dim=-1).cpu().numpy()
            p6_all[i:i + 128] = es6.cpu().numpy()
            p12_all[i:i + 128] = es12.cpu().numpy()

    torch.save({
        "state_dict": model.state_dict(),
        "ch_mean": ch_mean,
        "ch_std": ch_std,
    }, out_dir / "v7_spatial_swav_model.pt")
    return emb_all, p6_all, p12_all, hist


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__}, timm={timm.__version__}, device={device}")

    out_dir = Path("/kaggle/working")
    sub_path, fen_dir, v6_dir = find_paths()
    ids = list(pd.read_csv(sub_path)["Id"].astype(str))
    assert len(ids) == 3180
    print(f"[PATHS] v6_dir={v6_dir}")

    # Load fine-tuned DINOv3-SAT V6
    model_name = "vit_large_patch16_dinov3.sat493m"
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device)
    delta = torch.load(v6_dir / "dinov3_sat_v6_last2blocks.pt", map_location=device, weights_only=True)
    model.blocks[-2:].load_state_dict(delta["blocks_last2"])
    if delta.get("norm"):
        model.norm.load_state_dict(delta["norm"])
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]

    # Stage 1: Extract 5x32x32 spatial topology maps
    maps = extract_spatial_maps(model, ids, fen_dir, mean, std, device)
    np.save(out_dir / "v7_spatial_maps_5x32x32.npy", maps)
    del model
    torch.cuda.empty_cache()

    # Stage 2: Load V6 pure-change vector & train D4-invariant Spatial Topology SwAV
    v6_imp = np.load(v6_dir / "sat_v6_impact_top20.npy").astype(np.float32)
    v6_pm = np.load(v6_dir / "sat_v6_pre_matched20.npy").astype(np.float32)
    v6_chg = v6_imp - v6_pm

    emb, p6, p12, swav_hist = train_swav(maps, v6_chg, device, out_dir)
    np.save(out_dir / "v7_spatial_topo_emb.npy", emb)
    np.save(out_dir / "v7_swav_probs_k6.npy", p6)
    np.save(out_dir / "v7_swav_probs_k12.npy", p12)

    manifest = {
        "seed": SEED,
        "swav_history": swav_hist,
        "k6_counts": np.bincount(p6.argmax(1), minlength=6).tolist(),
        "k12_counts": np.bincount(p12.argmax(1), minlength=12).tolist(),
        "total_elapsed_s": round(time.time() - t_all, 1),
        "md5": {p.name: md5_file(p) for p in sorted(out_dir.glob("*")) if p.is_file()},
    }
    with open(out_dir / "v7_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[ALL DONE] Cabang C V7 finished in {time.time() - t_all:.1f}s | K6={manifest['k6_counts']}")


if __name__ == "__main__":
    main()
