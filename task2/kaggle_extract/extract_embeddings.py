#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Pure-Vision Foundation Model Feature Extraction (Kaggle GPU).
100% COMPLIANT:
  - Pure-Vision pretrained models ONLY (NO VLM, NO LLM, NO CLIP, NO SAM, NO text prompts).
  - ZERO external labeled disaster data.
  - Deterministic SEED = 42, per-backbone checkpointing, SHA256/MD5 manifest.

Backbones extracted:
  1. vit_large_patch14_dinov2.lvd142m (Meta DINOv2-Large, SSL pure-vision)
     -> Global [CLS] + mean-patch (1024-d) + Alignment-Invariant 28x28 Patch-OT Dissimilarity & Radiality features!
  2. convnext_large.fb_in22k_ft_in1k_384 (Meta ConvNeXt-Large, pure-vision IN22k->1k)
     -> Global pooled (1536-d) + Stage-3 mid-level texture pooled (768-d)
  3. swin_large_patch4_window12_384.ms_in22k_ft_in1k (Microsoft Swin-Large, pure-vision IN22k->1k)
     -> Global pooled (1536-d)

Also extracts 90-degree rotated + flipped TTA embeddings on a deterministic 300-sample subset
for local Invariance Stability (Stab-ARI) auditing.
"""

import os
import gc
import sys
import json
import time
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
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
    subs = list(base.rglob("sample_submission.csv"))
    if not subs:
        raise FileNotFoundError(f"sample_submission.csv not found under {base}")
    sub_path = subs[0]
    root = sub_path.parent
    fen_dir = None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() in ("fenomena", "phenomena"):
            fen_dir = p
            break
    if fen_dir is None:
        pres = list(root.rglob("pre.jpg"))
        fen_dir = pres[0].parent.parent
    return sub_path, fen_dir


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
            # 90-degree rotation + horizontal flip for invariance stability audit
            pre = pre.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
            post = post.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
        return idx, self.tf(pre), self.tf(post)


def compute_patch_ot_features(pre_patches: torch.Tensor, post_patches: torch.Tensor) -> np.ndarray:
    """
    Alignment-Invariant Patch-to-Patch Nearest-Neighbor Dissimilarity Map.
    pre_patches, post_patches: (B, N, D) L2-normalized patch tokens, N = G*G (e.g. 28*28 = 784).
    For each post patch j, d_j = 1 - max_i cos(post_j, pre_i).
    Returns (B, 14) spatial anomaly, concentration, & radiality features!
    """
    B, N, D = post_patches.shape
    G = int(round(N ** 0.5))
    assert G * G == N, f"Expected square patch grid, got N={N}"

    # Similarity matrix: (B, N_post, N_pre)
    sim = torch.bmm(post_patches, pre_patches.transpose(1, 2))
    # Forward dissimilarity: each post patch's distance to its closest match anywhere in pre
    d_post = (1.0 - sim.max(dim=2).values).clamp(min=0.0)  # (B, N)
    # Backward dissimilarity: each pre patch's distance to its closest match anywhere in post
    d_pre = (1.0 - sim.max(dim=1).values).clamp(min=0.0)   # (B, N)

    # Move to CPU numpy for exact geometric/radial stats
    d_post_np = d_post.float().cpu().numpy().reshape(B, G, G)
    d_pre_np = d_pre.float().cpu().numpy()

    yy, xx = np.mgrid[:G, :G]
    half_diag = np.hypot(G, G) * 0.5
    m = max(1, int(round(0.15 * G)))
    border_mask = np.zeros((G, G), dtype=bool)
    border_mask[:m, :] = True
    border_mask[-m:, :] = True
    border_mask[:, :m] = True
    border_mask[:, -m:] = True

    feats = np.zeros((B, 14), dtype=np.float32)
    for b in range(B):
        dm = d_post_np[b]
        flat = dm.ravel()
        mean_d = float(flat.mean())
        std_d = float(flat.std())
        med_d = float(np.median(flat))
        p90_d = float(np.percentile(flat, 90))
        max_d = float(flat.max())
        peak_to_med = max_d / (med_d + 1e-5)

        # Excess anomaly above median
        exc = np.maximum(dm - med_d, 0.0)
        tot_exc = float(exc.sum()) + 1e-8

        # Center of mass of excess anomaly
        cy = float((yy * exc).sum() / tot_exc)
        cx = float((xx * exc).sum() / tot_exc)
        dist_com = np.hypot(yy - cy, xx - cx)
        r_gyr = float(np.sqrt(((dist_com ** 2) * exc).sum() / tot_exc) / half_diag)

        # Peak-centered radial concentration & decay
        py, px = np.unravel_index(np.argmax(dm), dm.shape)
        dist_peak = np.hypot(yy - py, xx - px)
        core25_frac = float(exc[dist_peak <= 0.25 * G].sum() / tot_exc)
        core15_frac = float(exc[dist_peak <= 0.15 * G].sum() / tot_exc)
        radial_corr = float(np.corrcoef(dist_peak.ravel(), flat)[0, 1]) if std_d > 1e-6 else 0.0

        # Spatial entropy & Gini of excess anomaly (low entropy / high Gini = localized blast)
        p_exc = exc.ravel() / tot_exc
        entropy = float(-(p_exc * np.log(p_exc + 1e-12)).sum() / np.log(N))
        sorted_f = np.sort(flat)
        idx_arr = np.arange(1, N + 1, dtype=np.float64)
        gini = float((2.0 * (idx_arr * sorted_f).sum()) / (N * sorted_f.sum() + 1e-8) - (N + 1.0) / N)

        # Border vs interior ratio (useful for coastline/tsunami vs centered blast)
        border_ratio = float(dm[border_mask].mean() / (dm[~border_mask].mean() + 1e-5))

        # Top-10% spatial compactness (mean distance among top-10% anomaly patches)
        top_k = max(5, int(0.10 * N))
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        ty, tx = np.unravel_index(top_idx, (G, G))
        top10_spread = float(np.sqrt(np.var(ty) + np.var(tx)) / (G * 0.5))

        # Symmetric Chamfer distance (mean(d_post) + mean(d_pre)) / 2
        sym_chamfer = 0.5 * (mean_d + float(d_pre_np[b].mean()))

        feats[b] = [
            mean_d, std_d, p90_d, max_d, peak_to_med,
            r_gyr, core25_frac, core15_frac, radial_corr,
            entropy, gini, border_ratio, top10_spread, sym_chamfer,
        ]
    return feats


PATCH_OT_COLS = [
    "dino_anom_mean", "dino_anom_std", "dino_anom_p90", "dino_anom_max", "dino_anom_peak_to_med",
    "dino_anom_r_gyr", "dino_anom_core25_frac", "dino_anom_core15_frac", "dino_anom_radial_corr",
    "dino_anom_entropy", "dino_anom_gini", "dino_anom_border_ratio", "dino_anom_top10_spread",
    "dino_sym_chamfer",
]


@torch.no_grad()
def extract_dinov2(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    tag = "dinov2_vitl14"
    done_flag = out_dir / f"{tag}.done"
    if done_flag.exists():
        print(f"[SKIP] {tag} already extracted.")
        return

    t0 = time.time()
    model_name = "vit_large_patch14_dinov2.lvd142m"
    img_size = 392  # 28x28 = 784 patches, fast & high-res
    print(f"\n[START] {tag} ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]

    # Check number of prefix tokens (CLS + registers if any)
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    dim = model.num_features
    print(f"  dim={dim}, num_prefix_tokens={n_prefix}, mean={mean}, std={std}")

    ds = PairImageDataset(ids, fen_dir, img_size, mean, std, tta_mode=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    pre_cls = np.zeros((len(ids), dim), dtype=np.float16)
    post_cls = np.zeros((len(ids), dim), dtype=np.float16)
    pre_mean = np.zeros((len(ids), dim), dtype=np.float16)
    post_mean = np.zeros((len(ids), dim), dtype=np.float16)
    patch_ot = np.zeros((len(ids), len(PATCH_OT_COLS)), dtype=np.float32)

    for step, (idxs, x_pre, x_post) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            tok_pre = model.forward_features(x_pre)    # (B, n_prefix + 784, D)
            tok_post = model.forward_features(x_post)

        cls_pre = tok_pre[:, 0, :]
        cls_post = tok_post[:, 0, :]
        p_pre = tok_pre[:, n_prefix:, :]
        p_post = tok_post[:, n_prefix:, :]

        idx_np = idxs.numpy()
        pre_cls[idx_np] = cls_pre.float().cpu().numpy().astype(np.float16)
        post_cls[idx_np] = cls_post.float().cpu().numpy().astype(np.float16)
        pre_mean[idx_np] = p_pre.mean(dim=1).float().cpu().numpy().astype(np.float16)
        post_mean[idx_np] = p_post.mean(dim=1).float().cpu().numpy().astype(np.float16)

        # Alignment-invariant Patch-OT features
        p_pre_n = F.normalize(p_pre.float(), dim=-1)
        p_post_n = F.normalize(p_post.float(), dim=-1)
        patch_ot[idx_np] = compute_patch_ot_features(p_pre_n, p_post_n)

        if (step + 1) % 40 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / f"{tag}_pre_cls.npy", pre_cls)
    np.save(out_dir / f"{tag}_post_cls.npy", post_cls)
    np.save(out_dir / f"{tag}_pre_mean.npy", pre_mean)
    np.save(out_dir / f"{tag}_post_mean.npy", post_mean)
    ot_df = pd.DataFrame(patch_ot, columns=PATCH_OT_COLS)
    ot_df.insert(0, "Id", ids)
    ot_df.to_parquet(out_dir / f"{tag}_patch_ot.parquet", index=False)

    # TTA 300-sample subset for Stability ARI audit
    ds_tta = PairImageDataset(tta_ids, fen_dir, img_size, mean, std, tta_mode=True)
    dl_tta = DataLoader(ds_tta, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    tta_pre = np.zeros((len(tta_ids), dim), dtype=np.float16)
    tta_post = np.zeros((len(tta_ids), dim), dtype=np.float16)
    tta_ot = np.zeros((len(tta_ids), len(PATCH_OT_COLS)), dtype=np.float32)
    for idxs, x_pre, x_post in dl_tta:
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            tok_pre = model.forward_features(x_pre)
            tok_post = model.forward_features(x_post)
        idx_np = idxs.numpy()
        tta_pre[idx_np] = tok_pre[:, 0, :].float().cpu().numpy().astype(np.float16)
        tta_post[idx_np] = tok_post[:, 0, :].float().cpu().numpy().astype(np.float16)
        tta_ot[idx_np] = compute_patch_ot_features(
            F.normalize(tok_pre[:, n_prefix:, :].float(), dim=-1),
            F.normalize(tok_post[:, n_prefix:, :].float(), dim=-1),
        )
    np.save(out_dir / f"{tag}_tta300_pre_cls.npy", tta_pre)
    np.save(out_dir / f"{tag}_tta300_post_cls.npy", tta_post)
    pd.DataFrame(tta_ot, columns=PATCH_OT_COLS).to_parquet(out_dir / f"{tag}_tta300_patch_ot.parquet", index=False)

    done_flag.write_text("ok")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


@torch.no_grad()
def extract_convnext(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    tag = "convnext_large"
    done_flag = out_dir / f"{tag}.done"
    if done_flag.exists():
        print(f"[SKIP] {tag} already extracted.")
        return

    t0 = time.time()
    model_name = "convnext_large.fb_in22k_ft_in1k_384"
    img_size = 384
    print(f"\n[START] {tag} ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=(2, 3)).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    ch2, ch3 = model.feature_info.channels()
    print(f"  stage3_dim={ch2}, stage4_dim={ch3}")

    ds = PairImageDataset(ids, fen_dir, img_size, mean, std, tta_mode=False)
    dl = DataLoader(ds, batch_size=24, shuffle=False, num_workers=4, pin_memory=True)

    pre_s3 = np.zeros((len(ids), ch2), dtype=np.float16)
    post_s3 = np.zeros((len(ids), ch2), dtype=np.float16)
    pre_s4 = np.zeros((len(ids), ch3), dtype=np.float16)
    post_s4 = np.zeros((len(ids), ch3), dtype=np.float16)

    for step, (idxs, x_pre, x_post) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f_pre = model(x_pre)
            f_post = model(x_post)
        idx_np = idxs.numpy()
        pre_s3[idx_np] = f_pre[0].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
        post_s3[idx_np] = f_post[0].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
        pre_s4[idx_np] = f_pre[1].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
        post_s4[idx_np] = f_post[1].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
        if (step + 1) % 30 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / f"{tag}_pre_s3.npy", pre_s3)
    np.save(out_dir / f"{tag}_post_s3.npy", post_s3)
    np.save(out_dir / f"{tag}_pre_s4.npy", pre_s4)
    np.save(out_dir / f"{tag}_post_s4.npy", post_s4)

    # TTA 300-sample subset
    ds_tta = PairImageDataset(tta_ids, fen_dir, img_size, mean, std, tta_mode=True)
    dl_tta = DataLoader(ds_tta, batch_size=24, shuffle=False, num_workers=4, pin_memory=True)
    tta_pre_s4 = np.zeros((len(tta_ids), ch3), dtype=np.float16)
    tta_post_s4 = np.zeros((len(tta_ids), ch3), dtype=np.float16)
    for idxs, x_pre, x_post in dl_tta:
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f_pre = model(x_pre)
            f_post = model(x_post)
        idx_np = idxs.numpy()
        tta_pre_s4[idx_np] = f_pre[1].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
        tta_post_s4[idx_np] = f_post[1].mean(dim=(2, 3)).float().cpu().numpy().astype(np.float16)
    np.save(out_dir / f"{tag}_tta300_pre_s4.npy", tta_pre_s4)
    np.save(out_dir / f"{tag}_tta300_post_s4.npy", tta_post_s4)

    done_flag.write_text("ok")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


@torch.no_grad()
def extract_swin(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    tag = "swin_large"
    done_flag = out_dir / f"{tag}.done"
    if done_flag.exists():
        print(f"[SKIP] {tag} already extracted.")
        return

    t0 = time.time()
    model_name = "swin_large_patch4_window12_384.ms_in22k_ft_in1k"
    img_size = 384
    print(f"\n[START] {tag} ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    dim = model.num_features
    print(f"  dim={dim}")

    ds = PairImageDataset(ids, fen_dir, img_size, mean, std, tta_mode=False)
    dl = DataLoader(ds, batch_size=24, shuffle=False, num_workers=4, pin_memory=True)

    pre_emb = np.zeros((len(ids), dim), dtype=np.float16)
    post_emb = np.zeros((len(ids), dim), dtype=np.float16)

    for step, (idxs, x_pre, x_post) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            e_pre = model(x_pre)
            e_post = model(x_post)
        idx_np = idxs.numpy()
        pre_emb[idx_np] = e_pre.float().cpu().numpy().astype(np.float16)
        post_emb[idx_np] = e_post.float().cpu().numpy().astype(np.float16)
        if (step + 1) % 30 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / f"{tag}_pre.npy", pre_emb)
    np.save(out_dir / f"{tag}_post.npy", post_emb)

    # TTA 300-sample subset
    ds_tta = PairImageDataset(tta_ids, fen_dir, img_size, mean, std, tta_mode=True)
    dl_tta = DataLoader(ds_tta, batch_size=24, shuffle=False, num_workers=4, pin_memory=True)
    tta_pre = np.zeros((len(tta_ids), dim), dtype=np.float16)
    tta_post = np.zeros((len(tta_ids), dim), dtype=np.float16)
    for idxs, x_pre, x_post in dl_tta:
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            e_pre = model(x_pre)
            e_post = model(x_post)
        idx_np = idxs.numpy()
        tta_pre[idx_np] = e_pre.float().cpu().numpy().astype(np.float16)
        tta_post[idx_np] = e_post.float().cpu().numpy().astype(np.float16)
    np.save(out_dir / f"{tag}_tta300_pre.npy", tta_pre)
    np.save(out_dir / f"{tag}_tta300_post.npy", tta_post)

    done_flag.write_text("ok")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__}, timm={timm.__version__}, device={device}")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    out_dir = Path("/kaggle/working")
    sub_path, fen_dir = find_data_paths()
    sub = pd.read_csv(sub_path)
    ids = list(sub["Id"].astype(str))
    assert len(ids) == 3180, f"Expected 3180 IDs, got {len(ids)}"

    # Deterministic 300-sample subset for TTA Stability Audit
    rng = np.random.default_rng(SEED)
    tta_indices = np.sort(rng.choice(len(ids), size=300, replace=False))
    tta_ids = [ids[i] for i in tta_indices]
    np.save(out_dir / "tta300_indices.npy", tta_indices)
    pd.DataFrame({"Id": ids}).to_csv(out_dir / "ids_order.csv", index=False)

    extract_dinov2(ids, tta_ids, fen_dir, out_dir, device)
    extract_convnext(ids, tta_ids, fen_dir, out_dir, device)
    extract_swin(ids, tta_ids, fen_dir, out_dir, device)

    # Write manifest with MD5 hashes of all generated files
    files_info = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix in (".npy", ".parquet", ".csv"):
            files_info[p.name] = {
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
                "md5": md5_file(p),
            }
    manifest = {
        "seed": SEED,
        "n_samples": len(ids),
        "n_tta": len(tta_ids),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "models": [
            {"tag": "dinov2_vitl14", "timm_id": "vit_large_patch14_dinov2.lvd142m", "type": "Pure-Vision SSL ViT (No Prompt/No Labels)", "img_size": 392},
            {"tag": "convnext_large", "timm_id": "convnext_large.fb_in22k_ft_in1k_384", "type": "Pure-Vision CNN IN22k->1k (No Prompt/No CLIP)", "img_size": 384},
            {"tag": "swin_large", "timm_id": "swin_large_patch4_window12_384.ms_in22k_ft_in1k", "type": "Pure-Vision Hierarchical ViT IN22k->1k (No Prompt/No CLIP)", "img_size": 384},
        ],
        "total_seconds": round(time.time() - t_all, 1),
        "files": files_info,
    }
    with open(out_dir / "extraction_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[ALL DONE] Total time: {time.time()-t_all:.1f}s | Files: {len(files_info)}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
