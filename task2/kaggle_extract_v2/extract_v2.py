#!/usr/bin/env python3
"""
Datavidia 11.0 Task 2 — Pure-Vision Foundation Model Extraction V2 (Kaggle GPU).
100% COMPLIANT: Pure-Vision SSL models ONLY (ZERO CLIP, ZERO VLM, ZERO SAM, ZERO text prompts, ZERO labels).

Models extracted:
  1. vit_large_patch14_reg4_dinov2.lvd142m (Meta DINOv2-Large + 4 Register Tokens, 518x518 -> 37x37=1369 patches)
     -> Artifact-free dense spatial patch maps!
     -> Extracts: pre/post CLS (1024-d), pre/post mean-patch (1024-d),
        high-res 37x37 Patch-OT Radiality features (for Explosion vs Earthquake),
        AND Patch Spatial Diversity/Homogeneity features (pre/post/delta patch cosine dispersion —
        specifically designed to separate uniform Volcanic ash blankets from heterogeneous Earthquake rubble!).
  2. vit_large_patch16_224.mae (Meta MAE-Large, Masked Autoencoder pure-vision SSL, 1024-d)
     -> Orthogonal pretraining objective (pixel reconstruction vs DINOv2 self-distillation vs ConvNeXt/Swin).

Also extracts identical 300-sample TTA (90-deg rotate + flip) using SEED=42 for honest multi-backbone TTA-ARI.
"""

import gc
import json
import time
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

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
    subs = list(base.rglob("sample_submission.csv"))
    sub_path = subs[0]
    root = sub_path.parent
    fen_dir = None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() in ("fenomena", "phenomena"):
            fen_dir = p
            break
    if fen_dir is None:
        fen_dir = list(root.rglob("pre.jpg"))[0].parent.parent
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
            pre = pre.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
            post = post.transpose(Image.ROTATE_90).transpose(Image.FLIP_LEFT_RIGHT)
        return idx, self.tf(pre), self.tf(post)


PATCH_V2_COLS = [
    "reg4_anom_mean", "reg4_anom_std", "reg4_anom_p90", "reg4_anom_max", "reg4_anom_peak_to_med",
    "reg4_anom_r_gyr", "reg4_anom_core25_frac", "reg4_anom_core15_frac", "reg4_anom_radial_corr",
    "reg4_anom_entropy", "reg4_anom_gini", "reg4_anom_border_ratio", "reg4_anom_top10_spread",
    "reg4_sym_chamfer",
    # Spatial homogeneity / blanket dispersion features (Volcano ash blanket vs Earthquake rubble)
    "reg4_pre_patch_disp", "reg4_post_patch_disp", "reg4_delta_patch_disp",
    "reg4_pre_local_smooth", "reg4_post_local_smooth", "reg4_delta_local_smooth",
]


def compute_patch_ot_v2(pre_patches: torch.Tensor, post_patches: torch.Tensor) -> np.ndarray:
    """
    pre_patches, post_patches: (B, N, D) L2-normalized patch tokens, N = G*G (37*37 = 1369).
    Computes:
      - 14 alignment-invariant Patch-OT dissimilarity & radiality features
      - 6 patch spatial dispersion & local smoothness features (Volcano blanket vs Earthquake rubble)
    """
    B, N, D = post_patches.shape
    G = int(round(N ** 0.5))
    assert G * G == N

    # Cross-time patch similarity (B, N_post, N_pre)
    sim = torch.bmm(post_patches, pre_patches.transpose(1, 2))
    d_post = (1.0 - sim.max(dim=2).values).clamp(min=0.0)
    d_pre = (1.0 - sim.max(dim=1).values).clamp(min=0.0)

    # Spatial dispersion: 1 - mean cosine to image's own mean patch vector (low = uniform blanket!)
    pre_cent = F.normalize(pre_patches.mean(dim=1, keepdim=True), dim=-1)
    post_cent = F.normalize(post_patches.mean(dim=1, keepdim=True), dim=-1)
    pre_disp = (1.0 - (pre_patches * pre_cent).sum(dim=-1)).mean(dim=1).float().cpu().numpy()
    post_disp = (1.0 - (post_patches * post_cent).sum(dim=-1)).mean(dim=1).float().cpu().numpy()

    # Local 4-neighbor cosine smoothness on the GxG grid (high = smooth ash/water; low = jagged rubble)
    p_grid = pre_patches.view(B, G, G, D)
    q_grid = post_patches.view(B, G, G, D)
    pre_sm = 0.5 * ((p_grid[:, :-1, :, :] * p_grid[:, 1:, :, :]).sum(dim=-1).mean(dim=(1, 2)) +
                    (p_grid[:, :, :-1, :] * p_grid[:, :, 1:, :]).sum(dim=-1).mean(dim=(1, 2))).float().cpu().numpy()
    post_sm = 0.5 * ((q_grid[:, :-1, :, :] * q_grid[:, 1:, :, :]).sum(dim=-1).mean(dim=(1, 2)) +
                     (q_grid[:, :, :-1, :] * q_grid[:, :, 1:, :]).sum(dim=-1).mean(dim=(1, 2))).float().cpu().numpy()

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

    feats = np.zeros((B, len(PATCH_V2_COLS)), dtype=np.float32)
    for b in range(B):
        dm = d_post_np[b]
        flat = dm.ravel()
        mean_d = float(flat.mean())
        std_d = float(flat.std())
        med_d = float(np.median(flat))
        p90_d = float(np.percentile(flat, 90))
        max_d = float(flat.max())
        peak_to_med = max_d / (med_d + 1e-5)

        exc = np.maximum(dm - med_d, 0.0)
        tot_exc = float(exc.sum()) + 1e-8
        cy = float((yy * exc).sum() / tot_exc)
        cx = float((xx * exc).sum() / tot_exc)
        dist_com = np.hypot(yy - cy, xx - cx)
        r_gyr = float(np.sqrt(((dist_com ** 2) * exc).sum() / tot_exc) / half_diag)

        py, px = np.unravel_index(np.argmax(dm), dm.shape)
        dist_peak = np.hypot(yy - py, xx - px)
        core25_frac = float(exc[dist_peak <= 0.25 * G].sum() / tot_exc)
        core15_frac = float(exc[dist_peak <= 0.15 * G].sum() / tot_exc)
        radial_corr = float(np.corrcoef(dist_peak.ravel(), flat)[0, 1]) if std_d > 1e-6 else 0.0

        p_exc = exc.ravel() / tot_exc
        entropy = float(-(p_exc * np.log(p_exc + 1e-12)).sum() / np.log(N))
        sorted_f = np.sort(flat)
        idx_arr = np.arange(1, N + 1, dtype=np.float64)
        gini = float((2.0 * (idx_arr * sorted_f).sum()) / (N * sorted_f.sum() + 1e-8) - (N + 1.0) / N)

        border_ratio = float(dm[border_mask].mean() / (dm[~border_mask].mean() + 1e-5))
        top_k = max(5, int(0.10 * N))
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        ty, tx = np.unravel_index(top_idx, (G, G))
        top10_spread = float(np.sqrt(np.var(ty) + np.var(tx)) / (G * 0.5))
        sym_chamfer = 0.5 * (mean_d + float(d_pre_np[b].mean()))

        feats[b] = [
            mean_d, std_d, p90_d, max_d, peak_to_med,
            r_gyr, core25_frac, core15_frac, radial_corr,
            entropy, gini, border_ratio, top10_spread, sym_chamfer,
            float(pre_disp[b]), float(post_disp[b]), float(post_disp[b] - pre_disp[b]),
            float(pre_sm[b]), float(post_sm[b]), float(post_sm[b] - pre_sm[b]),
        ]
    return feats


@torch.no_grad()
def extract_dinov2_reg4(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    tag = "dinov2_reg4_vitl14"
    if (out_dir / f"{tag}.done").exists():
        print(f"[SKIP] {tag}")
        return
    t0 = time.time()
    model_name = "vit_large_patch14_reg4_dinov2.lvd142m"
    img_size = 518  # native 37x37 = 1369 patches!
    print(f"\n[START] {tag} ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    n_prefix = getattr(model, "num_prefix_tokens", 5)  # 1 CLS + 4 registers
    dim = model.num_features
    print(f"  dim={dim}, num_prefix_tokens={n_prefix}")

    ds = PairImageDataset(ids, fen_dir, img_size, mean, std, tta_mode=False)
    dl = DataLoader(ds, batch_size=12, shuffle=False, num_workers=4, pin_memory=True)

    pre_cls = np.zeros((len(ids), dim), dtype=np.float16)
    post_cls = np.zeros((len(ids), dim), dtype=np.float16)
    patch_v2 = np.zeros((len(ids), len(PATCH_V2_COLS)), dtype=np.float32)

    for step, (idxs, x_pre, x_post) in enumerate(dl):
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            tok_pre = model.forward_features(x_pre)
            tok_post = model.forward_features(x_post)
        idx_np = idxs.numpy()
        pre_cls[idx_np] = tok_pre[:, 0, :].float().cpu().numpy().astype(np.float16)
        post_cls[idx_np] = tok_post[:, 0, :].float().cpu().numpy().astype(np.float16)
        patch_v2[idx_np] = compute_patch_ot_v2(
            F.normalize(tok_pre[:, n_prefix:, :].float(), dim=-1),
            F.normalize(tok_post[:, n_prefix:, :].float(), dim=-1),
        )
        if (step + 1) % 50 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / f"{tag}_pre_cls.npy", pre_cls)
    np.save(out_dir / f"{tag}_post_cls.npy", post_cls)
    df_ot = pd.DataFrame(patch_v2, columns=PATCH_V2_COLS)
    df_ot.insert(0, "Id", ids)
    df_ot.to_parquet(out_dir / f"{tag}_patch_v2.parquet", index=False)

    # TTA-300
    ds_tta = PairImageDataset(tta_ids, fen_dir, img_size, mean, std, tta_mode=True)
    dl_tta = DataLoader(ds_tta, batch_size=12, shuffle=False, num_workers=4, pin_memory=True)
    tta_pre = np.zeros((len(tta_ids), dim), dtype=np.float16)
    tta_post = np.zeros((len(tta_ids), dim), dtype=np.float16)
    tta_ot = np.zeros((len(tta_ids), len(PATCH_V2_COLS)), dtype=np.float32)
    for idxs, x_pre, x_post in dl_tta:
        x_pre = x_pre.to(device, non_blocking=True)
        x_post = x_post.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            tok_pre = model.forward_features(x_pre)
            tok_post = model.forward_features(x_post)
        idx_np = idxs.numpy()
        tta_pre[idx_np] = tok_pre[:, 0, :].float().cpu().numpy().astype(np.float16)
        tta_post[idx_np] = tok_post[:, 0, :].float().cpu().numpy().astype(np.float16)
        tta_ot[idx_np] = compute_patch_ot_v2(
            F.normalize(tok_pre[:, n_prefix:, :].float(), dim=-1),
            F.normalize(tok_post[:, n_prefix:, :].float(), dim=-1),
        )
    np.save(out_dir / f"{tag}_tta300_pre_cls.npy", tta_pre)
    np.save(out_dir / f"{tag}_tta300_post_cls.npy", tta_post)
    pd.DataFrame(tta_ot, columns=PATCH_V2_COLS).to_parquet(out_dir / f"{tag}_tta300_patch_v2.parquet", index=False)

    (out_dir / f"{tag}.done").write_text("ok")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


@torch.no_grad()
def extract_mae_large(ids: list[str], tta_ids: list[str], fen_dir: Path, out_dir: Path, device: torch.device):
    tag = "mae_vitl16"
    if (out_dir / f"{tag}.done").exists():
        print(f"[SKIP] {tag}")
        return
    t0 = time.time()
    model_name = "vit_large_patch16_224.mae"
    img_size = 224
    print(f"\n[START] {tag} ({model_name}, img_size={img_size})")
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    dim = model.num_features

    ds = PairImageDataset(ids, fen_dir, img_size, mean, std, tta_mode=False)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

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
        if (step + 1) % 40 == 0 or (step + 1) == len(dl):
            print(f"  [{tag}] step {step+1}/{len(dl)} ({time.time()-t0:.1f}s)")

    np.save(out_dir / f"{tag}_pre.npy", pre_emb)
    np.save(out_dir / f"{tag}_post.npy", post_emb)

    ds_tta = PairImageDataset(tta_ids, fen_dir, img_size, mean, std, tta_mode=True)
    dl_tta = DataLoader(ds_tta, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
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

    (out_dir / f"{tag}.done").write_text("ok")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] {tag} in {time.time()-t0:.1f}s")


def main():
    seed_everything(SEED)
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__}, timm={timm.__version__}, device={device}")

    out_dir = Path("/kaggle/working")
    sub_path, fen_dir = find_data_paths()
    sub = pd.read_csv(sub_path)
    ids = list(sub["Id"].astype(str))
    assert len(ids) == 3180

    rng = np.random.default_rng(SEED)
    tta_indices = np.sort(rng.choice(len(ids), size=300, replace=False))
    tta_ids = [ids[i] for i in tta_indices]
    np.save(out_dir / "tta300_indices.npy", tta_indices)

    extract_dinov2_reg4(ids, tta_ids, fen_dir, out_dir, device)
    extract_mae_large(ids, tta_ids, fen_dir, out_dir, device)

    files_info = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix in (".npy", ".parquet"):
            files_info[p.name] = {
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
                "md5": md5_file(p),
            }
    manifest = {
        "seed": SEED,
        "n_samples": len(ids),
        "models": [
            {"tag": "dinov2_reg4_vitl14", "timm_id": "vit_large_patch14_reg4_dinov2.lvd142m", "img_size": 518},
            {"tag": "mae_vitl16", "timm_id": "vit_large_patch16_224.mae", "img_size": 224},
        ],
        "total_seconds": round(time.time() - t_all, 1),
        "files": files_info,
    }
    (out_dir / "extraction_v2_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[ALL DONE V2] Total time: {time.time()-t_all:.1f}s | Files: {len(files_info)}")


if __name__ == "__main__":
    main()
