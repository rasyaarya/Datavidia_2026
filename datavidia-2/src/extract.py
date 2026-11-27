"""Ekstraksi fitur DINOv2 (pure-vision, tanpa prompt) untuk pasangan pre/post.

Bobot: timm `vit_base_patch14_dinov2.lvd142m` (publik, Meta AI DINOv2, tanpa modifikasi).
Output: features/<name>.npz berisi ids, pre, post (CLS + mean-patch, rata-rata 4 rotasi).
"""
import argparse, os, time
import numpy as np, torch, timm
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--data", default="datavidia-2/data/Task-2/Fenomena")
p.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
p.add_argument("--size", type=int, default=224)
p.add_argument("--crop", type=float, default=0.7)
p.add_argument("--out", default="datavidia-2/features/dinov2_b224.npz")
p.add_argument("--bs", type=int, default=16)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--rots", type=int, default=1)
a = p.parse_args()

torch.set_num_threads(os.cpu_count())
model = timm.create_model(a.model, pretrained=True, num_classes=0, img_size=a.size).eval()
cfg = timm.data.resolve_data_config({}, model=model)
mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)

def load(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    c = int(w * a.crop)
    l = (w - c) // 2
    im = im.crop((l, l, l + c, l + c)).resize((a.size, a.size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0

@torch.no_grad()
def embed(x):
    x = (x - mean) / std
    outs = []
    for k in range(a.rots):
        t = model.forward_features(torch.rot90(x, k, (2, 3)))
        cls, patch = t[:, 0], t[:, model.num_prefix_tokens:].mean(1)
        outs.append(torch.cat([cls, patch], 1))
    return torch.stack(outs).mean(0).numpy().astype(np.float32)

ids = sorted(os.listdir(a.data))
if a.limit:
    ids = ids[: a.limit]
feats = {"pre": [], "post": []}
t0 = time.time()
for i in range(0, len(ids), a.bs):
    b = ids[i : i + a.bs]
    for n in ("pre", "post"):
        feats[n].append(embed(torch.stack([load(f"{a.data}/{x}/{n}.jpg") for x in b])))
    if (i // a.bs) % 10 == 0:
        print(f"{i + len(b)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez(a.out, ids=np.array(ids), pre=np.concatenate(feats["pre"]), post=np.concatenate(feats["post"]))
print("done", time.time() - t0)
