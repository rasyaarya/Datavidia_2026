#!/usr/bin/env python3
"""
Render high-resolution (448x448 per image) EPICENTER montages for EXP-08 (CCA_SAT_Reg4 Spectral K=24).
Why: In satellite disaster event clusters, centroid/average tiles are often undamaged outskirts,
while the Top-4 highest-change (highest DINOv2-Reg4 + DINOv3-SAT Patch-OT anomaly) tiles
within each cluster reveal the unmistakable disaster epicenter at high resolution!

Layout: ONLY 4 pairs (2x2 grid) per PNG, each image 448x448 (Left=PRE | Right=POST),
so buildings, rubble, burn scars, craters, ash flows, and coastlines are crystal clear.
100% FAQ #7 & #9 compliant (strictly per-cluster inspection by human team, zero AI viewing).
"""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA = Path("/mnt/windows/datavidia_task2_data")
EMB2 = DATA / "embeddings_v2"
EMB4 = DATA / "embeddings_v4"
FEN_DIR = DATA / "raw_task2" / "Fenomena"
OUT_DIR = DATA / "cluster_epicenters_cca24"


def render_epicenter(args):
    k, n_k, pct, coh, med_anom, top_anom, sids, fen_str, out_str = args
    fen = Path(fen_str)
    tile = 448
    pair_gap = 6
    col_gap = 20
    row_gap = 20
    header_h = 52
    margin = 18

    pair_w = tile * 2 + pair_gap
    W = margin * 2 + 2 * pair_w + col_gap
    H = margin + header_h + 2 * tile + row_gap + margin

    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 12),
        f"CLUSTER {k:02d} EPICENTER  |  n={n_k} ({pct:.1f}%)  |  Coh={coh:.3f}  |  Anom med={med_anom:.2f} -> top4={top_anom:.2f}  |  LEFT=PRE | RIGHT=POST",
        fill=(255, 255, 255),
    )

    for idx, sid in enumerate(sids[:4]):
        r, c = divmod(idx, 2)
        x0 = margin + c * (pair_w + col_gap)
        y0 = margin + header_h + r * (tile + row_gap)
        try:
            pre = Image.open(fen / sid / "pre.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
            post = Image.open(fen / sid / "post.jpg").convert("RGB").resize((tile, tile), Image.BICUBIC)
            canvas.paste(pre, (x0, y0))
            canvas.paste(post, (x0 + tile + pair_gap, y0))
            draw.rectangle([x0 + tile, y0, x0 + tile + pair_gap - 1, y0 + tile - 1], fill=(255, 215, 0))
        except Exception:
            pass

    canvas.save(out_str, format="PNG", optimize=True)
    return k


def main():
    clu = pd.read_parquet(DATA / "exp08_cca24_clusters.parquet")
    reg4 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")[["Id", "reg4_anom_mean", "reg4_anom_p90"]]
    sat = pd.read_parquet(EMB4 / "sat_patch_stats.parquet")[["Id", "sat_anom_mean", "sat_anom_p90"]]
    phys = pd.read_parquet(DATA / "physics_v2.parquet")[["Id", "post_cloud_frac", "pre_cloud_frac"]]

    df = clu.merge(reg4, on="Id").merge(sat, on="Id").merge(phys, on="Id")
    # Combined change-epicenter score (penalizing heavy cloud cover so we see actual ground damage, not clouds!)
    def z(s):
        return (s - s.mean()) / (s.std() + 1e-8)

    df["epicenter_score"] = (
        0.5 * z(df["reg4_anom_p90"]) + 0.5 * z(df["sat_anom_p90"])
        - 1.2 * z(df["post_cloud_frac"] + df["pre_cloud_frac"])
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    N = len(df)
    for k in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == k].copy()
        # Keep samples reasonably close to cluster core (top 70% by cos_to_centroid) so outliers don't hijack epicenter
        sub_core = sub[sub["cos_to_centroid"] >= sub["cos_to_centroid"].quantile(0.30)]
        top4 = sub_core.sort_values("epicenter_score", ascending=False).head(4)
        sids = list(top4["Id"].astype(str))
        med_a = float(sub["reg4_anom_mean"].median())
        top_a = float(top4["reg4_anom_mean"].mean())
        coh = float(sub["cos_to_centroid"].mean())
        out_p = str(OUT_DIR / f"cluster_{int(k):02d}_epicenter.png")
        tasks.append((int(k), len(sub), len(sub) / N * 100.0, coh, med_a, top_a, sids, str(FEN_DIR), out_p))

    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        list(ex.map(render_epicenter, tasks))

    print(f"[DONE] Rendered {len(tasks)} high-res (448px) epicenter montages to {OUT_DIR}")


if __name__ == "__main__":
    main()
