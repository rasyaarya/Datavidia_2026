#!/usr/bin/env python3
"""
Render 6 crisp PRE | POST montages for EXP-05 Champion (offline_verified_champion.csv, LB=0.30322)
so the human user can inspect whether EXP-05 already grouped the 6 classes well and only swapped class names.
ZERO AI image viewing. Saved to /mnt/windows/datavidia_task2_data/cluster_montages_exp05_champion/.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.preprocessing import normalize

DATA = Path("/mnt/windows/datavidia_task2_data")
FEN_DIR = DATA / "raw_task2" / "Fenomena"
OUT_DIR = DATA / "cluster_montages_exp05_champion"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def render_class_montage(args):
    cls_name, n_total, pct, sections, fen_dir_str, out_path_str = args
    fen = Path(fen_dir_str)
    tile = 384
    panel_gap = 4
    pair_gap = 20
    row_gap = 14
    sec_header_h = 28
    top_header_h = 46
    margin = 16

    pair_w = tile * 2 + panel_gap
    W = margin * 2 + 2 * pair_w + pair_gap
    H = margin + top_header_h + len(sections) * (sec_header_h + 2 * (tile + 18 + row_gap)) + margin

    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 10),
        f"EXP-05 CHAMPION (LB 0.30322)  |  Predicted as: {cls_name}  |  n = {n_total} ({pct:.1f}%)  |  LEFT=PRE, RIGHT=POST",
        fill=(255, 255, 255),
    )

    y_cur = margin + top_header_h
    for sec_title, items in sections:
        draw.text((margin, y_cur + 4), sec_title, fill=(170, 225, 255))
        y_cur += sec_header_h
        for sub_row in range(2):
            for sub_col in range(2):
                idx_in_sec = sub_row * 2 + sub_col
                if idx_in_sec >= len(items):
                    continue
                sid, tag = items[idx_in_sec]
                x0 = margin + sub_col * (pair_w + pair_gap)
                draw.text((x0, y_cur), f"#{idx_in_sec+1}  Id={sid}  {tag}", fill=(220, 220, 220))
                img_y = y_cur + 16
                try:
                    pre = Image.open(fen / str(sid) / "pre.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    post = Image.open(fen / str(sid) / "post.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    canvas.paste(pre, (x0, img_y))
                    canvas.paste(post, (x0 + tile + panel_gap, img_y))
                except Exception as e:
                    draw.text((x0 + 6, img_y + 10), f"ERR: {e}", fill=(255, 100, 100))
            y_cur += tile + 18 + row_gap

    canvas.save(out_path_str, optimize=True)
    return out_path_str


def main():
    sub = pd.read_csv(DATA / "submissions" / "offline_verified_champion.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    st5 = pd.read_parquet(DATA / "embeddings_v5" / "sat_d4_512_patch_stats.parquet")
    df = sub.merge(p2, on="Id").merge(st5, on="Id")

    # Use SAT D4-512 PRE+POST to rank centroid-nearest exemplars inside each EXP-05 class
    sat_p = normalize(np.load(DATA / "embeddings_v5" / "sat_d4_512_pre_cls.npy").astype(np.float32))
    sat_q = normalize(np.load(DATA / "embeddings_v5" / "sat_d4_512_post_cls.npy").astype(np.float32))
    X = normalize(np.hstack([sat_p, sat_q]))

    vis_clean = (
        (df["post_noise_med"].values < 4.5) &
        (df["post_cloud_frac"].values < 0.10) &
        (df["pre_cloud_frac"].values < 0.10) &
        (df["post_clip_low"].values < 0.02)
    )

    tasks = []
    for cls_name in CLASSES:
        idx_c = np.where(df["Phenomenon"].values == cls_name)[0]
        n_c = len(idx_c)
        pct = 100.0 * n_c / len(df)
        cen = normalize(X[idx_c].mean(axis=0, keepdims=True))[0]
        sims = X[idx_c] @ cen

        clean_local = np.where(vis_clean[idx_c])[0]
        pool_local = clean_local if len(clean_local) >= 8 else np.arange(n_c)

        # Section 1: Top-4 Centroid Clean (most typical image of this EXP-05 predicted class)
        cen_ord = pool_local[np.argsort(-sims[pool_local])]
        top4_cen = [idx_c[i] for i in cen_ord[:4]]

        # Section 2: Top-4 Highest-Anomaly Clean (disjoint from top4_cen)
        anom_vals = df["d4_anom_mean"].values[idx_c]
        anom_ord = pool_local[np.argsort(-anom_vals[pool_local])]
        top4_anom = [idx_c[i] for i in anom_ord if idx_c[i] not in top4_cen][:4]

        sections = [
            ("SECTION 1 — TOP-4 MOST TYPICAL (Closest to Class Center, Clean Visuals)",
             [(df["Id"].iloc[i], f"cos={float(X[i] @ cen):.2f} anom={df['d4_anom_mean'].iloc[i]:.2f}") for i in top4_cen]),
            ("SECTION 2 — TOP-4 HIGHEST CHANGE (Highest DINOv3-SAT Anomaly, Clean Visuals)",
             [(df["Id"].iloc[i], f"anom={df['d4_anom_mean'].iloc[i]:.2f} cos={float(X[i] @ cen):.2f}") for i in top4_anom]),
        ]
        out_path = str(OUT_DIR / f"exp05_{cls_name}.png")
        tasks.append((cls_name, n_c, pct, sections, str(FEN_DIR), out_path))

    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(render_class_montage, tasks))
    for p in sorted(res):
        print("Rendered:", p)


if __name__ == "__main__":
    main()
