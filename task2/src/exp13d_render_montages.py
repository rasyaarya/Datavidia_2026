#!/usr/bin/env python3
"""
Render crisp multi-quantile (CORE / MEDIAN / OUTER-50%) contact-sheet montages
for EXP-13D D1_ca_coral_b65_r02 (K=8) for human FAQ #7 cluster naming.

Strict compliance:
  - ZERO clean-only filtering (unbiased view of actual cluster bulk).
  - ZERO AI/VLM image viewing — only the human user inspects these PNGs.
  - NO guessed class labels printed on images (zero priming bias).
  - Output saved to /mnt/windows/datavidia_task2_data/cluster_montages_exp13d_k8/.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA = Path("/mnt/windows/datavidia_task2_data")
MOD_DIR = DATA / "models" / "exp13d_clean_anchor_coral"
FEN_DIR = DATA / "raw_task2" / "Fenomena"
OUT_DIR = DATA / "cluster_montages_exp13d_k8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def render_one_cluster(args):
    k, n_total, pct, mean_cos, sections, fen_dir_str, out_path_str = args
    fen = Path(fen_dir_str)
    tile = 320
    panel_gap = 3
    pair_gap = 18
    row_gap = 14
    sec_header_h = 26
    top_header_h = 46
    margin = 16

    triple_w = tile * 3 + panel_gap * 2
    W = margin * 2 + 2 * triple_w + pair_gap
    # 3 sections, each has 1 header + 2 rows of 2 samples
    H = margin + top_header_h + 3 * (sec_header_h + 2 * (tile + 18 + row_gap)) + margin

    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 10),
        f"EXP-13D D1 (K=8)  |  CLUSTER {k:02d}  |  n = {n_total} ({pct:.1f}%)  |  MeanCos = {mean_cos:.3f}  |  Panels: PRE | POST | 2x |POST-PRE|",
        fill=(255, 255, 255),
    )

    y_cur = margin + top_header_h
    for sec_title, items in sections:
        draw.text((margin, y_cur + 4), sec_title, fill=(170, 220, 255))
        y_cur += sec_header_h
        for sub_row in range(2):
            for sub_col in range(2):
                idx_in_sec = sub_row * 2 + sub_col
                if idx_in_sec >= len(items):
                    continue
                sid, sim_val = items[idx_in_sec]
                x0 = margin + sub_col * (triple_w + pair_gap)
                draw.text((x0, y_cur), f"#{idx_in_sec+1}  Id={sid}  cos={sim_val:.3f}", fill=(215, 215, 215))
                img_y = y_cur + 16
                try:
                    pre = Image.open(fen / str(sid) / "pre.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    post = Image.open(fen / str(sid) / "post.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    diff_arr = np.clip(np.abs(np.asarray(post, dtype=np.int16) - np.asarray(pre, dtype=np.int16)) * 2.0, 0, 255).astype(np.uint8)
                    diff = Image.fromarray(diff_arr)
                    canvas.paste(pre, (x0, img_y))
                    canvas.paste(post, (x0 + tile + panel_gap, img_y))
                    canvas.paste(diff, (x0 + 2 * (tile + panel_gap), img_y))
                except Exception as e:
                    draw.text((x0 + 6, img_y + 10), f"ERR: {e}", fill=(255, 100, 100))
            y_cur += tile + 18 + row_gap

    canvas.save(out_path_str, optimize=True)
    return out_path_str


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    ids = ref["Id"].values
    Z = np.load(MOD_DIR / "D1_ca_coral_b65_r02_Z.npy")
    labels = np.load(MOD_DIR / "D1_ca_coral_b65_r02_skmeans_K8_labels.npy")
    centers = np.load(MOD_DIR / "D1_ca_coral_b65_r02_skmeans_K8_centers.npy")

    K = 8
    cos_to_c = np.sum(Z * centers[labels], axis=1)
    out_df = pd.DataFrame({"Id": ids, "cluster": labels, "cos_to_centroid": cos_to_c})
    out_df.to_parquet(MOD_DIR / "exp13d_k8_clusters.parquet", index=False)

    tasks = []
    for k in range(K):
        idx_k = np.where(labels == k)[0]
        sims_k = cos_to_c[idx_k]
        order = np.argsort(-sims_k)
        n_k = len(idx_k)
        pct = 100.0 * n_k / len(labels)
        mean_cos = float(sims_k.mean())

        core_pos = [0, 1, 2, 3]
        med_c = n_k // 2
        med_pos = [med_c - 2, med_c - 1, med_c, med_c + 1]
        out_pos = [int(0.75 * n_k), int(0.78 * n_k), int(0.81 * n_k), int(0.84 * n_k)]

        sections = [
            ("SECTION 1 — CORE (Top-4 nearest to centroid)",
             [(ids[idx_k[order[p]]], float(sims_k[order[p]])) for p in core_pos]),
            ("SECTION 2 — MEDIAN (~50th percentile)",
             [(ids[idx_k[order[p]]], float(sims_k[order[p]])) for p in med_pos]),
            ("SECTION 3 — OUTER-50% (75th-84th percentile — verify bulk purity)",
             [(ids[idx_k[order[p]]], float(sims_k[order[p]])) for p in out_pos]),
        ]
        out_path = str(OUT_DIR / f"cluster_{k:02d}.png")
        tasks.append((k, n_k, pct, mean_cos, sections, str(FEN_DIR), out_path))

    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(render_one_cluster, tasks))

    for p in sorted(results):
        print(f"Rendered: {p}")
    print(f"Done! {len(results)} montages saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
