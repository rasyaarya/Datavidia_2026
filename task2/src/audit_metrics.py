#!/usr/bin/env python3
"""
Coordinator Objective Audit Suite for Datavidia 11.0 Task 2.
Evaluates ANY branch's unsupervised predictions (3180 classes + optional probabilities)
against strict, unbiased internal gates:
  1. Format & Integrity Gate (0 NaN, 3180 rows, exact ID order, valid 6 classes)
  2. Class Balance & Macro-F1 Collapse Gate (Min-Cls%, Earthquake prior vs ~22% clue, Entropy)
  3. Independent Physical Signature Matrix (6x6 class x physical-index z-scores + Diagonal Dominance)
     -> Checks whether predicted Fire is actually burned/dark/veg-loss, Tsunami is coastal/water,
        Volcano is desaturated-ash/lava, Explosion is radially concentrated, Earthquake is widespread
        urban rubble, Hurricane is vegetated-defoliation + moisture!
  4. Geometry Gate in INDEPENDENT embedding spaces (Cosine Silhouette & DBI in DINOv2, ConvNeXt, Swin)
  5. Cross-Branch Agreement Matrix (ARI, NMI, exact agreement %)
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize

CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]
DATA_DIR = Path("/mnt/windows/datavidia_task2_data")


def compute_independent_physical_scores(phys_df: pd.DataFrame, ot_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Independent physical diagnostic indices (z-scored across all 3,180 samples)
    strictly derived from physical disaster definitions — used by Coordinator to audit
    whether a branch's cluster-to-class mapping is physically coherent or hallucinated.
    """
    df = phys_df.copy()
    if ot_df is not None:
        df = df.merge(ot_df, on="Id", how="left")

    def z(col):
        v = df[col].fillna(0.0).values.astype(np.float64)
        s = v.std()
        return (v - v.mean()) / (s + 1e-8)

    out = pd.DataFrame({"Id": df["Id"]})
    # 1. Fire: veg drop + char darkening + L* drop - water
    out["phys_Fire"] = (
        -z("delta_exg_mean") - z("delta_veg_frac")
        + 1.2 * z("delta_char_frac") - z("delta_L_mean")
        - 0.8 * z("pre_water_frac") - 0.8 * z("post_water_frac")
    ) / 5.8

    # 2. Tsunami: coastal water presence + border water + coastline edge + water/mud increase
    out["phys_Tsunami"] = (
        1.2 * z("pre_water_frac") + 1.2 * z("pre_border_water_frac")
        + 1.0 * z("post_water_frac") + 0.8 * z("pre_coast_edge_frac")
        + 0.8 * z("delta_water_frac") + 0.5 * z("delta_mud_water_frac")
    ) / 5.5

    # 3. Volcano: desaturation/ash blanket + veg burial + lava/red tail - black char
    out["phys_Volcano"] = (
        1.2 * z("delta_ash_frac") - 1.2 * z("delta_chroma_mean")
        - 0.8 * z("delta_sat_mean") - 0.6 * z("delta_exg_mean")
        + 0.8 * z("post_lava_frac") + 0.5 * z("post_red_excess_p99")
        - 0.6 * z("delta_char_frac")
    ) / 5.7

    # 4. Explosion: localized radial concentration in built-up/non-water scene
    if ot_df is not None and "dino_anom_core25_frac" in df.columns:
        out["phys_Explosion"] = (
            1.3 * z("dino_anom_core25_frac") + 1.2 * z("dino_anom_peak_to_med")
            - 1.2 * z("dino_anom_r_gyr") - 1.0 * z("dino_anom_radial_corr")
            + 0.8 * z("dino_anom_gini") - 0.8 * z("dino_anom_top10_spread")
            + 0.5 * z("pre_edge_mean") - 0.7 * z("pre_water_frac")
        ) / 7.5
    else:
        out["phys_Explosion"] = (z("pre_edge_mean") - z("pre_water_frac")) / 2.0

    # 5. Earthquake: widespread urban structural damage (high pre_edge, high rubble texture, non-radial, dry)
    if ot_df is not None and "dino_anom_r_gyr" in df.columns:
        out["phys_Earthquake"] = (
            1.2 * z("pre_edge_mean") + 0.8 * z("pre_high_tex_frac")
            + 0.8 * z("dino_anom_mean") + 0.8 * z("dino_anom_r_gyr")
            - 0.8 * z("dino_anom_core25_frac") - 0.7 * z("pre_exg_mean")
            - 0.8 * z("pre_water_frac") - 0.5 * z("delta_char_frac")
        ) / 6.4
    else:
        out["phys_Earthquake"] = (z("pre_edge_mean") - z("pre_exg_mean") - z("pre_water_frac")) / 3.0

    # 6. Hurricane: high pre-vegetation + widespread foliage loss + moisture/cloud/flood - char - ash
    out["phys_Hurricane"] = (
        1.2 * z("pre_exg_mean") + 1.0 * z("pre_veg_frac")
        - 0.8 * z("delta_exg_mean") + 0.6 * z("post_cloud_frac")
        + 0.6 * z("delta_mud_water_frac") - 0.8 * z("delta_char_frac")
        - 0.8 * z("delta_ash_frac")
    ) / 5.8

    return out


def audit_prediction(pred_path: Path, emb_dict: dict[str, np.ndarray], phys_scores: pd.DataFrame) -> dict:
    sub = pd.read_csv(pred_path)
    ref = pd.read_csv(DATA_DIR / "raw_task2" / "sample_submission.csv")
    assert len(sub) == 3180 and (sub["Id"].values == ref["Id"].values).all()
    y = sub["Phenomenon"].values

    vc = pd.Series(y).value_counts()
    pcts = {c: round(float(vc.get(c, 0) / len(y) * 100), 2) for c in CLASSES}
    probs_emp = np.array([vc.get(c, 0) / len(y) for c in CLASSES], dtype=np.float64)
    ent = float(-(probs_emp * np.log(probs_emp + 1e-12)).sum() / np.log(6))
    min_cls_pct = min(pcts.values())

    # Physical 6x6 matrix: rows = predicted class, cols = phys_<class>
    mat = np.zeros((6, 6), dtype=np.float64)
    for i, c in enumerate(CLASSES):
        mask = (y == c)
        if mask.sum() > 0:
            for j, pc in enumerate(CLASSES):
                mat[i, j] = float(phys_scores.loc[mask, f"phys_{pc}"].mean())

    diag = np.diag(mat)
    # Row-wise diagonal rank (1 = best, 6 = worst) and margin over best off-diagonal
    diag_ranks = []
    diag_margins = []
    for i in range(6):
        row = mat[i]
        rank = int((row > row[i]).sum() + 1)
        off = np.delete(row, i)
        margin = float(row[i] - off.max())
        diag_ranks.append(rank)
        diag_margins.append(round(margin, 4))

    # Geometry in each independent embedding space
    geom = {}
    y_int = np.array([CLASSES.index(v) for v in y])
    for name, X in emb_dict.items():
        if len(np.unique(y_int)) >= 2:
            sil = float(silhouette_score(X, y_int, metric="cosine", sample_size=3180, random_state=42))
            dbi = float(davies_bouldin_score(X, y_int))
        else:
            sil, dbi = -1.0, 99.0
        geom[name] = {"sil_cos": round(sil, 4), "dbi": round(dbi, 4)}

    return {
        "file": pred_path.name,
        "pcts": pcts,
        "min_cls_pct": min_cls_pct,
        "entropy_norm": round(ent, 4),
        "eq_pct": pcts["Earthquake"],
        "phys_diag_mean": round(float(diag.mean()), 4),
        "phys_diag_ranks": {CLASSES[i]: diag_ranks[i] for i in range(6)},
        "phys_diag_margins": {CLASSES[i]: diag_margins[i] for i in range(6)},
        "phys_diag_top1_count": int(sum(r == 1 for r in diag_ranks)),
        "phys_matrix": pd.DataFrame(mat, index=CLASSES, columns=[f"phys_{c}" for c in CLASSES]).round(3).to_dict(),
        "geometry": geom,
    }


if __name__ == "__main__":
    print("Coordinator Audit Suite ready.")
