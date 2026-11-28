#!/usr/bin/env python3
"""
Coordinator Independent & Critical Audit across Branch A (DINOv2), Branch B (ConvNeXt), Branch C (Swin).
Checks:
  1. Cross-Branch Agreement (Exact %, ARI, NMI, 6x6 Confusion Matrices, 3/3 and 2/3 consensus)
  2. Cross-Space Geometry (Cosine Silhouette & DBI in raw DINOv2, ConvNeXt-s4, Swin)
  3. Full Physical Signature 6x6 Audit (with Patch-OT) + Raw Physical Feature Means per Predicted Class
  4. Confounder Leakage Check (does any class correlate excessively with cloud_frac or |delta_L_mean|?)
  5. Probability Calibration & Overconfidence Check
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from sklearn.preprocessing import normalize

import sys
sys.path.insert(0, str(Path(__file__).parent))
from audit_metrics import CLASSES, compute_independent_physical_scores, audit_prediction

DATA_DIR = Path("/mnt/windows/datavidia_task2_data")
EMB_DIR = DATA_DIR / "embeddings_v1"
SUB_DIR = DATA_DIR / "submissions"


def load_raw_diff_spaces() -> dict[str, np.ndarray]:
    """Build clean, unbiased L2-normalized [post - pre, post] spaces for independent geometry audit."""
    def make_space(pre_path, post_path):
        p = normalize(np.load(pre_path).astype(np.float32))
        q = normalize(np.load(post_path).astype(np.float32))
        return normalize(np.hstack([q - p, 0.5 * q]))

    return {
        "DINOv2_raw": make_space(EMB_DIR / "dinov2_vitl14_pre_cls.npy", EMB_DIR / "dinov2_vitl14_post_cls.npy"),
        "ConvNeXt_s4_raw": make_space(EMB_DIR / "convnext_large_pre_s4.npy", EMB_DIR / "convnext_large_post_s4.npy"),
        "Swin_raw": make_space(EMB_DIR / "swin_large_pre.npy", EMB_DIR / "swin_large_post.npy"),
    }


def main():
    phys = pd.read_parquet(DATA_DIR / "physics_v2.parquet")
    ot = pd.read_parquet(EMB_DIR / "dinov2_vitl14_patch_ot.parquet")
    phys_scores = compute_independent_physical_scores(phys, ot)
    emb_spaces = load_raw_diff_spaces()

    branches = {
        "A_DINOv2": (SUB_DIR / "branch_a_dinov2.csv", DATA_DIR / "branch_a_probs.npy"),
        "B_ConvNeXt": (SUB_DIR / "branch_b_convnext.csv", DATA_DIR / "branch_b_probs.npy"),
        "C_Swin": (SUB_DIR / "branch_c_swin.csv", DATA_DIR / "branch_c_probs.npy"),
    }

    preds = {}
    probs = {}
    audits = {}
    for name, (csv_p, prob_p) in branches.items():
        sub = pd.read_csv(csv_p)
        pr = np.load(prob_p)
        assert pr.shape == (3180, 6) and np.isfinite(pr).all()
        preds[name] = sub["Phenomenon"].values
        probs[name] = pr
        audits[name] = audit_prediction(csv_p, emb_spaces, phys_scores)

    print("=" * 80)
    print("1. CROSS-SPACE GEOMETRY & FULL PHYSICAL AUDIT (WITH PATCH-OT)")
    print("=" * 80)
    for name, a in audits.items():
        pr = probs[name]
        max_p = pr.max(axis=1)
        print(f"\n>>> {name} ({a['file']})")
        print(f"  Class %: {a['pcts']} | Min={a['min_cls_pct']}% | Ent={a['entropy_norm']}")
        print(f"  Prob confidence: mean_max_p={max_p.mean():.3f} | >0.8: {(max_p>0.8).mean()*100:.1f}% | <0.4: {(max_p<0.4).mean()*100:.1f}%")
        print(f"  Geometry (Sil_cos / DBI):")
        for sp, g in a["geometry"].items():
            print(f"    {sp:18s}: Sil={g['sil_cos']:+.4f} | DBI={g['dbi']:.4f}")
        print(f"  Full Phys-OT Diag: mean={a['phys_diag_mean']:+.4f} | top1={a['phys_diag_top1_count']}/6")
        print(f"    Ranks:   {a['phys_diag_ranks']}")
        print(f"    Margins: {a['phys_diag_margins']}")

    print("\n" + "=" * 80)
    print("2. CROSS-BRANCH AGREEMENT MATRIX (ZERO-LABEL TRUTH DETECTOR)")
    print("=" * 80)
    bnames = list(branches.keys())
    for i in range(len(bnames)):
        for j in range(i + 1, len(bnames)):
            b1, b2 = bnames[i], bnames[j]
            y1, y2 = preds[b1], preds[b2]
            exact = (y1 == y2).mean() * 100
            ari = adjusted_rand_score(y1, y2)
            nmi = normalized_mutual_info_score(y1, y2)
            # Soft prob correlation
            p_corr = np.corrcoef(probs[b1].ravel(), probs[b2].ravel())[0, 1]
            print(f"\n  {b1} vs {b2}: Exact={exact:.2f}% | ARI={ari:.4f} | NMI={nmi:.4f} | ProbCorr={p_corr:.4f}")
            cm = pd.DataFrame(confusion_matrix(y1, y2, labels=CLASSES), index=[f"{b1[:1]}_{c[:4]}" for c in CLASSES], columns=[f"{b2[:1]}_{c[:4]}" for c in CLASSES])
            print(cm.to_string())

    # 3-way consensus
    yA, yB, yC = preds["A_DINOv2"], preds["B_ConvNeXt"], preds["C_Swin"]
    agree3 = (yA == yB) & (yB == yC)
    agree2 = (yA == yB) | (yA == yC) | (yB == yC)
    print(f"\n>>> 3-WAY CONSENSUS: All-3 agree = {agree3.sum()} ({agree3.mean()*100:.2f}%) | At-least-2 agree = {agree2.sum()} ({agree2.mean()*100:.2f}%)")
    print("  All-3 agree breakdown by class:", pd.Series(yA[agree3]).value_counts().reindex(CLASSES, fill_value=0).to_dict())

    print("\n" + "=" * 80)
    print("3. RAW PHYSICAL & CONFOUNDER CHECK PER PREDICTED CLASS")
    print("=" * 80)
    merged = phys.merge(ot, on="Id", how="left")
    check_cols = [
        "pre_edge_mean", "pre_exg_mean", "delta_exg_mean", "delta_char_frac",
        "delta_ash_frac", "post_water_frac", "pre_border_water_frac",
        "dino_anom_core25_frac", "dino_anom_r_gyr", "post_cloud_frac", "delta_L_mean"
    ]
    for name in bnames:
        print(f"\n--- {name} Raw Physical Means ---")
        tmp = merged.copy()
        tmp["pred"] = preds[name]
        tbl = tmp.groupby("pred")[check_cols].mean().reindex(CLASSES).round(3)
        print(tbl.to_string())

    # Save audit summary JSON
    out = {
        "audits": audits,
        "consensus_3of3_count": int(agree3.sum()),
        "consensus_3of3_pct": round(float(agree3.mean() * 100), 2),
        "consensus_2of3_pct": round(float(agree2.mean() * 100), 2),
    }
    (DATA_DIR / "coordinator_audit_v1.json").write_text(json.dumps(out, indent=2))
    print("\n[SAVED] /mnt/windows/datavidia_task2_data/coordinator_audit_v1.json")


if __name__ == "__main__":
    main()
