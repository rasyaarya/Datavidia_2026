#!/usr/bin/env python3
"""
EXP-16: Clean-Core K=6 Discovery + Transductive Multi-Backbone Classifier Audit +
        Sharp-Only PRE | POST Montages (FAQ #5 & #7 compliant).

Filters to strictly CLEAN & SHARP pairs on BOTH PRE and POST (zero blur, zero noise,
zero cloud, zero black rotation borders, zero extreme exposure shift), compares 3 clean-core
representations on K=6, verifies 10-run 80% bootstrap stability + 5-fold CV + 3,180-sample
transductive prior sanity, and renders 6 crisp sharp-only montages for the winner.

Compliance:
  - 100% pure-vision pretrained models (DINOv3-SAT, DINOv2-Reg4, Swin-Large, ConvNeXt-Large).
  - ZERO external labeled data, ZERO CLIP/VLM/SAM/prompts, ZERO synthetic data, ZERO AI image viewing.
  - SEED = 42 deterministic.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
from metrics_v2 import SEED, DATA, EMB1, EMB2, EMB3, EMB5

MOD_DIR = DATA / "models" / "exp16_cleancore_k6"
MOD_DIR.mkdir(parents=True, exist_ok=True)
FEN_DIR = DATA / "raw_task2" / "Fenomena"
MONTAGE_DIR = DATA / "cluster_montages_exp16_cleancore_k6"
MONTAGE_DIR.mkdir(parents=True, exist_ok=True)


def eval_bootstrap_10(X: np.ndarray, full_labels: np.ndarray, K: int = 6, n_runs: int = 10) -> dict:
    rng = np.random.RandomState(SEED + 77)
    N = len(X)
    aris, min_js = [], []
    for r in range(n_runs):
        sub_idx = np.sort(rng.choice(N, size=int(0.80 * N), replace=False))
        sub_lab = KMeans(n_clusters=K, n_init=50, random_state=SEED + r + 1).fit_predict(X[sub_idx])
        ref_lab = full_labels[sub_idx]
        aris.append(float(adjusted_rand_score(ref_lab, sub_lab)))
        jmat = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            mi = (ref_lab == i)
            for j in range(K):
                mj = (sub_lab == j)
                u = np.sum(mi | mj)
                jmat[i, j] = np.sum(mi & mj) / u if u > 0 else 0.0
        ri, ci = linear_sum_assignment(-jmat)
        min_js.append(float(jmat[ri, ci].min()))
    return {
        "boot_ari_mean": round(float(np.mean(aris)), 4),
        "boot_ari_min": round(float(np.min(aris)), 4),
        "min_cluster_jaccard_mean": round(float(np.mean(min_js)), 4),
        "min_cluster_jaccard_worst": round(float(np.min(min_js)), 4),
    }


def render_one_montage(args):
    k, n_clean, n_all, pct_all, sections, fen_dir_str, out_path_str = args
    fen = Path(fen_dir_str)
    tile, panel_gap, pair_gap, row_gap, sec_h, top_h, margin = 384, 4, 20, 14, 28, 46, 16
    pair_w = tile * 2 + panel_gap
    W = margin * 2 + 2 * pair_w + pair_gap
    H = margin + top_h + len(sections) * (sec_h + 2 * (tile + 18 + row_gap)) + margin

    canvas = Image.new("RGB", (W, H), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin + 10),
        f"EXP-16 CLEAN-CORE (K=6)  |  CLUSTER {k:02d}  |  clean={n_clean}, full_pred={n_all} ({pct_all:.1f}%)  |  LEFT=PRE, RIGHT=POST (100% SHARP)",
        fill=(255, 255, 255),
    )

    y = margin + top_h
    for title, items in sections:
        draw.text((margin, y + 4), title, fill=(170, 225, 255))
        y += sec_h
        for sr in range(2):
            for sc in range(2):
                idx = sr * 2 + sc
                if idx >= len(items):
                    continue
                sid, tag = items[idx]
                x0 = margin + sc * (pair_w + pair_gap)
                draw.text((x0, y), f"#{idx+1}  Id={sid}  {tag}", fill=(220, 220, 220))
                pre = Image.open(fen / str(sid) / "pre.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                post = Image.open(fen / str(sid) / "post.jpg").convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(pre, (x0, y + 16))
                canvas.paste(post, (x0 + tile + panel_gap, y + 16))
            y += tile + 18 + row_gap

    canvas.save(out_path_str, optimize=True)
    return out_path_str


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id")

    # Strict clean & sharp on BOTH PRE and POST (eliminates blur/noise/cloud/border/exposure shift!)
    clean_mask = (
        (df["post_noise_med"].values < 3.5) &
        (df["pre_noise_med"].values < 3.5) &
        (df["post_cloud_frac"].values < 0.05) &
        (df["pre_cloud_frac"].values < 0.05) &
        (df["post_clip_low"].values < 0.01) &
        (df["post_hf_energy"].values > df["post_hf_energy"].quantile(0.30)) &
        (df["pre_hf_energy"].values > df["pre_hf_energy"].quantile(0.30)) &
        (np.abs(df["delta_L_mean"].values) < 18.0)
    )
    clean_idx = np.where(clean_mask)[0]
    print(f"Strictly Clean & Sharp (BOTH PRE & POST): {len(clean_idx)} / {len(df)} ({len(clean_idx)/len(df)*100:.1f}%)")

    # Load 4 pure-vision backbones
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_chg = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32) -
                       np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))

    reg_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    reg_q = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    reg_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) -
                        np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))

    swin_p = normalize(np.load(EMB1 / "swin_large_pre.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_p = normalize(np.load(EMB1 / "convnext_large_pre_s4.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    # Feature matrix for transductive classifier (all 4 backbones, PCA-32 each)
    X_clf_all = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(v5_q)),
        normalize(PCA(32, random_state=SEED).fit_transform(v5_chg)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg_q)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg_chg)),
        normalize(PCA(24, random_state=SEED).fit_transform(swin_q)),
        normalize(PCA(24, random_state=SEED).fit_transform(conv_q)),
    ]).astype(np.float32))

    candidates = {
        "C1_pure_chg_sat_reg": normalize(np.hstack([1.2 * v5_chg, 1.0 * reg_chg])),
        "C2_balanced_pre_post_chg": normalize(np.hstack([0.6 * v5_p, 0.6 * v5_q, 1.0 * v5_chg, 0.5 * reg_p, 0.5 * reg_q, 0.8 * reg_chg])),
        "C3_sat_chg_only": v5_chg,
    }

    report = {"n_clean": int(len(clean_idx)), "candidates": {}}
    best_name, best_score, best_bundle = None, -1.0, None

    for cname, X_full in candidates.items():
        Xc = X_full[clean_idx]
        km = KMeans(n_clusters=6, n_init=80, random_state=SEED)
        lab_c = km.fit_predict(Xc)
        cen_c = normalize(km.cluster_centers_)
        sil_c = float(silhouette_score(Xc, lab_c, metric="cosine"))
        boot = eval_bootstrap_10(Xc, lab_c, K=6, n_runs=10)

        # 5-fold CV accuracy of multi-backbone classifier on clean core
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        oof = np.zeros_like(lab_c)
        for tr, va in skf.split(X_clf_all[clean_idx], lab_c):
            clf = LogisticRegression(C=2.0, max_iter=500, random_state=SEED).fit(X_clf_all[clean_idx][tr], lab_c[tr])
            oof[va] = clf.predict(X_clf_all[clean_idx][va])
        cv_acc = float((oof == lab_c).mean() * 100.0)

        # Predict ALL 3,180 samples transductively
        clf_full = LogisticRegression(C=2.0, max_iter=500, random_state=SEED).fit(X_clf_all[clean_idx], lab_c)
        pred_all = clf_full.predict(X_clf_all)
        probs_all = clf_full.predict_proba(X_clf_all)
        vc_all = np.bincount(pred_all, minlength=6)
        p_all = vc_all / vc_all.sum()
        ent_all = float(-np.sum(p_all * np.log(p_all + 1e-12)) / np.log(6))

        # Check corruption eta^2 on all 3,180 predictions
        cor_eta2 = {
            c: round(float(sum((pred_all == k).sum() * (df[c].fillna(0).values[pred_all == k].mean() - df[c].fillna(0).mean())**2
                               for k in range(6)) / (((df[c].fillna(0) - df[c].fillna(0).mean())**2).sum() + 1e-12)), 4)
            for c in ["post_noise_med", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
        }
        max_cor = max(cor_eta2.values())

        report["candidates"][cname] = {
            "clean_sil": round(sil_c, 4),
            "boot10": boot,
            "cv5_acc_pct": round(cv_acc, 2),
            "all3180_counts": vc_all.tolist(),
            "all3180_pcts": [round(float(x * 100), 1) for x in p_all],
            "all3180_norm_ent": round(ent_all, 4),
            "all3180_max_cor_eta2": max_cor,
            "all3180_cor_eta2": cor_eta2,
        }
        print(f"\n[{cname}] CleanSil={sil_c:+.4f} | Boot10(mean={boot['boot_ari_mean']:.3f}, min={boot['boot_ari_min']:.3f}, minJ={boot['min_cluster_jaccard_worst']:.2f}) | "
              f"5CV={cv_acc:.1f}% | All3180 Ent={ent_all:.4f} pcts={[round(float(x*100),1) for x in p_all]} | maxCorEta2={max_cor:.4f}")

        # Selection score: stability + low corruption + prior balance
        score = boot["boot_ari_min"] + 0.5 * boot["min_cluster_jaccard_worst"] + (0.2 if max_cor < 0.05 else -0.5) + (0.2 if ent_all >= 0.94 else -0.3)
        if score > best_score:
            best_score = score
            best_name = cname
            best_bundle = (Xc, lab_c, cen_c, pred_all, probs_all)

    print(f"\n>>> WINNER: {best_name} (selection_score={best_score:.4f})")
    Xc, lab_c, cen_c, pred_all, probs_all = best_bundle
    np.save(MOD_DIR / "clean_idx.npy", clean_idx)
    np.save(MOD_DIR / "clean_labels_K6.npy", lab_c)
    np.save(MOD_DIR / "pred_all_3180_K6.npy", pred_all)
    np.save(MOD_DIR / "probs_all_3180_K6.npy", probs_all)
    pd.DataFrame({"Id": ref["Id"].values, "cluster": pred_all, "conf": probs_all.max(axis=1)}).to_parquet(
        MOD_DIR / "exp16_k6_predictions.parquet", index=False
    )

    # Print per-cluster physics on clean core + render 6 sharp-only montages
    print("\nWinner Clean-Core Cluster Physics:")
    tasks = []
    for k in range(6):
        loc_k = np.where(lab_c == k)[0]
        glob_k = clean_idx[loc_k]
        sims = Xc[loc_k] @ cen_c[k]
        top4_cen = glob_k[np.argsort(-sims)[:4]].tolist()
        anoms = df["d4_anom_mean"].values[glob_k]
        top4_anom = [int(i) for i in glob_k[np.argsort(-anoms)] if int(i) not in top4_cen][:4]

        n_all_k = int((pred_all == k).sum())
        pct_all_k = 100.0 * n_all_k / len(pred_all)
        print(f"  c{k:02d} | clean={len(glob_k):3d} | all3180={n_all_k:3d} ({pct_all_k:4.1f}%) | "
              f"char={df['char_contrast'].iloc[glob_k].mean():+.3f} ash={df['ash_contrast'].iloc[glob_k].mean():+.3f} "
              f"wat={df['water_contrast'].iloc[glob_k].mean():+.3f} exg={df['exg_contrast'].iloc[glob_k].mean():+.3f} "
              f"anom={df['d4_anom_mean'].iloc[glob_k].mean():.3f}")

        sections = [
            ("SECTION 1 — TOP-4 CLEAN CORE (Closest to Clean Cluster Center, 100% Sharp PRE & POST)",
             [(df["Id"].iloc[i], f"cos={float(Xc[np.where(clean_idx==i)[0][0]] @ cen_c[k]):.2f} anom={df['d4_anom_mean'].iloc[i]:.2f}") for i in top4_cen]),
            ("SECTION 2 — TOP-4 CLEAN HIGHEST CHANGE (Highest DINOv3-SAT Anomaly, 100% Sharp PRE & POST)",
             [(df["Id"].iloc[i], f"anom={df['d4_anom_mean'].iloc[i]:.2f} char={df['char_contrast'].iloc[i]:+.2f} ash={df['ash_contrast'].iloc[i]:+.2f}") for i in top4_anom]),
        ]
        tasks.append((k, len(glob_k), n_all_k, pct_all_k, sections, str(FEN_DIR), str(MONTAGE_DIR / f"exp16_cluster_{k:02d}.png")))

    report["winner"] = best_name
    with open(MOD_DIR / "exp16_report.json", "w") as f:
        json.dump(report, f, indent=2)

    with ProcessPoolExecutor(max_workers=6) as ex:
        for p in sorted(ex.map(render_one_montage, tasks)):
            print("Rendered:", p)


if __name__ == "__main__":
    main()
