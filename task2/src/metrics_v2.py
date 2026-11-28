#!/usr/bin/env python3
"""
Scorecard V2 (metrics_v2.py) — Final Audited Unsupervised Evaluation Suite for Datavidia 11.0 Task 2.
Synthesized by Coordinator from 4 independent fresh-context audits (M1 Goodhart, M2 Change-Signal,
M3 Geometry, M4 Free-Thinking First-Principles).

DROPPED permanently (proven circular / anti-correlated with LB):
  - PhysDiag / Phys-Top1 (V1/V2/V3)
  - Own-space Silhouette, own-space Cohesion, own-space DBI
  - Raw post_* "disaster material preservation" R^2 (97-99% unchanged background)
  - Linear-only Ridge R^2 artifact gates
  - WithinVar (<0.65) and Top4-Out50 RGB flips
  - TTA-300 rot90+flip as a ranking metric (vacuous on D4 pooling)

ACTIVE 6 HARD GATES (Scorecard V2.1 — hardened after EXP-13B red-team audit):
  1. BC-CNR >= 1.20 & wb_chg_eta2 >= 0.10 & BiomeNMI <= 0.15 & PRE_ONLY 5-CV ARI <= 0.20
     + Embedding Signal Floor: positive kNN-15w R^2 on char_contrast, ash_contrast, exg_contrast, d4_anom_mean
     + Clean-only kNN@15 overlap >= 0.65 vs RawChg (prevents semantic scrambling)
  2. LOBO_MeanLift >= 3.50 (K=24) / >= 2.00 (K=6) across 4 independent change-residual backbones
  3. Nonlinear Artifact Ceiling (two-sided anti-homophily guard):
     max(Ridge, kNN-15w, RF) R^2 < 0.15 across all 5 corruptions,
     0.45 <= SVC-RBF ROC-AUC(noise > 4.5) <= 0.65,
     0.90 <= kNN-20 Homophily <= 1.50x, Cluster ANOVA eta^2 < 0.05
  4. 80%-Subsample Bootstrap ARI >= 0.72 (10 runs, min ARI >= 0.72, min Jaccard >= 0.40)
  5. Macro-F1 Prior Sanity (6-class): 16% <= Eq% <= 28%, Min >= 5%, Max <= 28%, NormEnt >= 0.94
  6. FAQ-#7 Montage Exemplar Consistency (for K>6): NearestEx_Acc >= 40% & positive cosine margin in >=2 indep. backbones
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.cluster import KMeans

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB2 = DATA / "embeddings_v2"
EMB3 = DATA / "embeddings_v3"
EMB5 = DATA / "embeddings_v5"
CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]


def anova_eta2(y: np.ndarray, labels: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    mu = y.mean()
    sst = np.sum((y - mu) ** 2) + 1e-12
    ssb = 0.0
    for k in np.unique(labels):
        m = labels == k
        if m.sum() > 0:
            ssb += m.sum() * (y[m].mean() - mu) ** 2
    return float(ssb / sst)


def eval_nonlinear_confounders(X: np.ndarray, df_meta: pd.DataFrame) -> dict:
    """Gate 3: Nonlinear kNN-15w R^2 + SVC-RBF noise AUC + kNN-20 Homophily."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]:
        y = df_meta[col].fillna(0.0).values.astype(np.float64)
        p_lin = np.zeros_like(y)
        p_knn = np.zeros_like(y)
        for tr, va in kf.split(X):
            p_lin[va] = Ridge(alpha=10.0).fit(X[tr], y[tr]).predict(X[va])
            p_knn[va] = KNeighborsRegressor(n_neighbors=15, metric="cosine", weights="distance").fit(X[tr], y[tr]).predict(X[va])
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        out[col] = {
            "ridge_r2": round(float(1.0 - np.sum((y - p_lin) ** 2) / ss_tot), 4),
            "knn15w_r2": round(float(1.0 - np.sum((y - p_knn) ** 2) / ss_tot), 4),
        }

    # Binary noisy > 4.5 SVC-RBF AUC
    y_bin = (df_meta["post_noise_med"].values > 4.5).astype(int)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    probs = np.zeros(len(y_bin), dtype=np.float64)
    for tr, va in skf.split(X, y_bin):
        clf = SVC(kernel="rbf", C=1.0, probability=False, random_state=SEED).fit(X[tr], y_bin[tr])
        probs[va] = clf.decision_function(X[va])
    out["svc_rbf_noise_auc"] = round(float(roc_auc_score(y_bin, probs)), 4)

    # kNN-20 Homophily Ratio
    nn = NearestNeighbors(n_neighbors=21, metric="cosine").fit(X)
    _, idxs = nn.kneighbors(X)
    nb_noisy = y_bin[idxs[:, 1:]].mean(axis=1)
    hom = float(nb_noisy[y_bin == 1].mean() / (nb_noisy[y_bin == 0].mean() + 1e-8))
    out["knn20_noise_homophily"] = round(hom, 3)
    return out


def eval_lobo_change_lift(labels: np.ndarray, change_spaces: dict[str, np.ndarray], k: int = 15) -> dict:
    """Gate 2: Leave-One-Backbone-Out top-k cosine kNN label-agreement lift over random chance."""
    vc = pd.Series(labels).value_counts(normalize=True).values
    chance = float(np.sum(vc ** 2))
    lifts = {}
    for name, X in change_spaces.items():
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
        _, idxs = nn.kneighbors(X)
        same = (labels[idxs[:, 1:]] == labels[:, None]).mean()
        lifts[name] = round(float(same / (chance + 1e-12)), 3)
    lifts["mean_lift"] = round(float(np.mean(list(lifts.values()))), 3)
    return lifts


def eval_bc_cnr(labels: np.ndarray, biome_ids: np.ndarray, df_meta: pd.DataFrame) -> dict:
    """Gate 1: Biome-Controlled Change-to-Nuisance Ratio (BC-CNR) + BiomeNMI."""
    chg_cols = ["char_contrast", "ash_contrast", "water_contrast", "exg_contrast",
                "d4_anom_mean", "d4_anom_r_gyr", "d4_anom_core15", "d4_delta_disp"]
    cor_cols = ["post_noise_med", "blur_post_low_hf", "post_clip_low", "post_cloud_frac", "delta_L_mean"]
    chg_etas, cor_etas = [], []
    for b in np.unique(biome_ids):
        mb = biome_ids == b
        if mb.sum() < 30:
            continue
        lb = labels[mb]
        if len(np.unique(lb)) < 2:
            continue
        chg_etas.append(np.mean([anova_eta2(df_meta.loc[mb, c].fillna(0).values, lb) for c in chg_cols]))
        cor_etas.append(np.mean([anova_eta2(df_meta.loc[mb, c].fillna(0).values, lb) for c in cor_cols]))
    wb_chg = float(np.mean(chg_etas))
    wb_cor = float(np.mean(cor_etas)) + 1e-8
    return {
        "biome_nmi": round(float(normalized_mutual_info_score(biome_ids, labels)), 4),
        "wb_chg_eta2": round(wb_chg, 4),
        "wb_cor_eta2": round(wb_cor, 4),
        "bc_cnr": round(float(wb_chg / wb_cor), 3),
    }


def eval_pre_only_blindness(labels: np.ndarray, X_pre: np.ndarray) -> dict:
    """Gate 1b: 5-CV LogisticRegression predicting cluster/class labels from PRE.JPG alone."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    preds = np.zeros_like(labels)
    for tr, va in skf.split(X_pre, labels):
        preds[va] = LogisticRegression(C=1.0, max_iter=300, random_state=SEED).fit(X_pre[tr], labels[tr]).predict(X_pre[va])
    return {
        "pre_only_acc": round(float((preds == labels).mean() * 100), 2),
        "pre_only_ari": round(float(adjusted_rand_score(labels, preds)), 4),
    }


def eval_signal_floor(X: np.ndarray, df_meta: pd.DataFrame) -> dict:
    """Gate 1c (V2.1): 5-fold kNN-15w R^2 on core physical disaster change signals."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    out = {}
    for col in ["char_contrast", "ash_contrast", "water_contrast", "exg_contrast", "d4_anom_mean", "d4_anom_r_gyr"]:
        y = df_meta[col].fillna(0.0).values.astype(np.float64)
        pred = np.zeros_like(y)
        for tr, va in kf.split(X):
            pred[va] = KNeighborsRegressor(n_neighbors=15, metric="cosine", weights="distance").fit(X[tr], y[tr]).predict(X[va])
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        out[col] = round(float(1.0 - np.sum((y - pred) ** 2) / ss_tot), 4)
    return out


def eval_clean_knn_overlap(X_ref: np.ndarray, X_cand: np.ndarray, clean_mask: np.ndarray, k: int = 15) -> float:
    """Gate 1d (V2.1): Mean top-k neighbor overlap on strictly CLEAN images (prevents semantic scrambling)."""
    Xr = X_ref[clean_mask]
    Xc = X_cand[clean_mask]
    nb_r = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Xr).kneighbors(Xr, return_distance=False)[:, 1:]
    nb_c = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
    ov = [len(set(nb_r[i]).intersection(nb_c[i])) / float(k) for i in range(len(Xr))]
    return round(float(np.mean(ov)), 4)


if __name__ == "__main__":
    print("Scorecard V2.1 (metrics_v2.py) ready.")
