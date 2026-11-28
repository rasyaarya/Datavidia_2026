#!/usr/bin/env python3
"""
EXP-16B: Class-Balanced Iterative Transductive Self-Training Ensemble (LogReg + SVC-RBF + LGBM)
         built strictly on EXP-16's verified 235 Clean-Core K=6 + FAQ #7 human naming.

Anti-Collapse Safeguards (lessons from REFLECTIONS.md):
  1. Features are OOF-Ridge deconfounded against synthetic corruptions (noise, cloud, border, delta_L)
     so pseudo-labels never chase corruption strata.
  2. Strict 3-model unanimity (LogReg == SVC-RBF == LGBM) + high confidence (>= 0.70) required
     to admit a pseudo-label in each round.
  3. Class-balanced cap per round (at most top-M most confident per class) so majority classes
     cannot swallow minority classes (Explosion/Tsunami).
  4. Verified against EXP-16 on: 5-fold Clean-Core Macro F1, Gate 5 Prior Sanity, maxCorEta2 < 0.05,
     and verify_submission.py.

Compliance: 100% FAQ #5 (transductive pseudo-labeling) & FAQ #7 (human cluster naming).
SEED = 42 deterministic.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import f1_score, adjusted_rand_score

sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/src")
sys.path.insert(0, "/home/rasyaarya/lomba/datavidia/Datavidia_2026/task2/tests")
from metrics_v2 import SEED, DATA, EMB1, EMB2, EMB3, EMB5, anova_eta2
from verify_submission import verify_submission

MOD16 = DATA / "models" / "exp16_cleancore_k6"
OUT_DIR = DATA / "models" / "exp16b_selftrain_ensemble"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_PATH = DATA / "submissions" / "exp16b_selftrain_ens_faq7.csv"

CLUSTER_TO_CLASS = {
    0: "Volcano",
    1: "Hurricane",
    2: "Explosion",
    3: "Fire",
    4: "Tsunami",
    5: "Earthquake",
}


def oof_ridge_deconfound(X: np.ndarray, C: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=SEED)
    X_hat = np.zeros_like(X)
    for tr, va in kf.split(X):
        X_hat[va] = Ridge(alpha=alpha).fit(C[tr], X[tr]).predict(C[va])
    return normalize(X - X_hat).astype(np.float32)


def fit_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray):
    lr = LogisticRegression(C=2.0, max_iter=500, random_state=SEED)
    lr.fit(X_tr, y_tr, sample_weight=w_tr)

    svc = SVC(C=2.0, kernel="rbf", probability=True, random_state=SEED)
    svc.fit(X_tr, y_tr, sample_weight=w_tr)

    gbm = lgb.LGBMClassifier(
        objective="multiclass", num_class=6, n_estimators=120,
        learning_rate=0.05, num_leaves=15, min_child_samples=12,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    gbm.fit(X_tr, y_tr, sample_weight=w_tr)
    return lr, svc, gbm


def predict_ensemble(models, X: np.ndarray):
    lr, svc, gbm = models
    p_lr = lr.predict_proba(X)
    p_svc = svc.predict_proba(X)
    p_gbm = gbm.predict_proba(X)
    p_ens = 0.40 * p_lr + 0.35 * p_svc + 0.25 * p_gbm
    unanimous = (p_lr.argmax(1) == p_svc.argmax(1)) & (p_lr.argmax(1) == p_gbm.argmax(1))
    return p_ens, unanimous


def main():
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    p2 = pd.read_parquet(DATA / "physics_v2.parquet")
    v3 = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    st5 = pd.read_parquet(EMB5 / "sat_d4_512_patch_stats.parquet")
    df = ref[["Id"]].merge(p2, on="Id").merge(v3, on="Id").merge(st5, on="Id")

    clean_idx = np.load(MOD16 / "clean_idx.npy")
    lab_c = np.load(MOD16 / "clean_labels_K6.npy")
    exp16_pred = np.load(MOD16 / "pred_all_3180_K6.npy")

    # Build 4-backbone multi-view feature matrix (deconfounded gently against 4 synthetic corruptions)
    v5_p = normalize(np.load(EMB5 / "sat_d4_512_pre_cls.npy").astype(np.float32))
    v5_q = normalize(np.load(EMB5 / "sat_d4_512_post_cls.npy").astype(np.float32))
    v5_chg = normalize(np.load(EMB5 / "sat_d4_512_impact_top20.npy").astype(np.float32) -
                       np.load(EMB5 / "sat_d4_512_pre_matched20.npy").astype(np.float32))
    reg_p = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    reg_q = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    reg_chg = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32) -
                        np.load(EMB3 / "v3_pre_matched20.npy").astype(np.float32))
    swin_q = normalize(np.load(EMB1 / "swin_large_post.npy").astype(np.float32))
    conv_q = normalize(np.load(EMB1 / "convnext_large_post_s4.npy").astype(np.float32))

    X_raw = normalize(np.hstack([
        normalize(PCA(32, random_state=SEED).fit_transform(v5_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(v5_q)),
        1.3 * normalize(PCA(32, random_state=SEED).fit_transform(v5_chg)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg_p)),
        normalize(PCA(32, random_state=SEED).fit_transform(reg_q)),
        1.1 * normalize(PCA(32, random_state=SEED).fit_transform(reg_chg)),
        0.7 * normalize(PCA(24, random_state=SEED).fit_transform(swin_q)),
        0.7 * normalize(PCA(24, random_state=SEED).fit_transform(conv_q)),
    ]).astype(np.float32))

    cor_cols = ["post_noise_med", "pre_noise_med", "post_clip_low", "post_cloud_frac", "pre_cloud_frac", "delta_L_mean"]
    C_cor = StandardScaler().fit_transform(df[cor_cols].fillna(0.0).values)
    X_all = oof_ridge_deconfound(X_raw, C_cor, alpha=50.0)

    # 1. Strict 5-fold CV on Clean-Core (comparing EXP-16 LogReg vs EXP-16B Ensemble)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_lr = np.zeros_like(lab_c)
    oof_ens = np.zeros_like(lab_c)
    for tr, va in skf.split(X_all[clean_idx], lab_c):
        lr_base = LogisticRegression(C=2.0, max_iter=500, random_state=SEED).fit(X_all[clean_idx][tr], lab_c[tr])
        oof_lr[va] = lr_base.predict(X_all[clean_idx][va])
        mods = fit_ensemble(X_all[clean_idx][tr], lab_c[tr], np.ones(len(tr)))
        p_va, _ = predict_ensemble(mods, X_all[clean_idx][va])
        oof_ens[va] = p_va.argmax(1)

    f1_lr = float(f1_score(lab_c, oof_lr, average="macro"))
    f1_ens = float(f1_score(lab_c, oof_ens, average="macro"))
    print(f"5-Fold Clean-Core Macro F1: LogReg={f1_lr:.4f} | Ensemble(LR+SVC+LGBM)={f1_ens:.4f}")

    # 2. Iterative Class-Balanced Transductive Self-Training (3 rounds)
    labeled_mask = np.zeros(len(df), dtype=bool)
    labeled_mask[clean_idx] = True
    y_train_all = np.full(len(df), -1, dtype=int)
    y_train_all[clean_idx] = lab_c
    w_train_all = np.zeros(len(df), dtype=np.float64)
    w_train_all[clean_idx] = 1.0

    round_logs = []
    for rnd, (conf_thr, per_class_cap, pseudo_w) in enumerate([(0.72, 60, 0.50), (0.68, 90, 0.45), (0.65, 120, 0.40)], start=1):
        tr_idx = np.where(labeled_mask)[0]
        mods = fit_ensemble(X_all[tr_idx], y_train_all[tr_idx], w_train_all[tr_idx])
        p_all, unan = predict_ensemble(mods, X_all)
        pred_all = p_all.argmax(1)
        conf_all = p_all.max(1)

        # Admit ONLY unlabeled, 3/3 unanimous, high-confidence, class-balanced samples
        added = 0
        for k in range(6):
            cand = np.where((~labeled_mask) & unan & (pred_all == k) & (conf_all >= conf_thr))[0]
            if len(cand) > 0:
                order = cand[np.argsort(-conf_all[cand])][:per_class_cap]
                labeled_mask[order] = True
                y_train_all[order] = k
                w_train_all[order] = pseudo_w * conf_all[order]
                added += len(order)
        round_logs.append({"round": rnd, "added": int(added), "total_labeled": int(labeled_mask.sum())})
        print(f"  Round {rnd}: added={added:4d} unanimous class-balanced pseudo-labels | total_labeled={labeled_mask.sum()}/3180")

    # Final fit on Clean-Core + admitted high-confidence pseudo-labels
    tr_idx = np.where(labeled_mask)[0]
    final_mods = fit_ensemble(X_all[tr_idx], y_train_all[tr_idx], w_train_all[tr_idx])
    p_final, unan_final = predict_ensemble(final_mods, X_all)
    pred_final = p_final.argmax(1)

    # Audit final predictions
    vc = np.bincount(pred_final, minlength=6)
    probs = vc / vc.sum()
    ent = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(6))
    cor_eta2 = {c: round(anova_eta2(df[c].fillna(0).values, pred_final), 4)
                for c in ["post_noise_med", "post_clip_low", "post_cloud_frac", "delta_L_mean"]}
    max_cor = max(cor_eta2.values())
    ari_vs_16 = float(adjusted_rand_score(exp16_pred, pred_final))
    clean_keep = float((pred_final[clean_idx] == lab_c).mean() * 100.0)
    unan_rate = float(unan_final.mean() * 100.0)

    print(f"\n=== EXP-16B Final Audit (3,180 samples) ===")
    print(f"  Clean-Core retention = {clean_keep:.1f}% | 3-Model Unanimity = {unan_rate:.1f}% | ARI vs EXP-16 = {ari_vs_16:.4f}")
    print(f"  Gate 5 NormEnt = {ent:.4f} (>=0.94) | pcts = {[round(float(x*100),1) for x in probs]}")
    print(f"  maxCorEta2 = {max_cor:.4f} (<0.05) | {cor_eta2}")

    # Save & verify submission
    sub = pd.DataFrame({
        "Id": ref["Id"].values,
        "Phenomenon": [CLUSTER_TO_CLASS[int(c)] for c in pred_final],
    })
    sub.to_csv(SUB_PATH, index=False)
    info = verify_submission(SUB_PATH)

    report = {
        "cv5_clean_macro_f1_lr": round(f1_lr, 4),
        "cv5_clean_macro_f1_ens": round(f1_ens, 4),
        "rounds": round_logs,
        "clean_core_retention_pct": round(clean_keep, 2),
        "unanimity_pct": round(unan_rate, 2),
        "ari_vs_exp16": round(ari_vs_16, 4),
        "norm_entropy": round(ent, 4),
        "class_pcts": {CLUSTER_TO_CLASS[k]: round(float(probs[k] * 100), 2) for k in range(6)},
        "max_cor_eta2": max_cor,
        "cor_eta2": cor_eta2,
        "md5": info["md5"],
    }
    with open(OUT_DIR / "exp16b_report.json", "w") as f:
        json.dump(report, f, indent=2)
    np.save(OUT_DIR / "pred_final_3180.npy", pred_final)
    np.save(OUT_DIR / "probs_final_3180.npy", p_final)
    print(f"Saved & verified: {SUB_PATH} (MD5={info['md5']})")


if __name__ == "__main__":
    main()
