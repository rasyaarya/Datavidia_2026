"""Pure-vision multi-modal disaster phenomenon classification pipeline.

Menggabungkan fitur DINOv2 (patch-level novelty & displacement attention + masked mean/CLS)
dan fitur perubahan spektral-spasial rotasi-invarian (tanpa prompt teks maupun label eksternal).
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

CLASSES = ["Earthquake", "Explosion", "Fire", "Hurricane", "Tsunami", "Volcano"]

# Pemetaan sub-cluster murni (pada km24 tersimpan) hasil inspeksi prototipe visual & profil fisik -> 6 fenomena
CORE_SUBCLUSTER_MAP = {
    # Earthquake: area urban padat dengan kerusakan struktural tersebar
    1: "Earthquake",
    12: "Earthquake",
    22: "Earthquake",
    # Explosion: area urban/industri dengan konsentrasi anomali radial puncak tertinggi
    5: "Explosion",
    9: "Explosion",
    17: "Explosion",
    # Fire: bekas terbakar gelap/hangus, hilangnya vegetasi & titik api/asap
    2: "Fire",
    8: "Fire",
    18: "Fire",
    # Hurricane: kawasan suburban/kanal dengan kerusakan pohon & atap tersebar
    11: "Hurricane",
    14: "Hurricane",
    # Tsunami: garis pantai/laut & sapuan puing/lumpur pesisir ekstrem (Palu/pantai)
    0: "Tsunami",
    3: "Tsunami",
    7: "Tsunami",
    # Volcano: selimut abu vulkanik kelabu/halus menutupi lereng & vegetasi
    4: "Volcano",
    10: "Volcano",
    13: "Volcano",
    19: "Volcano",
}


class ResidualMLP(nn.Module):
    """MLP 2-blok dengan LayerNorm dan Dropout untuk klasifikasi multi-fitur."""

    def __init__(self, in_dim: int, hidden: int = 256, n_classes: int = 6, dropout: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res(h)
        return self.head(h)


def load_raw_features(feat_dir: str = "datavidia-2/features"):
    pz = np.load(os.path.join(feat_dir, "dinov2_patch140.npz"))
    dz = np.load(os.path.join(feat_dir, "dinov2_b224.npz"))
    cz = np.load(os.path.join(feat_dir, "vision_clean_192.npz"))
    iv = np.load(os.path.join(feat_dir, "vision_invariant_192.npz"))

    ids = pz["ids"]
    assert np.array_equal(ids, dz["ids"]) and np.array_equal(ids, cz["ids"]) and np.array_equal(ids, iv["ids"])

    df_s = pd.DataFrame(pz["stats"], columns=pz["stat_names"])
    df_c = pd.DataFrame(cz["features"], columns=cz["names"])
    df_i = pd.DataFrame(iv["features"], columns=iv["names"])
    return ids, pz, dz, df_s, df_c, df_i


def build_feature_bundle(pz, dz, df_s, df_c, df_i, fit_objs=None):
    """Bangun ruang fitur deconfounded DINOv2 + fitur fisik-spasial terstandarisasi."""
    N_raw = np.hstack([
        df_c[["pre_is_gray", "pre_cloud", "pre_nodata", "pre_tint",
              "post_is_gray", "post_cloud", "post_nodata", "post_tint"]].values,
        df_s[["valid_patch_pre", "valid_patch_post"]].values,
    ])

    use_c = [c for c in df_c.columns if not any(x in c for x in ("nodata", "cloud", "is_gray", "tint"))]
    use_s = [c for c in df_s.columns if "valid_patch" not in c]
    use_i = [
        "tex_ratio_mean", "tex_ratio_q10", "tex_ratio_q90",
        "smooth_spots_frac", "rough_spots_frac", "dark_spots_frac",
        "bright_spots_frac", "lz_grad0_mean", "lz_grad_ratio",
    ]
    S_phys_raw = np.hstack([df_c[use_c].values, df_s[use_s].values, df_i[use_i].values])
    phys_names = use_c + use_s + use_i

    if fit_objs is None:
        fit_objs = {}
        n_scaler = StandardScaler().fit(N_raw)
        N_sc = n_scaler.transform(N_raw)
        fit_objs["n_scaler"] = n_scaler

        def fit_dc(name, X):
            Xn = normalize(X)
            reg = Ridge(alpha=10.0).fit(N_sc, Xn)
            fit_objs[f"dc_{name}"] = reg
            return normalize(Xn - reg.predict(N_sc))

        post_nov = fit_dc("post_nov", pz["post_nov"])
        pre_disp = fit_dc("pre_disp", pz["pre_disp"])
        post_mean = fit_dc("post_mean", pz["post_mean"])
        pre_mean = fit_dc("pre_mean", pz["pre_mean"])
        post_cls = fit_dc("post_cls", pz["post_cls"])
        pre_cls = fit_dc("pre_cls", pz["pre_cls"])
        p0_224 = fit_dc("p0_224", dz["pre"][:, 768:])
        p1_224 = fit_dc("p1_224", dz["post"][:, 768:])

        lo = np.quantile(S_phys_raw, 0.005, axis=0)
        hi = np.quantile(S_phys_raw, 0.995, axis=0)
        fit_objs["phys_lo"] = lo
        fit_objs["phys_hi"] = hi
        S_clip = np.clip(S_phys_raw, lo, hi)
        p_scaler = StandardScaler().fit(S_clip)
        fit_objs["p_scaler"] = p_scaler
        S_sc = p_scaler.transform(S_clip)
        fit_objs["pca_phys"] = PCA(20, random_state=42).fit(S_sc)
    else:
        N_sc = fit_objs["n_scaler"].transform(N_raw)

        def apply_dc(name, X):
            Xn = normalize(X)
            return normalize(Xn - fit_objs[f"dc_{name}"].predict(N_sc))

        post_nov = apply_dc("post_nov", pz["post_nov"])
        pre_disp = apply_dc("pre_disp", pz["pre_disp"])
        post_mean = apply_dc("post_mean", pz["post_mean"])
        pre_mean = apply_dc("pre_mean", pz["pre_mean"])
        post_cls = apply_dc("post_cls", pz["post_cls"])
        pre_cls = apply_dc("pre_cls", pz["pre_cls"])
        p0_224 = apply_dc("p0_224", dz["pre"][:, 768:])
        p1_224 = apply_dc("p1_224", dz["post"][:, 768:])

        S_clip = np.clip(S_phys_raw, fit_objs["phys_lo"], fit_objs["phys_hi"])
        S_sc = fit_objs["p_scaler"].transform(S_clip)

    orth_m = normalize(post_mean - (pre_mean * post_mean).sum(1, keepdims=True) * pre_mean)
    orth_c = normalize(post_cls - (pre_cls * post_cls).sum(1, keepdims=True) * pre_cls)
    diff_attn = normalize(post_nov - pre_disp)
    orth_224 = normalize(p1_224 - (p0_224 * p1_224).sum(1, keepdims=True) * p0_224)

    X_phys = normalize(fit_objs["pca_phys"].transform(S_sc))

    if "pca_pn" not in fit_objs:
        fit_objs["pca_pn"] = PCA(32, random_state=42).fit(post_nov)
        fit_objs["pca_om"] = PCA(32, random_state=42).fit(np.hstack([orth_m, 0.5 * orth_c, 0.5 * orth_224]))
        fit_objs["pca_da"] = PCA(32, random_state=42).fit(diff_attn)
        fit_objs["pca_pm"] = PCA(32, random_state=42).fit(np.hstack([post_mean, 0.5 * post_cls, 0.5 * p1_224]))

    X_pn = normalize(fit_objs["pca_pn"].transform(post_nov))
    X_om = normalize(fit_objs["pca_om"].transform(np.hstack([orth_m, 0.5 * orth_c, 0.5 * orth_224])))
    X_da = normalize(fit_objs["pca_da"].transform(diff_attn))
    X_pm = normalize(fit_objs["pca_pm"].transform(np.hstack([post_mean, 0.5 * post_cls, 0.5 * p1_224])))

    joint_raw = np.hstack([0.9 * X_pn, 0.9 * X_om, 0.6 * X_da, 0.4 * X_pm, 1.1 * X_phys])
    if "pca_joint" not in fit_objs:
        fit_objs["pca_joint"] = PCA(24, random_state=42).fit(joint_raw)
    X_cluster = normalize(fit_objs["pca_joint"].transform(joint_raw))

    # Matriks fitur lengkap untuk klasifikasi non-linear (GBDT & MLP/Logistic)
    # Berisi semua sub-PCA DINOv2 (128 dim) + seluruh fitur fisik & spasial (88 dim)
    X_clf = np.hstack([X_pn, X_om, X_da, X_pm, S_sc]).astype(np.float32)
    clf_names = (
        [f"pn_{i}" for i in range(32)]
        + [f"om_{i}" for i in range(32)]
        + [f"da_{i}" for i in range(32)]
        + [f"pm_{i}" for i in range(32)]
        + phys_names
    )
    return X_cluster, X_clf, clf_names, fit_objs


def train_mlp_fold(X_tr, y_tr, w_tr, X_va, y_va, seed: int = 42, epochs: int = 60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    model = ResidualMLP(X_tr.shape[1], hidden=224, n_classes=len(CLASSES), dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)

    ds = TensorDataset(
        torch.from_numpy(X_tr).float(),
        torch.from_numpy(y_tr).long(),
        torch.from_numpy(w_tr).float(),
    )
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    best_f1 = -1.0
    best_state = None
    X_va_t = torch.from_numpy(X_va).float()
    for _ in range(epochs):
        model.train()
        for bx, by, bw in dl:
            opt.zero_grad()
            loss = (ce(model(bx), by) * bw).mean()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_prob = torch.softmax(model(X_va_t), dim=1).numpy()
        f1 = f1_score(y_va, va_prob.argmax(1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def train_pipeline(
    feat_dir: str = "datavidia-2/features",
    ckpt_dir: str = "datavidia-2/checkpoints",
    n_splits: int = 5,
    seed: int = 42,
    reuse_preprocessors: bool = True,
):
    os.makedirs(ckpt_dir, exist_ok=True)
    ids, pz, dz, df_s, df_c, df_i = load_raw_features(feat_dir)
    prep_path = os.path.join(ckpt_dir, "preprocessors.joblib")
    if reuse_preprocessors and os.path.exists(prep_path):
        fit_objs = joblib.load(prep_path)
        X_cluster, X_clf, clf_names, fit_objs = build_feature_bundle(pz, dz, df_s, df_c, df_i, fit_objs=fit_objs)
        km24 = fit_objs["km24"]
    else:
        X_cluster, X_clf, clf_names, fit_objs = build_feature_bundle(pz, dz, df_s, df_c, df_i)
        km24 = KMeans(24, n_init=40, random_state=seed).fit(X_cluster)
        fit_objs["km24"] = km24
    sub_labels = km24.labels_

    # Hitung jarak ke centroid sub-cluster masing-masing untuk memilih inti paling representatif
    dists = np.linalg.norm(X_cluster - km24.cluster_centers_[sub_labels], axis=1)
    clean_mask = (
        (df_c["pre_cloud"].values < 0.06)
        & (df_c["post_cloud"].values < 0.06)
        & (df_c["pre_is_gray"].values == 0)
        & (df_c["post_is_gray"].values == 0)
        & (df_c["pre_nodata"].values < 0.20)
        & (df_c["post_nodata"].values < 0.20)
    )

    core_idx = []
    core_y = []
    core_w = []
    c2i = {c: i for i, c in enumerate(CLASSES)}
    for sc, cname in CORE_SUBCLUSTER_MAP.items():
        m = np.where((sub_labels == sc) & clean_mask)[0]
        if len(m) == 0:
            continue
        # Ambil 85% terdekat ke centroid sub-cluster agar outlier batas tidak merusak inti
        thr = np.quantile(dists[m], 0.85)
        keep = m[dists[m] <= thr]
        d_norm = dists[keep] / (thr + 1e-6)
        w = 1.0 - 0.35 * d_norm
        core_idx.extend(keep.tolist())
        core_y.extend([c2i[cname]] * len(keep))
        core_w.extend(w.tolist())

    core_idx = np.array(core_idx)
    core_y = np.array(core_y)
    core_w = np.array(core_w, dtype=np.float32)

    print(f"Core clean samples: {len(core_idx)}/{len(ids)}")
    print("Core class counts:", {CLASSES[i]: int((core_y == i).sum()) for i in range(len(CLASSES))})

    # 2. Round 1: 5-Fold CV Ensemble (LightGBM + ResidualMLP + LogisticRegression) pada inti bersih
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_lgb = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)
    oof_mlp = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)
    oof_log = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)

    full_lgb = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)
    full_mlp = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)
    full_log = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)

    X_core = X_clf[core_idx]
    X_all_t = torch.from_numpy(X_clf).float()

    for fold, (tr, va) in enumerate(skf.split(X_core, core_y)):
        # LightGBM
        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(CLASSES),
            n_estimators=600,
            learning_rate=0.035,
            num_leaves=23,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed + fold,
            n_jobs=-1,
            verbose=-1,
        )
        gbm.fit(
            X_core[tr], core_y[tr],
            sample_weight=core_w[tr],
            eval_set=[(X_core[va], core_y[va])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_lgb[va] = gbm.predict_proba(X_core[va])
        full_lgb += gbm.predict_proba(X_clf) / n_splits

        # MLP
        mlp = train_mlp_fold(X_core[tr], core_y[tr], core_w[tr], X_core[va], core_y[va], seed=seed + fold)
        with torch.no_grad():
            oof_mlp[va] = torch.softmax(mlp(torch.from_numpy(X_core[va]).float()), dim=1).numpy()
            full_mlp += torch.softmax(mlp(X_all_t), dim=1).numpy() / n_splits

        # Logistic Regression
        lr = LogisticRegression(C=0.4, max_iter=1000, random_state=seed + fold)
        lr.fit(X_core[tr], core_y[tr], sample_weight=core_w[tr])
        oof_log[va] = lr.predict_proba(X_core[va])
        full_log += lr.predict_proba(X_clf) / n_splits

    oof_r1 = 0.40 * oof_lgb + 0.60 * oof_mlp
    print(
        f"Round-1 Core OOF Macro F1 -> LGB: {f1_score(core_y, oof_lgb.argmax(1), average='macro'):.4f}, "
        f"MLP: {f1_score(core_y, oof_mlp.argmax(1), average='macro'):.4f}, "
        f"LOG: {f1_score(core_y, oof_log.argmax(1), average='macro'):.4f}, "
        f"ENS: {f1_score(core_y, oof_r1.argmax(1), average='macro'):.4f}"
    )

    # 3. Round 2: Confidence-weighted self-training memperluas ke sampel non-inti yang berkeyakinan tinggi
    prob_r1_all = 0.40 * full_lgb + 0.60 * full_mlp
    is_core = np.zeros(len(ids), dtype=bool)
    is_core[core_idx] = True

    sorted_p = np.sort(prob_r1_all, axis=1)[:, ::-1]
    margin = sorted_p[:, 0] - sorted_p[:, 1]
    pseudo_mask = (~is_core) & (sorted_p[:, 0] >= 0.72) & (margin >= 0.35)
    pseudo_idx = np.where(pseudo_mask)[0]
    pseudo_y = prob_r1_all[pseudo_idx].argmax(1)
    pseudo_w = (0.55 * sorted_p[pseudo_idx, 0]).astype(np.float32)

    print(f"Round-2 pseudo-labeled expansion: +{len(pseudo_idx)} samples (total train={len(core_idx)+len(pseudo_idx)})")

    # 5-fold CV dievaluasi tetap pada core_idx agar perbandingan jujur & bebas kebocoran
    oof2_lgb = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)
    oof2_mlp = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)
    oof2_log = np.zeros((len(core_idx), len(CLASSES)), dtype=np.float32)

    full2_lgb = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)
    full2_mlp = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)
    full2_log = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)

    X_ps = X_clf[pseudo_idx]

    models_bundle = {"lgb": [], "mlp_states": [], "log": []}

    for fold, (tr, va) in enumerate(skf.split(X_core, core_y)):
        X_tr_aug = np.vstack([X_core[tr], X_ps]) if len(pseudo_idx) > 0 else X_core[tr]
        y_tr_aug = np.concatenate([core_y[tr], pseudo_y]) if len(pseudo_idx) > 0 else core_y[tr]
        w_tr_aug = np.concatenate([core_w[tr], pseudo_w]) if len(pseudo_idx) > 0 else core_w[tr]

        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(CLASSES),
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=23,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed + 100 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        gbm.fit(
            X_tr_aug, y_tr_aug,
            sample_weight=w_tr_aug,
            eval_set=[(X_core[va], core_y[va])],
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        oof2_lgb[va] = gbm.predict_proba(X_core[va])
        full2_lgb += gbm.predict_proba(X_clf) / n_splits
        models_bundle["lgb"].append(gbm)

        mlp = train_mlp_fold(X_tr_aug, y_tr_aug, w_tr_aug, X_core[va], core_y[va], seed=seed + 100 + fold)
        with torch.no_grad():
            oof2_mlp[va] = torch.softmax(mlp(torch.from_numpy(X_core[va]).float()), dim=1).numpy()
            full2_mlp += torch.softmax(mlp(X_all_t), dim=1).numpy() / n_splits
        models_bundle["mlp_states"].append({k: v.cpu() for k, v in mlp.state_dict().items()})

        lr = LogisticRegression(C=0.4, max_iter=1000, random_state=seed + 100 + fold)
        lr.fit(X_tr_aug, y_tr_aug, sample_weight=w_tr_aug)
        oof2_log[va] = lr.predict_proba(X_core[va])
        full2_log += lr.predict_proba(X_clf) / n_splits
        models_bundle["log"].append(lr)

    oof_r2 = 0.40 * oof2_lgb + 0.60 * oof2_mlp
    print(
        f"Round-2 Core OOF Macro F1 -> LGB: {f1_score(core_y, oof2_lgb.argmax(1), average='macro'):.4f}, "
        f"MLP: {f1_score(core_y, oof2_mlp.argmax(1), average='macro'):.4f}, "
        f"LOG: {f1_score(core_y, oof2_log.argmax(1), average='macro'):.4f}, "
        f"ENS: {f1_score(core_y, oof_r2.argmax(1), average='macro'):.4f}"
    )
    print("\nOOF Classification Report (Core):\n", classification_report(core_y, oof_r2.argmax(1), target_names=CLASSES, digits=4))

    prob_final = 0.40 * full2_lgb + 0.60 * full2_mlp
    pred_idx = prob_final.argmax(1)
    pred_labels = [CLASSES[i] for i in pred_idx]
    print("Full dataset (3,180) predicted distribution:", pd.Series(pred_labels).value_counts().to_dict())

    # Simpan semua artefak model & preprocessor agar notebook dapat melakukan inferensi tanpa latih ulang
    joblib.dump(fit_objs, os.path.join(ckpt_dir, "preprocessors.joblib"))
    joblib.dump({"lgb": models_bundle["lgb"], "log": models_bundle["log"], "clf_names": clf_names, "classes": CLASSES}, os.path.join(ckpt_dir, "tabular_ensemble.joblib"))
    torch.save({"in_dim": X_clf.shape[1], "hidden": 224, "n_classes": len(CLASSES), "states": models_bundle["mlp_states"]}, os.path.join(ckpt_dir, "residual_mlp_ensemble.pt"))
    meta = {
        "classes": CLASSES,
        "core_count": int(len(core_idx)),
        "pseudo_count": int(len(pseudo_idx)),
        "oof_macro_f1_r1": float(f1_score(core_y, oof_r1.argmax(1), average="macro")),
        "oof_macro_f1_r2": float(f1_score(core_y, oof_r2.argmax(1), average="macro")),
        "full_counts": {k: int(v) for k, v in pd.Series(pred_labels).value_counts().items()},
    }
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return ids, prob_final, pred_labels, meta


def run_inference(
    feat_dir: str = "datavidia-2/features",
    ckpt_dir: str = "datavidia-2/checkpoints",
    sample_sub_path: str = "datavidia-2/data/Task-2/sample_submission.csv",
    out_sub_path: str = "datavidia-2/submission.csv",
):
    """Jalankan inferensi penuh dari checkpoint tersimpan tanpa melatih ulang model."""
    ids, pz, dz, df_s, df_c, df_i = load_raw_features(feat_dir)
    fit_objs = joblib.load(os.path.join(ckpt_dir, "preprocessors.joblib"))
    tab = joblib.load(os.path.join(ckpt_dir, "tabular_ensemble.joblib"))
    mlp_ckpt = torch.load(os.path.join(ckpt_dir, "residual_mlp_ensemble.pt"), map_location="cpu", weights_only=True)

    _, X_clf, _, _ = build_feature_bundle(pz, dz, df_s, df_c, df_i, fit_objs=fit_objs)
    n_folds = len(tab["lgb"])
    p_lgb = np.mean([m.predict_proba(X_clf) for m in tab["lgb"]], axis=0)
    p_log = np.mean([m.predict_proba(X_clf) for m in tab["log"]], axis=0)

    X_t = torch.from_numpy(X_clf).float()
    p_mlp = np.zeros_like(p_lgb)
    for st in mlp_ckpt["states"]:
        net = ResidualMLP(mlp_ckpt["in_dim"], hidden=mlp_ckpt["hidden"], n_classes=mlp_ckpt["n_classes"])
        net.load_state_dict(st)
        net.eval()
        with torch.no_grad():
            p_mlp += torch.softmax(net(X_t), dim=1).numpy() / len(mlp_ckpt["states"])

    prob = 0.40 * p_lgb + 0.60 * p_mlp
    classes = tab["classes"]
    pred_map = {sid: classes[i] for sid, i in zip(ids, prob.argmax(1))}

    sub = pd.read_csv(sample_sub_path)
    sub["Phenomenon"] = sub["Id"].map(pred_map)
    assert sub["Phenomenon"].isna().sum() == 0
    sub.to_csv(out_sub_path, index=False)
    return sub, prob


if __name__ == "__main__":
    train_pipeline()
