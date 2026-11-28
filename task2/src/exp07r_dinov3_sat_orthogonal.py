#!/usr/bin/env python3
"""
EXP-07R — DINOv3-SAT + Cross-Backbone Multi-View CCA + Confounder-Orthogonalized Representation.
Strictly tested against ALL Red-Team Hard Purity Gates:
  1. MD5 + finite + TTA-300 alignment verification of all 14 V4 files.
  2. Confounder Ridge R^2 audit (pre_edge_mean, delta_L_mean, post_cloud_frac vs V3 damage signals).
  3. Raw Cluster-Level TTA-300 Stability ARI (Clu-TTA-ARI, target > 0.85).
  4. Within-Cluster Physical Variance Ratio (WithinVar, target < 0.65).
  5. Top-4 Centroid vs Outer-50% Physical Class Flip Rate (was 60.7% in EXP-06!).
  6. Unbalanced OT 6-Class Mapping + V3 Same-Image Physical Diagonal Dominance.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from exp06_structural_reconstruction import compute_same_image_physical_scores, unbalanced_sinkhorn, fit_nystrom_spectral, CLASSES

SEED = 42
DATA = Path("/mnt/windows/datavidia_task2_data")
EMB1 = DATA / "embeddings_v1"
EMB2 = DATA / "embeddings_v2"
EMB3 = DATA / "embeddings_v3"
EMB4 = DATA / "embeddings_v4"
SUB_DIR = DATA / "submissions"
MOD_DIR = DATA / "models"


def verify_v4():
    m = json.loads((EMB4 / "extraction_v4_manifest.json").read_text())
    for fn, info in m["files"].items():
        p = EMB4 / fn
        assert p.exists(), f"Missing {fn}"
        assert hashlib.md5(p.read_bytes()).hexdigest() == info["md5"], f"MD5 fail {fn}"
        if fn.endswith(".npy"):
            assert np.isfinite(np.load(p)).all(), f"Non-finite {fn}"
    idx1 = np.load(EMB1 / "tta300_indices.npy")
    idx4 = np.load(EMB4 / "tta300_indices.npy")
    assert (idx1 == idx4).all()
    print(f"[PASS] All {len(m['files'])} V4 files verified 100% MD5 + finite + exact TTA-300 match.")
    return idx4


def cv_ridge_r2(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> float:
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    preds = np.zeros_like(y, dtype=np.float64)
    for tr, va in kf.split(X):
        m = Ridge(alpha=alpha).fit(X[tr], y[tr])
        preds[va] = m.predict(X[va])
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def orthogonalize_confounders(X: np.ndarray, X_tta: np.ndarray, C_mat: np.ndarray, alpha: float = 5.0, strength: float = 0.85):
    """
    Remove linear confounder subspace from X using Ridge regression.
    For OOS/TTA inference without needing confounder labels at test time, learn linear projection W_proj: X -> C_hat
    Wait: to be 100% leak-free & exact on TTA, we project out the learned confounder directions in X-space:
      1. Fit Ridge(X -> C_mat) to find the d_c directions in X that predict confounders C_mat.
      2. Orthonormalize those directions via QR -> Q (D x d_c).
      3. Project BOTH X and X_tta: X_orth = X - strength * (X @ Q) @ Q.T
    This requires ZERO physics/confounder features at inference/TTA time!
    """
    reg = Ridge(alpha=alpha).fit(X, C_mat)
    W = reg.coef_.T  # (D, d_c)
    Q, _ = np.linalg.qr(W)
    X_o = normalize(X - strength * ((X @ Q) @ Q.T))
    Xt_o = normalize(X_tta - strength * ((X_tta @ Q) @ Q.T))
    return X_o.astype(np.float32), Xt_o.astype(np.float32), Q


def audit_space_and_clusters(name: str, X: np.ndarray, X_tta: np.ndarray, tta_idx: np.ndarray,
                             phys_mat: np.ndarray, df_all: pd.DataFrame, K_list=(12, 20, 28)):
    print(f"\n{'='*95}\nSPACE AUDIT: {name} (shape={X.shape})\n{'='*95}")
    tta_cos = float((X[tta_idx] * X_tta).sum(axis=1).mean())
    r2_targets = ["pre_edge_mean", "delta_L_mean", "post_cloud_frac", "char_contrast", "ash_contrast", "water_contrast", "anom_core15"]
    r2s = {c: round(cv_ridge_r2(X, df_all[c].fillna(0.0).values), 3) for c in r2_targets}
    print(f"  TTA-300 mean cos={tta_cos:.4f} | 5-CV Ridge R2: {r2s}")

    # Global physical variance
    glob_var = float(phys_mat.var(axis=0).mean())

    best_rec = None
    for K in K_list:
        lab, soft, soft_t, sp_art = fit_nystrom_spectral(X, X_tta, K=K, n_neighbors=20, gamma=10.0)
        lab_t = soft_t.argmax(axis=1)
        clu_sil = float(silhouette_score(X, lab, metric="cosine"))
        clu_tta_ari = float(adjusted_rand_score(lab[tta_idx], lab_t))
        clu_tta_acc = float((lab[tta_idx] == lab_t).mean() * 100)

        # WithinVar + Top-4 vs Outer-50% flip rate + ambiguous cluster count
        w_vars = []
        flips = 0
        ambig = 0
        C_k = np.zeros((K, 6), dtype=np.float64)
        r_k = np.zeros(K, dtype=np.float64)
        for k in range(K):
            idx_k = np.where(lab == k)[0]
            r_k[k] = max(len(idx_k) / len(X), 1e-6)
            if len(idx_k) < 6:
                continue
            pk = phys_mat[idx_k]
            C_k[k] = pk.mean(axis=0)
            w_vars.append(float(pk.var(axis=0).mean()) * len(idx_k))

            # Centroid similarity inside cluster
            cent = normalize(X[idx_k].mean(axis=0, keepdims=True))
            sims = (X[idx_k] @ cent.T).ravel()
            ord_s = np.argsort(sims)[::-1]
            top4_cls = int(pk[ord_s[:4]].mean(axis=0).argmax())
            out50_cls = int(pk[ord_s[len(ord_s)//2:]].mean(axis=0).argmax())
            if top4_cls != out50_cls:
                flips += 1
            row = C_k[k]
            s_row = np.sort(row)
            if (s_row[-1] - s_row[-2]) < 0.25:
                ambig += 1

        within_var = float(sum(w_vars) / (len(X) * glob_var))
        r_k /= r_k.sum()
        C_std = (C_k - C_k.mean(axis=0, keepdims=True)) / (C_k.std(axis=0, keepdims=True) + 1e-8)

        # Unbalanced OT to 6 classes
        prior_soft = np.array([0.22, 0.08, 0.18, 0.20, 0.18, 0.14], dtype=np.float64)
        P_ub = unbalanced_sinkhorn(-C_std, r_k, prior_soft, reg=0.08, tau_c=0.35)
        Pck = P_ub / (P_ub.sum(axis=1, keepdims=True) + 1e-12)
        probs = (soft @ Pck).astype(np.float32)
        probs /= (probs.sum(axis=1, keepdims=True) + 1e-12)
        y6 = probs.argmax(axis=1)
        y6_t = (soft_t @ Pck).argmax(axis=1)
        cls_tta_ari = float(adjusted_rand_score(y6[tta_idx], y6_t))

        mat = np.zeros((6, 6))
        for i in range(6):
            m = y6 == i
            mat[i] = phys_mat[m].mean(axis=0) if m.sum() > 0 else 0.0
        diag_mean = float(np.diag(mat).mean())
        top1 = int(sum((mat[i] > mat[i, i]).sum() == 0 for i in range(6)))

        print(f"  K={K:2d} | Clu-Sil={clu_sil:+.4f} | Clu-TTA-ARI={clu_tta_ari:.4f} ({clu_tta_acc:4.1f}%) | "
              f"WithinVar={within_var:.3f} | Top4-Out50 Flips={flips:2d}/{K} ({flips/K*100:4.1f}%) | Ambig={ambig:2d}/{K} | "
              f"6Cls-TTA-ARI={cls_tta_ari:.4f} | PhysDiag={diag_mean:+.3f} ({top1}/6)")

        rec = {
            "space": name, "K": K, "clu_sil": clu_sil, "clu_tta_ari": clu_tta_ari,
            "within_var": within_var, "flips": flips, "ambig": ambig,
            "cls_tta_ari": cls_tta_ari, "phys_diag": diag_mean, "top1": top1,
            "y6": y6, "probs": probs, "lab": lab, "sp_art": sp_art, "Pck": Pck,
        }
        if best_rec is None or (rec["top1"], rec["clu_tta_ari"] - rec["within_var"]) > (best_rec["top1"], best_rec["clu_tta_ari"] - best_rec["within_var"]):
            best_rec = rec
    return best_rec


def main():
    tta_idx = verify_v4()
    ref = pd.read_csv(DATA / "raw_task2" / "sample_submission.csv")
    phys_v2 = pd.read_parquet(DATA / "physics_v2.parquet")
    reg4_v2 = pd.read_parquet(EMB2 / "dinov2_reg4_vitl14_patch_v2.parquet")
    v3_phys = pd.read_parquet(EMB3 / "v3_same_image_masked_physics.parquet")
    df_all = phys_v2.merge(reg4_v2, on="Id").merge(v3_phys, on="Id")
    ps_v3 = compute_same_image_physical_scores(phys_v2, reg4_v2, v3_phys)
    phys_mat = ps_v3[[f"phys_{c}" for c in CLASSES]].values.astype(np.float64)

    # Load DINOv3-SAT
    sp = normalize(np.load(EMB4 / "sat_pre_cls.npy").astype(np.float32))
    sq = normalize(np.load(EMB4 / "sat_post_cls.npy").astype(np.float32))
    stp = normalize(np.load(EMB4 / "sat_tta300_pre_cls.npy").astype(np.float32))
    stq = normalize(np.load(EMB4 / "sat_tta300_post_cls.npy").astype(np.float32))

    simp = normalize(np.load(EMB4 / "sat_impact_top20.npy").astype(np.float32))
    stimp = normalize(np.load(EMB4 / "sat_tta300_impact_top20.npy").astype(np.float32))
    sbg = normalize(np.load(EMB4 / "sat_bg_bot50.npy").astype(np.float32))
    stbg = normalize(np.load(EMB4 / "sat_tta300_bg_bot50.npy").astype(np.float32))
    spm = normalize(np.load(EMB4 / "sat_pre_matched20.npy").astype(np.float32))
    stpm = normalize(np.load(EMB4 / "sat_tta300_pre_matched20.npy").astype(np.float32))

    # Load DINOv2-Reg4 + V3 Impact
    rp = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_pre_cls.npy").astype(np.float32))
    rq = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_post_cls.npy").astype(np.float32))
    rtp = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_tta300_pre_cls.npy").astype(np.float32))
    rtq = normalize(np.load(EMB2 / "dinov2_reg4_vitl14_tta300_post_cls.npy").astype(np.float32))
    rimp = normalize(np.load(EMB3 / "v3_impact_top20.npy").astype(np.float32))
    rtimp = normalize(np.load(EMB3 / "v3_tta300_impact_top20.npy").astype(np.float32))

    # 1. Pure DINOv3-SAT [post, 0.6*pre]
    pca_s = PCA(n_components=48, random_state=SEED).fit(np.vstack([sp, sq]))
    X_sat_glob = normalize(np.hstack([normalize(pca_s.transform(sq)), 0.6 * normalize(pca_s.transform(sp))]))
    Xt_sat_glob = normalize(np.hstack([normalize(pca_s.transform(stq)), 0.6 * normalize(pca_s.transform(stp))]))

    # 2. Pure DINOv3-SAT Change-Attended Impact (biome-debiased)
    s_deb = normalize(simp - 0.85 * (simp * sbg).sum(1, keepdims=True) * sbg)
    st_deb = normalize(stimp - 0.85 * (stimp * stbg).sum(1, keepdims=True) * stbg)
    pca_si = PCA(n_components=48, random_state=SEED).fit(simp)
    pca_sd = PCA(n_components=32, random_state=SEED).fit(s_deb)
    X_sat_imp = normalize(np.hstack([1.2 * normalize(pca_si.transform(simp)), 0.9 * normalize(pca_sd.transform(s_deb))]))
    Xt_sat_imp = normalize(np.hstack([1.2 * normalize(pca_si.transform(stimp)), 0.9 * normalize(pca_sd.transform(st_deb))]))

    # 3. Cross-Backbone Multi-View CCA (DINOv3-SAT <-> DINOv2-Reg4) — 100% self-supervised shared semantics!
    pca_r = PCA(n_components=48, random_state=SEED).fit(np.vstack([rp, rq]))
    X_reg_glob = normalize(np.hstack([normalize(pca_r.transform(rq)), 0.6 * normalize(pca_r.transform(rp))]))
    Xt_reg_glob = normalize(np.hstack([normalize(pca_r.transform(rtq)), 0.6 * normalize(pca_r.transform(rtp))]))
    cca = CCA(n_components=32, max_iter=500).fit(X_sat_glob, X_reg_glob)
    u_s, u_r = cca.transform(X_sat_glob, X_reg_glob)
    ut_s, ut_r = cca.transform(Xt_sat_glob, Xt_reg_glob)
    X_cca = normalize(np.hstack([normalize(u_s), normalize(u_r)]).astype(np.float32))
    Xt_cca = normalize(np.hstack([normalize(ut_s), normalize(ut_r)]).astype(np.float32))

    # 4. Confounder-Orthogonalized (DINOv3-SAT + DINOv2-Reg4 + Impact)
    X_joint = normalize(np.hstack([1.2 * X_sat_glob, 0.9 * X_sat_imp, 1.0 * X_reg_glob]).astype(np.float32))
    Xt_joint = normalize(np.hstack([1.2 * Xt_sat_glob, 0.9 * Xt_sat_imp, 1.0 * Xt_reg_glob]).astype(np.float32))
    conf_cols = ["pre_edge_mean", "pre_L_mean", "delta_L_mean", "post_cloud_frac", "pre_cloud_frac"]
    C_mat = StandardScaler().fit_transform(df_all[conf_cols].fillna(0.0).values)
    X_orth, Xt_orth, Q_orth = orthogonalize_confounders(X_joint, Xt_joint, C_mat, alpha=5.0, strength=0.95)

    # Run strict Red-Team Gate Audit on all 4 spaces
    r1 = audit_space_and_clusters("1_DINOv3_SAT_Global", X_sat_glob, Xt_sat_glob, tta_idx, phys_mat, df_all)
    r2 = audit_space_and_clusters("2_DINOv3_SAT_ChangeAttended", X_sat_imp, Xt_sat_imp, tta_idx, phys_mat, df_all)
    r3 = audit_space_and_clusters("3_CrossBackbone_CCA_SAT_Reg4", X_cca, Xt_cca, tta_idx, phys_mat, df_all)
    r4 = audit_space_and_clusters("4_Confounder_Orthogonalized_SAT_Reg4", X_orth, Xt_orth, tta_idx, phys_mat, df_all)

    # Save best candidate from V4 for inspection (no submit)
    best = max([r1, r2, r3, r4], key=lambda r: (r["top1"], r["clu_tta_ari"] - r["within_var"]))
    out_csv = SUB_DIR / "exp07r_dinov3_sat_best.csv"
    pd.DataFrame({"Id": ref["Id"], "Phenomenon": [CLASSES[i] for i in best["y6"]]}).to_csv(out_csv, index=False)
    print(f"\n[BEST SPACE] {best['space']} (K={best['K']}) -> saved {out_csv.name} | MD5={hashlib.md5(out_csv.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
