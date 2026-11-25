"""Konstanta & util bersama untuk eksperimen (jalankan dari folder datavidia-1/)."""
import json, os
import numpy as np, polars as pl
from sklearn.metrics import f1_score

D = "/home/hilal/.cache/kagglehub/competitions/task-1-datavidia-11-0/Task-1-Datavidia-11.0"
META = json.load(open("models/meta.json"))
BASE_FEATS = META["features"]; BASE_CATS = set(META["categorical"]); CLASSES = META["classes"]; K = len(CLASSES)
NOISE8 = ["kota_asal", "kota_tujuan", "skor_prioritas_kirim", "indeks_rute_sekunder", "faktor_muatan_internal",
          "varian_cuaca_rute", "indeks_waktu_proses", "skor_kualitas_cek"]
FEAT_CACHE = "cache/features.parquet"
GROUP_DIR = "cache/groups"
EXP_LOG = "experiments.csv"

def macro_f1(y, p):
    return f1_score(y, p, average="macro")

def encode_y(s):
    return s.replace_strict({c: i for i, c in enumerate(CLASSES)}).to_numpy()

def to_matrix(df, feats, cats):
    cols = []
    for c in feats:
        s = df[c]
        if c in cats:
            s = s.cast(pl.String).cast(pl.Categorical).to_physical()
        cols.append(s.cast(pl.Float32).to_numpy())
    return np.column_stack(cols)

def fit_class_mult(P, y, iters=3, grid=np.linspace(0.5, 2.0, 31)):
    """Koordinat-ascent pengali kelas untuk macro-F1."""
    w = np.ones(P.shape[1])
    best = macro_f1(y, (P * w).argmax(1))
    for _ in range(iters):
        for k in range(P.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = macro_f1(y, (P * w2).argmax(1))
                if s > best + 1e-6: best, w = s, w2
    return w, best

def log_exp(row):
    import csv, datetime
    new = not os.path.exists(EXP_LOG)
    row = {"tanggal": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), **row}
    cols = ["id", "tanggal", "deskripsi", "cv_random", "cv_group", "lb", "catatan"]
    with open(EXP_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new: w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})
