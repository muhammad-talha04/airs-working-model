"""Experiments: AIRS baseline (DTW + whole-body RMSE) vs. AIRS + geometry layer.

Usage: python experiments.py <UI-PRMD root>
Writes results/results.json and figures in results/.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from fastdtw import fastdtw
from airs_geom.features import vicon_features, FEATURES
from airs_geom.align import rmse_score, feature_score

ROOT = Path(sys.argv[1])
OUT = Path("results"); OUT.mkdir(exist_ok=True)
MOVES = ["Deep squat", "Hurdle step", "Inline lunge", "Side lunge", "Sit to stand",
         "Active straight leg raise", "Shoulder abduction", "Shoulder extension",
         "Shoulder int./ext. rotation", "Shoulder scaption"]
SCALE = np.ones(len(FEATURES))          # degrees and % leg length are treated alike
rng = np.random.default_rng(7)


def load(m, s, e, inc=False):
    d = "Incorrect Segmented Movements" if inc else "Segmented Movements"
    p = ROOT / d / "Vicon/Positions" / f"m{m:02d}_s{s:02d}_e{e:02d}_positions{'_inc' if inc else ''}.txt"
    return np.loadtxt(p, delimiter=",").reshape(-1, 39, 3) if p.exists() else None


def centred(x):
    return x - x.mean(1, keepdims=True)


DATA = {}
for m in range(1, 11):
    for s in range(1, 11):
        for inc in (False, True):
            for e in range(1, 11):
                x = load(m, s, e, inc)
                if x is not None:
                    DATA[m, s, e, inc] = (x, vicon_features(x))
print("loaded", len(DATA), "repetitions", flush=True)


def evaluate(ref_subject, transform=None):
    """Score every test rep against a reference; returns per-exercise AUCs and raw rows."""
    rows = []
    for m in range(1, 11):
        for s in range(1, 11):
            rs = ref_subject(s)
            if (m, rs, 1, False) not in DATA:
                continue
            rx, rf = DATA[m, rs, 1, False]
            for (mm, ss, e, inc), (x, f) in DATA.items():
                if mm != m or ss != s or (not inc and e == 1 and rs == s):
                    continue
                if transform is not None:
                    x = transform(x); f = vicon_features(x)
                r, *_ = rmse_score(centred(rx), centred(x))
                g, dev, *_ = feature_score(rf, f, SCALE)
                rows.append(dict(m=m, s=s, e=e, inc=int(inc), rmse=float(r), geom=float(g)))
    auc = {}
    for m in range(1, 11):
        rr = [r for r in rows if r["m"] == m]
        y = [r["inc"] for r in rr]
        auc[MOVES[m - 1]] = dict(rmse=roc_auc_score(y, [r["rmse"] for r in rr]),
                                 geom=roc_auc_score(y, [r["geom"] for r in rr]))
    mean = {k: float(np.mean([v[k] for v in auc.values()])) for k in ("rmse", "geom")}
    return auc, mean, rows


def body_change(x, deg=15, scale=0.9, shift=(93, -40, 0)):
    """Same movement, different person placement: turned, smaller body, standing elsewhere."""
    th = np.radians(deg)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    c = x.mean((0, 1))
    return (x - c) @ Rz.T * scale + c + np.array(shift)


R = {}
t = time.time()
R["same_subject"] = evaluate(lambda s: s)[:2]
print("E1 same-subject", R["same_subject"][1], flush=True)
R["therapist_reference"] = evaluate(lambda s: s % 10 + 1)[:2]
print("E2 cross-subject (therapist) reference", R["therapist_reference"][1], flush=True)
R["placement_change"] = evaluate(lambda s: s, transform=body_change)[:2]
print("E3 same subject, turned 15 deg / 90% size", R["placement_change"][1], flush=True)

# --- E4/E5: subtle synthetic errors, plus localisation -----------------------
LAT = None


def lean(x, deg):
    """Tilt the upper body forward by deg about the pelvis (z up, forward from hips)."""
    pel = x[:, [23, 24, 25, 26]].mean(1, keepdims=True)
    lat = x[:, 23] - x[:, 24]; lat[:, 2] = 0
    lat /= np.linalg.norm(lat, axis=-1, keepdims=True)
    y = x.copy()
    th = np.radians(deg)
    for t_ in range(len(x)):
        k = lat[t_]; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        up = x[t_, :, 2] > pel[t_, 0, 2]
        y[t_, up] = (x[t_, up] - pel[t_, 0]) @ Rm.T + pel[t_, 0]
    return y


def knee_drift(x, mm):
    """Push side-A knee markers inward (towards the other leg) by mm: a valgus-like error."""
    lat = x[:, 23] - x[:, 24]; lat[:, 2] = 0
    lat /= np.linalg.norm(lat, axis=-1, keepdims=True)
    y = x.copy()
    y[:, [27, 28, 29]] -= lat[:, None] * mm
    return y


def subtle(kind, amounts, fn, target):
    out = {}
    for a in amounts:
        y, sr, sg, hit = [], [], [], []
        for m in range(1, 11):
            for s in range(1, 11):
                if (m, s, 1, False) not in DATA:
                    continue
                rx, rf = DATA[m, s, 1, False]
                for e in range(2, 11):
                    if (m, s, e, False) not in DATA:
                        continue
                    x, f = DATA[m, s, e, False]
                    for lab, xx in ((0, x), (1, fn(x, a))):
                        ff = f if lab == 0 else vicon_features(xx)
                        r, *_ = rmse_score(centred(rx), centred(xx))
                        g, dev, *_ = feature_score(rf, ff, SCALE)
                        y.append(lab); sr.append(r); sg.append(g)
                        if lab == 1:
                            base = feature_score(rf, f, SCALE)[1]
                            hit.append(FEATURES[int(np.argmax(dev - base))] == target)
        out[a] = dict(rmse=roc_auc_score(y, sr), geom=roc_auc_score(y, sg), localised=float(np.mean(hit)))
        print(kind, a, out[a], flush=True)
    return out


R["subtle_lean_deg"] = subtle("lean", [1, 2, 3, 5], lean, "trunk_tilt")
R["subtle_knee_in_mm"] = subtle("knee", [10, 20, 30, 40], knee_drift, "knee_in_A")

# --- E6: FastDTW (used by AIRS) vs exact DTW ---------------------------------
from airs_geom.align import pairwise, dtw_path
ys, ex, fa, te, tf = [], [], [], 0.0, 0.0
for m in range(1, 11):
    for s in range(1, 11):
        if (m, s, 1, False) not in DATA:
            continue
        rx = centred(DATA[m, s, 1, False][0]).reshape(-1, 117)
        for (mm, ss, e, inc), (x, _) in DATA.items():
            if mm != m or ss != s or (not inc and e == 1):
                continue
            xx = centred(x).reshape(-1, 117)
            t0 = time.perf_counter(); C = pairwise(rx, xx) / np.sqrt(39); pi, pj = dtw_path(C)
            ex.append(C[pi, pj].mean()); te += time.perf_counter() - t0
            t0 = time.perf_counter(); _, path = fastdtw(rx, xx, radius=1, dist=2)
            p = np.array(path); fa.append((np.linalg.norm(rx[p[:, 0]] - xx[p[:, 1]], axis=1) / np.sqrt(39)).mean())
            tf += time.perf_counter() - t0
            ys.append(int(inc))
ex, fa = np.array(ex), np.array(fa)
R["fastdtw_vs_exact"] = dict(auc_exact=roc_auc_score(ys, ex), auc_fast=roc_auc_score(ys, fa),
                            cost_overestimate_pct=float(np.median((fa - ex) / ex) * 100),
                            ms_exact=te / len(ys) * 1000, ms_fast=tf / len(ys) * 1000)
print("E6", R["fastdtw_vs_exact"], flush=True)

json.dump(R, open(OUT / "results.json", "w"), indent=1, default=float)
print("done in", round(time.time() - t), "s")
