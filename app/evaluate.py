"""Train and evaluate the error recogniser on the AIRS videos, and save the final model.

python evaluate.py data/poses
Writes results/metrics.json, results/per_exercise.csv, results/takes.csv, models/airs_model.json
"""
import sys, json, csv, time
from pathlib import Path
import numpy as np
from airs_app import model as M
from airs_app.features import clean, NAMES, home_camera

POSES = Path(sys.argv[1] if len(sys.argv) > 1 else "data/poses")
OUT = Path("results"); OUT.mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
t0 = time.time()

geo = M.load(POSES)
exercises = sorted(geo)


# Baseline, AIRS-style: keypoint positions in pixels, centred on the hips, no angles, no scaling.
def raw(d):
    x = clean(d["kp"], d["conf"])[:, 5:17]            # body joints (no face points)
    hip = (x[:, 6] + x[:, 7]) / 2
    return (x - hip[:, None]).reshape(len(x), -1)


rng = np.random.default_rng(42)
base, base_h, geo_h = {}, {}, {}
for f in sorted(POSES.glob("*.npz")):
    ex, var = M.parse(f.stem)
    d = dict(np.load(f))
    h, _ = home_camera(d, rng)
    base.setdefault(ex, {})[var] = raw(d)
    base_h.setdefault(ex, {})[var] = raw(h)
    geo_h.setdefault(ex, {})[var] = M.from_pose(h)

scale = M.global_scale(geo)
methods = {
    "baseline: raw keypoints (AIRS-style)": (base, base_h, lambda ex: np.ones(24) / M.global_scale(base).mean()),
    "geometry features, equal weights": (geo, geo_h, lambda ex: 1 / scale),
    "geometry features, learned weights": (geo, geo_h, lambda ex: M.learn_weights(geo, [e for e in exercises if e != ex], scale)),
}

metrics, per_ex = {}, {}
WCACHE = {}
for name, (data, data_h, wf0) in methods.items():
    wf = lambda ex, wf0=wf0, name=name: WCACHE.setdefault((name, ex), wf0(ex))
    same = M.eval_halves(data, wf)
    rows = M.eval_halves(data, wf, query=data_h)          # main test: home camera
    takes = M.eval_takes(data, wf)
    metrics[name] = dict(same_recording=M.summarise(same), home_camera=M.summarise(rows),
                         takes=M.summarise(takes) if takes else None,
                         GKR=M.summarise([r for r in rows if r["ex"].startswith("GKR")]),
                         TKR=M.summarise([r for r in rows if r["ex"].startswith("TKR")]))
    for r in rows:
        per_ex.setdefault(r["ex"], {}).setdefault(name, []).append(r["true"] == r["pred"])
    if name.endswith("learned weights"):
        with open(OUT / "takes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["ex", "query", "true", "pred", "nearest", "n"])
            w.writeheader(); w.writerows(takes)
    print(f"{name}\n  same   {metrics[name]['same_recording']}\n  home   {metrics[name]['home_camera']}\n  takes  {metrics[name]['takes']}", flush=True)

with open(OUT / "per_exercise.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["exercise", "videos"] + list(methods))
    for ex in exercises:
        w.writerow([ex, len(geo[ex])] + [f"{np.mean(per_ex[ex][m]):.2f}" if ex in per_ex else "" for m in methods])

# Final model: weights from all exercises, plus the typical within-video variation per feature.
# The app uses the weighting that won the cross-validated home-camera test.
eq, lw = (metrics[k]["home_camera"]["top1"] for k in ("geometry features, equal weights", "geometry features, learned weights"))
w_learned = M.learn_weights(geo, exercises, scale)
w_all = w_learned if lw > eq else 1 / scale
metrics["app_uses"] = "learned weights" if lw > eq else "equal weights"
noise = np.sqrt(np.mean([((F[:len(F)//2].mean(0) - F[len(F)//2:].mean(0)) ** 2) / 2
                         for ex in geo.values() for F in ex.values()], 0)) + 1e-3
json.dump(dict(features=NAMES, weights=w_all.tolist(), noise=noise.tolist(), scale=scale.tolist(),
               trained_on=len(exercises), videos=sum(len(v) for v in geo.values())),
          open("models/airs_model.json", "w"), indent=1)
metrics["videos"] = sum(len(v) for v in geo.values())
metrics["exercises"] = len(exercises)
metrics["learned_feature_weights"] = dict(sorted(zip(NAMES, (w_learned * scale).round(3).tolist()), key=lambda t: -t[1]))
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=1)
print("done in", round(time.time() - t0), "s")
