"""Smallest checks that fail if the core logic breaks. Run: python test_app.py"""
import numpy as np
from airs_app import model as M
from airs_app.features import features, home_camera, NAMES

# file names -> exercise and label
assert M.parse("GKR_13_a1") == ("GKR_13", "a1") and M.label("a1") == "a"
assert M.parse("GKR_09_2") == ("GKR_09", "correct2") and M.label("correct2") == "correct"
assert M.parse("TKR_03") == ("TKR_03", "correct")

# a synthetic seated person (pixels, y down), moving the right knee over time
rng = np.random.default_rng(0)
T = 40
base = np.zeros((17, 2))
base[[5, 6]] = [200, 100]; base[[11, 12]] = [200, 250]; base[[7, 8]] = [230, 170]; base[[9, 10]] = [260, 220]
base[[13, 14]] = [330, 220]; base[[15, 16]] = [450, 260]; base[0] = [190, 60]
kp = np.repeat(base[None], T, 0)
kp[:, 14, 1] -= 40 * np.sin(np.linspace(0, np.pi, T))
F = features(kp)

# the same movement filmed closer, shifted, and from the other side gives the same features
d = dict(kp=kp.astype(np.float32), conf=np.ones((T, 17), np.float32), size=np.array([640, 480]), fps=10)
moved = kp * 1.25 + [37, -20]
moved[..., 0] = 640 - moved[..., 0]
assert np.allclose(features(moved), F, atol=1e-3), np.abs(features(moved) - F).max(0)

# a camera tilt changes only the trunk tilt (by the tilt angle)
h, cam = home_camera(d, np.random.default_rng(3))
G = features(h["kp"].astype(float))
diff = np.abs(G - F).max(0)
assert diff[NAMES.index("trunk tilt")] <= abs(cam["tilt"]) + 1e-3
assert diff[:8].max() < 1e-3                      # joint angles unchanged

# DTW distance is zero for a pure time stretch, and the matcher picks the right video
w = np.ones(F.shape[1]) / (F.std(0) + 1)
assert M.distance(F, np.repeat(F, 2, 0), w) < 1e-3  # float error from the fast cost matrix
err = F.copy(); err[:, 0] += 25                   # left knee 25 degrees off
from airs_app.report import analyse
res = analyse("X", err + rng.normal(0, 0.5, err.shape), {"correct": F, "a": err}, dict(w=w, noise=np.ones(len(w))))
assert res["verdict"] == "a" and res["explanation"]["top"][0]["feature"] == "left knee angle"

# a portrait phone clip (stored landscape with a 90 degree flag) is decoded upright, not squashed
import subprocess, tempfile, os
from airs_app import pose
with tempfile.TemporaryDirectory() as t:
    src = os.path.join(t, "flag.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5", "-t", "1",
                    "-c:v", "libx264", src], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", src, "-c", "copy", src + ".mp4"], check=True)
    fr = next(iter(pose.frames(src + ".mp4", fps=5, width=90)))
    assert fr.shape[:2] == (160, 90), fr.shape
# out-of-domain check: a real AIRS clip is "known", noise is not
from pathlib import Path
if Path("data/poses").exists():
    lib = M.load("data/poses")
    ex = sorted(lib)[0]; v = next(iter(lib[ex]))
    Q = lib[ex][v][len(lib[ex][v]) // 2:]
    assert M.nearest_known(Q, lib) <= M.OOD_THR
    noise = np.random.default_rng(5).normal(0, 3, (80, len(NAMES)))
    assert M.nearest_known(noise * np.concatenate([F for e in lib.values() for F in e.values()]).std(0), lib) > M.OOD_THR
print("all checks passed")
