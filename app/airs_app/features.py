"""2D body-relative features from COCO keypoints, cleaning, and repetition splitting.

Same idea as airs-geom (angles and body-scaled positions instead of pixels), adapted to a
single camera: a person who sits closer to the camera, or a bit to the left, gives the same
features.
"""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

# COCO keypoint indices
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHI, RHI, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16

ANGLES = {  # name: (a, b, c) -> angle at b
    "left knee": (LHI, LKN, LAN), "right knee": (RHI, RKN, RAN),
    "left hip": (LSH, LHI, LKN), "right hip": (RSH, RHI, RKN),
    "left elbow": (LSH, LEL, LWR), "right elbow": (RSH, REL, RWR),
    "left shoulder": (LHI, LSH, LEL), "right shoulder": (RHI, RSH, REL),
}
POINTS = {"left wrist": LWR, "right wrist": RWR, "left knee": LKN, "right knee": RKN,
          "left ankle": LAN, "right ankle": RAN}

NAMES = ([f"{k} angle" for k in ANGLES] + ["trunk tilt"] +
         [f"{k} {ax}" for k in POINTS for ax in ("forward", "height")])
UNITS = ["deg"] * (len(ANGLES) + 1) + ["% torso"] * (2 * len(POINTS))
# plain-language region for each feature, used in explanations
REGION = (["left leg", "right leg", "left leg", "right leg", "left arm", "right arm", "left arm",
           "right arm", "trunk"] + ["left arm"] * 2 + ["right arm"] * 2 + ["left leg"] * 2 +
          ["right leg"] * 2 + ["left leg"] * 2 + ["right leg"] * 2)


def clean(kp, conf, thr=0.3):
    """Drop low-confidence points, fill gaps over time, light smoothing. Returns (T,17,2)."""
    x = kp.astype(float).copy()
    x[conf < thr] = np.nan
    T = len(x)
    t = np.arange(T)
    for j in range(17):
        for d in range(2):
            v = x[:, j, d]
            ok = ~np.isnan(v)
            if ok.sum() >= 2:
                x[:, j, d] = np.interp(t, t[ok], v[ok])
            elif ok.sum() == 1:
                x[:, j, d] = v[ok][0]
    if T >= 5:
        x = median_filter(x, size=(3, 1, 1), mode="nearest")
        x = uniform_filter1d(x, 3, axis=0, mode="nearest")
    return x


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def features(x):
    """x: cleaned (T,17,2) pixels (y down). Returns (T, len(NAMES))."""
    hip = (x[:, LHI] + x[:, RHI]) / 2
    sh = (x[:, LSH] + x[:, RSH]) / 2
    torso = np.linalg.norm(sh - hip, axis=-1, keepdims=True) + 1e-6
    up = (sh - hip) / torso                                    # body "up" in the image
    # "forward": perpendicular to up, pointing to the side the feet are on (stable per video)
    fwd = np.stack([-up[:, 1], up[:, 0]], -1)
    feet = (x[:, LAN] + x[:, RAN]) / 2 - hip
    if np.nanmedian((feet * fwd).sum(-1)) < 0:
        fwd = -fwd
    cols = [_angle(x[:, a], x[:, b], x[:, c]) for a, b, c in ANGLES.values()]
    side = np.sign(np.nanmedian(feet[:, 0])) or 1.0           # which way the person faces
    cols.append(np.degrees(np.arctan2(side * (sh[:, 0] - hip[:, 0]), hip[:, 1] - sh[:, 1])))  # 0 = upright, + = toward feet
    for j in POINTS.values():
        r = (x[:, j] - hip) / torso
        cols += [(r * fwd).sum(-1) * 100, (r * up).sum(-1) * 100]
    return np.nan_to_num(np.stack(cols, -1))


def from_pose(d):
    return features(clean(d["kp"], d["conf"]))


def segment(F, fps=10, min_rep_s=2.0):
    """Split a feature sequence into repetitions using the main motion component.

    Returns a list of (start, end) frame ranges. Falls back to the whole clip if fewer than
    two clear repetitions are found.
    """
    T = len(F)
    if T < 2 * fps * min_rep_s:
        return [(0, T)]
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    s = uniform_filter1d(Z @ vt[0], max(3, fps // 2), mode="nearest")
    best = None
    for sig in (s, -s):  # the active phase can be a peak or a valley of the component
        pk, pr = find_peaks(sig, distance=int(min_rep_s * fps), prominence=0.8 * s.std())
        if len(pk) >= 2 and (best is None or pr["prominences"].mean() > best[1]):
            best = (pk, pr["prominences"].mean(), sig)
    if best is None:
        return [(0, T)]
    pk, _, sig = best
    cuts = [0] + [int(a + np.argmin(sig[a:b])) for a, b in zip(pk[:-1], pk[1:])] + [T]
    reps = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= fps * min_rep_s * 0.75]
    return reps or [(0, T)]


def home_camera(d, rng):
    """Same movement seen by a different phone: other distance, slight tilt, maybe other side.
    Returns a new pose dict and the settings used."""
    kp = d["kp"].astype(float).copy()
    W, H = d["size"]
    c = np.array([W / 2, H / 2])
    s = rng.uniform(0.7, 1.3)
    deg = rng.uniform(-8, 8)
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    kp = (kp - c) @ R.T * s + c
    mirror = bool(rng.random() < 0.5)
    if mirror:
        kp[..., 0] = W - kp[..., 0]          # filmed from the other side
    return dict(d, kp=kp.astype(np.float32)), dict(scale=s, tilt=deg, other_side=mirror)


def slice_pose(d, a, b):
    return dict(d, kp=d["kp"][a:b], conf=d["conf"][a:b])
