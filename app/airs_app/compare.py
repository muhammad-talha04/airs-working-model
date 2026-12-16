"""Rep-against-rep comparison with a per-body-part deviation track, for drawing where a movement goes wrong.
Everything runs at 5 frames per second (AIRS poses are 10 fps and are subsampled)."""
import json
from pathlib import Path
import numpy as np
from .features import REGION, NAMES, segment
from .model import dtw, _cost

REGIONS = ["left arm", "right arm", "left leg", "right leg", "trunk"]
_IDX = {r: [i for i, g in enumerate(REGION) if g == r] for r in REGIONS}
_M = json.loads((Path(__file__).resolve().parent.parent / "models" / "airs_model.json").read_text())
W = np.array(_M["weights"]); NOISE = np.array(_M["noise"])


def deviation(ref, clip, w=W, noise=NOISE):
    """Align clip to ref; return ref frame for each clip frame and a (T_clip, 5) z-score per body part."""
    C = _cost(ref * w, clip * w)
    pi, pj = dtw(C)
    z = np.abs(clip[pj] - ref[pi]) / noise
    zr = np.stack([z[:, _IDX[r]].mean(1) for r in REGIONS], 1)
    out = np.zeros((len(clip), len(REGIONS))); ref_for = np.zeros(len(clip), int)
    for k, j in enumerate(pj):
        out[j] = np.maximum(out[j], zr[k]); ref_for[j] = pi[k]
    if len(out) >= 3:                                   # light smoothing so a single noisy frame does not flash
        out = (np.vstack([out[:1], out[:-1]]) + out + np.vstack([out[1:], out[-1:]])) / 3
    return ref_for, out


def score(region_z):
    """One number per repetition: how far the worst body part stays from the correct movement (75th pct over time)."""
    return float(np.percentile(region_z.max(1), 75))


def reps(F, fps=5):
    return segment(F, fps=fps, min_rep_s=1.5)


_SWAP = [NAMES.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in NAMES]
_RSWAP = [REGIONS.index(r.replace("left", "#").replace("right", "left").replace("#", "right")) for r in REGIONS]


def best_side(ref, clip):
    """Compare as filmed and with left/right swapped (exercise done with the other leg or arm); keep the closer one.
    Returned body-part columns always refer to the clip's own left and right."""
    rf, z = deviation(ref, clip)
    rf2, z2 = deviation(ref, clip[:, _SWAP])
    if score(z2) < score(z):
        return rf2, z2[:, _RSWAP], True
    return rf, z, False


def swap_words(s):
    """Turn 'left' into 'right' and back, for sentences written about a mirrored comparison."""
    return s.replace("left", "#").replace("right", "left").replace("#", "right")
