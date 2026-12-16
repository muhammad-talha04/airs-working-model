"""Error recognition for AIRS exercise videos.

For one exercise we have the therapist's correct video plus one video per acted error.
A new clip is compared (DTW over weighted body features) with each of them; the closest
one is the verdict: "correct" or "error <letter>". Feature weights are learned across
exercises: a feature counts more when it separates the videos of an exercise and is
stable within a video (signal over noise).
"""
import re, json
from pathlib import Path
import numpy as np
from numba import njit
from .features import NAMES, UNITS, REGION, from_pose

N = len(NAMES)


@njit(cache=True)
def dtw(cost):
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, k = n, m, 0
    pi = np.empty(n + m, np.int64); pj = np.empty(n + m, np.int64)
    while i > 0 and j > 0:
        pi[k] = i - 1; pj[k] = j - 1; k += 1
        a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
        if a <= b and a <= c:
            i -= 1; j -= 1
        elif b <= c:
            i -= 1
        else:
            j -= 1
    return pi[:k][::-1], pj[:k][::-1]


def _cost(a, b):
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def distance(A, B, w):
    """Mean weighted distance along the DTW path between two feature sequences."""
    a, b = A * w, B * w
    C = _cost(a, b)
    pi, pj = dtw(C)
    return float(C[pi, pj].mean())


# ---------------------------------------------------------------- data handling
NAME_RE = re.compile(r"^(GKR|TKR)_(\d+)(?:_(.+))?$")


def parse(stem):
    """'GKR_13_a1' -> ('GKR_13', 'a1');  'GKR_01' -> ('GKR_01', 'correct')."""
    m = NAME_RE.match(stem)
    ex, var = f"{m[1]}_{m[2]}", (m[3] or "correct")
    if re.fullmatch(r"\d", var):          # GKR_09_1, _2: separate correct takes
        var = "correct" + var
    return ex, var


def label(var):
    """Class label: takes of the same thing share it (a1, a2 -> a; correct1 -> correct)."""
    return "correct" if var.startswith("correct") else re.sub(r"\d+$", "", var)


def load(pose_dir):
    data = {}
    for f in sorted(Path(pose_dir).glob("*.npz")):
        ex, var = parse(f.stem)
        data.setdefault(ex, {})[var] = from_pose(dict(np.load(f)))
    return data


# 95% of real AIRS clips are closer than this to their nearest AIRS reference
# (outside-tests/scripts/ood_physio_eval.py: first halves as references, 5 fps, global feature scale).
OOD_THR = 3.15


def nearest_known(qF, data):
    """Distance from a clip (10 fps features) to the closest AIRS reference, scored like the out-of-domain test."""
    gal = [G[: len(G) // 2] for G in (F[::2] for ex in data.values() for F in ex.values())]
    w = 1 / (np.concatenate(gal).std(0) + 1e-6)
    return min(distance(qF[::2], g, w) for g in gal)


def global_scale(data):
    allF = np.concatenate([F for ex in data.values() for F in ex.values()])
    return allF.std(0) + 1e-6


def learn_weights(data, exercises, scale):
    """Signal-over-noise weight per feature, pooled over `exercises`."""
    between, within = np.zeros(N), np.zeros(N)
    for ex in exercises:
        vids = list(data[ex].values())
        if len(vids) < 2:
            continue
        means = np.array([F.mean(0) for F in vids]) / scale
        between += means.var(0)
        for F in vids:
            h = len(F) // 2
            within += ((F[:h].mean(0) - F[h:].mean(0)) / scale) ** 2 / 2
    w = between / (within / max(1, len(exercises)) * len(exercises) + 1e-6)
    w = np.sqrt(w / w.mean())
    return w / scale


# ---------------------------------------------------------------- evaluation
def halves(F):
    h = len(F) // 2
    return F[:h], F[h:]


def eval_halves(data, weights_for, query=None):
    """Gallery = one half of every video of an exercise, query = the other half (both ways).
    weights_for(ex) -> weight vector learned WITHOUT that exercise.
    query: optional second dataset (same keys) to take the query halves from, e.g. the same
    videos seen through a different (simulated) home camera."""
    query = query or data
    rows = []
    for ex, vids in data.items():
        if len(vids) < 2:
            continue
        w = weights_for(ex)
        names = list(vids)
        H = {v: halves(vids[v]) for v in names}
        Q = {v: halves(query[ex][v]) for v in names}
        for q_half, g_half in ((0, 1), (1, 0)):
            for v in names:
                d = {g: distance(Q[v][q_half], H[g][g_half], w) for g in names}
                ranked = sorted(d, key=d.get)
                rows.append(dict(ex=ex, true=label(v), pred=label(ranked[0]),
                                 rank=[label(r) for r in ranked].index(label(v)) + 1,
                                 n=len(set(label(x) for x in names))))
    return rows


def eval_takes(data, weights_for):
    """Separate recordings: query a whole take, gallery = every other video of the exercise."""
    rows = []
    for ex, vids in data.items():
        for v in vids:
            lab = label(v)
            twins = [u for u in vids if u != v and label(u) == lab]
            # _1/_2 "correct" videos are different camera views or parts of the exercise,
            # not repeated takes, so only acted errors with several takes (a1, a2...) qualify.
            if not twins or lab == "correct" or v == lab:
                continue
            w = weights_for(ex)
            d = {g: distance(vids[v], vids[g], w) for g in vids if g != v}
            ranked = sorted(d, key=d.get)
            rows.append(dict(ex=ex, query=v, true=lab, pred=label(ranked[0]), nearest=ranked[0],
                             n=len(set(label(x) for x in vids))))
    return rows


def summarise(rows):
    acc = np.mean([r["true"] == r["pred"] for r in rows])
    top2 = np.mean([r.get("rank", 1 if r["true"] == r["pred"] else 3) <= 2 for r in rows])
    chance = np.mean([1 / r["n"] for r in rows])
    cor = [r for r in rows if r["true"] == "correct"]
    err = [r for r in rows if r["true"] != "correct"]
    spec = np.mean([r["pred"] == "correct" for r in cor]) if cor else float("nan")
    sens = np.mean([r["pred"] != "correct" for r in err]) if err else float("nan")
    return dict(n=len(rows), top1=float(acc), top2=float(top2), chance=float(chance),
                sensitivity=float(sens), specificity=float(spec))


# ---------------------------------------------------------------- explanation for one clip
def explain(ref, clip, w, noise, k=4):
    """Align `clip` to `ref`, find the most different moment and the features that differ most.

    noise: per-feature typical within-video variation (same units as the features).
    """
    a, b = ref * w, clip * w
    C = _cost(a, b)
    pi, pj = dtw(C)
    dev = clip[pj] - ref[pi]                          # signed, feature units, along the path
    z = np.abs(dev) / noise                           # in units of normal variation
    worst = int(np.argmax((z * w * noise).sum(1)))    # most different aligned moment
    mean_z = z.mean(0)
    top = np.argsort(-mean_z)[:k]
    items = []
    for f in top:
        seg = dev[:, f]
        peak = int(np.argmax(np.abs(seg)))
        items.append(dict(feature=NAMES[f], region=REGION[f], unit=UNITS[f],
                          mean_diff=float(seg.mean()), peak_diff=float(seg[peak]),
                          when=float(pi[peak] / max(1, len(ref) - 1)),
                          ref_value=float(ref[pi[peak], f]), clip_value=float(clip[pj[peak], f]),
                          strength=float(mean_z[f])))
    return dict(ref_frame=int(pi[worst]), clip_frame=int(pj[worst]), path=(pi, pj),
                score=float(C[pi, pj].mean()), top=items)


def describe(item):
    """One plain sentence for a deviation item."""
    f, d, u = item["feature"], item["peak_diff"], item["unit"]
    pct = int(round(item["when"] * 100))
    if f.endswith("angle"):
        joint = f[:-6]
        if "knee" in joint or "elbow" in joint:
            how = "straighter" if d > 0 else "more bent"
        else:
            how = "more open" if d > 0 else "more closed"
        return f"The {joint} is {abs(d):.0f}° {how} than in the correct execution (around {pct}% of the exercise)."
    if f == "trunk tilt":
        return f"The trunk leans {abs(d):.0f}° {'more' if abs(item['clip_value']) > abs(item['ref_value']) else 'less'} than in the correct execution (around {pct}%)."
    part, ax = f.rsplit(" ", 1)
    word = {"forward": ("further forward", "further back"), "height": ("higher", "lower")}[ax]
    return f"The {part} is {word[0] if d > 0 else word[1]} by {abs(d):.0f}% of torso length (around {pct}%)."
