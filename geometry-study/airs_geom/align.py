"""Alignment and scoring: exact DTW (numba) and the AIRS baseline (whole-body RMSE)."""
import numpy as np
from numba import njit


@njit(cache=True)
def dtw_path(cost):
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


def pairwise(a, b):
    """Euclidean distance between every row of a (n,d) and b (m,d)."""
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def rmse_score(ref, x):
    """AIRS baseline: DTW on joint positions, mean per-joint RMSE (mm) along the path."""
    J = ref.shape[1]
    C = pairwise(ref.reshape(len(ref), -1), x.reshape(len(x), -1)) / np.sqrt(J)
    pi, pj = dtw_path(C)
    return C[pi, pj].mean(), pi, pj, C[pi, pj]


def feature_score(fr, fx, scale):
    """Our score: DTW on standardised features; returns overall score and per-feature
    mean absolute deviation (in the feature's own unit) along the path."""
    a, b = fr / scale, fx / scale
    C = pairwise(a, b) / np.sqrt(a.shape[1])
    pi, pj = dtw_path(C)
    dev = np.abs(fr[pi] - fx[pj]).mean(0)          # per feature, degrees or % leg length
    return (dev / scale).max(), dev, pi, pj
