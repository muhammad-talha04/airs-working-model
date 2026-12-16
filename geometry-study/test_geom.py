"""Smallest checks that fail if the geometry layer breaks. Run: python test_geom.py"""
import numpy as np
from airs_geom.features import vicon_features, smpl_features, _angle
from airs_geom.align import dtw_path, pairwise, rmse_score

rng = np.random.default_rng(0)
# right angle and straight line
assert abs(_angle(np.array([1., 0, 0]), np.zeros(3), np.array([0., 1, 0])) - 90) < 1e-6
assert abs(_angle(np.array([1., 0, 0]), np.zeros(3), np.array([-1., 0, 0])) - 180) < 0.01  # epsilon guard costs ~0.003 deg
# invariance to shift, turn about the vertical, and body size
x = rng.normal(0, 300, (20, 39, 3)) + [0, 0, 900]
th = np.radians(40); R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
assert np.allclose(vicon_features(x), vicon_features((x @ R.T) * 1.2 + [93, -50, 7]), atol=1e-6)
j = rng.normal(0, 300, (5, 24, 3))
assert np.allclose(smpl_features(j), smpl_features(j * 0.85 + [93, 0, -93]), atol=1e-6)
# DTW recovers a pure time stretch with zero cost
a = rng.normal(size=(30, 6)); b = np.repeat(a, 2, axis=0)
pi, pj = dtw_path(pairwise(a, b)); assert pairwise(a, b)[pi, pj].max() < 1e-6
assert rmse_score(a.reshape(30, 2, 3), b.reshape(60, 2, 3))[0] < 1e-6
print("all checks passed")
