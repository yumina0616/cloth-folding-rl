"""High-level cloth-frame variant: round trip and invariance to cloth pose."""
import numpy as np

from scripts.learning import low_features as lf

PAIRS = ((1, 0), (2, 3))


def _high_obs(yaw, shift, pair_index=0):
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    square = np.array([[0.15, -0.15], [-0.15, -0.15], [-0.15, 0.15], [0.15, 0.15]])
    corners = np.c_[square @ rot.T + shift, np.full(4, 0.002)]
    from scripts.learning.policy_contract import XY_HIGH, XY_LOW
    obs = np.zeros(33, np.float32)
    norm = corners.copy()
    norm[:, :2] = 2 * (corners[:, :2] - XY_LOW) / (XY_HIGH - XY_LOW) - 1
    norm[:, 2] /= 0.3
    obs[:12] = norm.ravel()  # stored normalized, like encode_observation
    obs[30 + pair_index] = 1.0
    return obs, rot


def test_round_trip_and_invariance():
    a, rot_a = _high_obs(0.0, np.array([0.5, 0.0]))
    b, rot_b = _high_obs(0.45, np.array([0.47, -0.03]))
    assert np.allclose(lf.encode_high_features(a, PAIRS), lf.encode_high_features(b, PAIRS), atol=1e-5)
    inside = np.array([0.03, -0.02])  # a point near the picked corner, in the cloth's own axes
    pick_a = lf._high_corners_world(a[None])[0, 1, :2] + inside @ rot_a.T
    pick_b = lf._high_corners_world(b[None])[0, 1, :2] + inside @ rot_b.T
    ra = lf.encode_high_actions(a[None], pick_a[None], PAIRS)[0]
    rb = lf.encode_high_actions(b[None], pick_b[None], PAIRS)[0]
    assert np.allclose(ra, rb, atol=1e-6)
    assert np.allclose(lf.decode_high_action(b, rb, PAIRS), pick_b, atol=1e-6)
    assert lf.encode_high_features(a, PAIRS).shape == (1, lf.HIGH_FEATURE_SIZE)
