"""Cloth-frame delta variant: encode/decode round trip and invariance to cloth pose."""
import numpy as np

from scripts.learning import low_features as lf

PAIRS = ((1, 0), (2, 3))


def _obs(yaw, shift, pair_index=0, rng=None):
    rng = rng or np.random.default_rng(0)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    square = np.array([[0.15, -0.15], [-0.15, -0.15], [-0.15, 0.15], [0.15, 0.15]])
    corners = np.c_[square @ rot.T + shift, np.full(4, 0.002)]
    tcp = np.r_[(np.array([-0.1, -0.05]) @ rot.T) + shift, 0.05]
    prev = np.r_[tcp, [1, 0, 0, 0], -1]
    pair = np.eye(2)[pair_index]
    return np.r_[corners.ravel(), tcp, prev, pair, 1, 0.2, 0.3, 0].astype(np.float32), rot


def test_round_trip():
    obs, _ = _obs(0.4, np.array([0.5, -0.03]))
    command = obs[15:23].copy()
    command[:3] += [0.001, -0.002, 0.0005]
    command[7] = 1.0
    raw = lf.encode_actions(obs[None], command[None], PAIRS)[0]
    xyz, gripper = lf.decode_action(obs, raw, PAIRS)
    assert np.allclose(xyz, command[:3], atol=1e-6) and gripper == 1.0


def test_invariant_to_cloth_pose():
    a, rot_a = _obs(0.0, np.array([0.5, 0.0]))
    b, rot_b = _obs(0.5, np.array([0.47, -0.02]))
    assert np.allclose(lf.encode_features(a, PAIRS), lf.encode_features(b, PAIRS), atol=1e-5)
    step = np.array([0.001, 0.0005])
    ca, cb = a[15:23].copy(), b[15:23].copy()
    ca[:2] += step @ rot_a.T
    cb[:2] += step @ rot_b.T
    assert np.allclose(lf.encode_actions(a[None], ca[None], PAIRS),
                       lf.encode_actions(b[None], cb[None], PAIRS), atol=1e-6)
    assert lf.encode_features(a, PAIRS).shape == (1, lf.FEATURE_SIZE)
