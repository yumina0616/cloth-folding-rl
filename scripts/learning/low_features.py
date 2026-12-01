"""Low-level BC variant "delta_clothframe_v1" (opt-in; the default 29-D absolute format is unchanged).

1. Cloth frame: positions are expressed relative to the destination corner of the current pair,
   rotated so that x points from the first pair's destination corner to the second pair's
   destination corner (both destination corners stay on the table while folding).
   The robot root frame equals the world frame here (fit on demos: rotation ~identity, ~1 mm),
   so root-frame commands are transformed the same way.
2. Action = change of the IK position command in this step (dx, dy in the cloth frame, dz)
   plus the gripper command, instead of the absolute next command.
Raw 29-D observation layout (policy_contract.encode_low_observation):
  corners_w 0:12, tcp_w 12:15, previous IK command 15:23 (xyz, quat, gripper),
  pair one-hot 23:25, grasping 25, pair distances 26:28, correction 28.
"""
from __future__ import annotations

import numpy as np

FORMAT = "delta_clothframe_v1"
FEATURE_SIZE = 25  # corners 12, tcp 3, previous command xyz 3, previous gripper 1, pair 2, grasp 1, distances 2, correction 1


def _frame(obs, pairs):
    """obs (N, 29) -> origin (N, 2), cos (N,), sin (N,)."""
    corners = obs[:, :12].reshape(-1, 4, 3)
    pair_index = np.argmax(obs[:, 23:25], axis=1)
    destinations = np.array([pairs[0][1], pairs[1][1]])
    dest = destinations[pair_index]
    origin = corners[np.arange(len(obs)), dest, :2]
    axis = corners[:, destinations[1], :2] - corners[:, destinations[0], :2]
    theta = np.arctan2(axis[:, 1], axis[:, 0])
    return origin, np.cos(theta), np.sin(theta)


def _to_frame(xy, origin, c, s):
    d = xy - origin
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def _rotate_to_frame(v, c, s):
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], axis=1)


def _rotate_from_frame(v, c, s):
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


def encode_features(obs, pairs):
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    origin, c, s = _frame(obs, pairs)
    parts = []
    for k in range(4):
        p = obs[:, 3 * k:3 * k + 3]
        parts += [_to_frame(p[:, :2], origin, c, s), p[:, 2:3]]
    for sl in (slice(12, 15), slice(15, 18)):
        p = obs[:, sl]
        parts += [_to_frame(p[:, :2], origin, c, s), p[:, 2:3]]
    parts += [obs[:, 22:23], obs[:, 23:29]]
    features = np.concatenate(parts, axis=1).astype(np.float32)
    assert features.shape[1] == FEATURE_SIZE
    return features


def encode_actions(obs, commands, pairs):
    """obs (N, 29) observed before the step, commands (N, 8) issued in the step -> (N, 4) raw targets."""
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    commands = np.atleast_2d(np.asarray(commands, dtype=np.float64))
    _, c, s = _frame(obs, pairs)
    delta = commands[:, :3] - obs[:, 15:18]
    xy = _rotate_to_frame(delta[:, :2], c, s)
    return np.concatenate([xy, delta[:, 2:3], commands[:, 7:8]], axis=1).astype(np.float32)


def decode_action(obs, raw_action, pairs):
    """One step: obs (29,), raw (4,) = (dx, dy in cloth frame, dz, gripper) -> xyz (3,), gripper (+1/-1)."""
    obs2 = np.asarray(obs, dtype=np.float64)[None]
    raw = np.asarray(raw_action, dtype=np.float64)
    _, c, s = _frame(obs2, pairs)
    xy = _rotate_from_frame(raw[None, :2], c, s)[0]
    xyz = obs2[0, 15:18] + np.array([xy[0], xy[1], raw[2]])
    return xyz.astype(np.float32), (1.0 if raw[3] >= 0 else -1.0)


# ---------------------------------------------------------------------------
# Variant "lookahead_clothframe_v1": same cloth-frame features, but the label is an ABSOLUTE
# target in the cloth frame: the command k steps ahead (x, y relative to the destination corner,
# rotated; z as is) plus the gripper command of this step. At run time the hand moves 1/k of the
# way from the previous command to the predicted target every step, so per-step errors do not
# accumulate (the delta variant drifted upwards: 15/30 runs reached the z ceiling).
LOOKAHEAD_FORMAT = "lookahead_clothframe_v1"


def segment_ids(obs, commands):
    """Carry segments inside one episode's concatenated low-level samples."""
    obs = np.asarray(obs); commands = np.asarray(commands)
    pair = np.argmax(obs[:, 23:25], axis=1)
    new = np.zeros(len(obs), dtype=bool)
    new[0] = True
    new[1:] |= pair[1:] != pair[:-1]
    new[1:] |= obs[1:, 28] != obs[:-1, 28]
    new[1:] |= (commands[:-1, 7] > 0) & (obs[1:, 22] < 0)  # previous step opened, this one starts a new grasp
    return np.cumsum(new) - 1


def encode_lookahead(obs, commands, pairs, k, seg):
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    commands = np.atleast_2d(np.asarray(commands, dtype=np.float64))
    n = len(obs)
    last = np.zeros(n, dtype=int)
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        last[idx] = idx[-1]
    j = np.minimum(np.arange(n) + k - 1, last)
    origin, c, s = _frame(obs, pairs)
    xy = _to_frame(commands[j, :2], origin, c, s)
    return np.concatenate([xy, commands[j, 2:3], commands[:, 7:8]], axis=1).astype(np.float32)


def decode_lookahead(obs, raw_target, pairs, k):
    """obs (29,), raw (4,) = target (x, y in cloth frame, z) + gripper -> next command xyz, gripper."""
    obs2 = np.asarray(obs, dtype=np.float64)[None]
    raw = np.asarray(raw_target, dtype=np.float64)
    origin, c, s = _frame(obs2, pairs)
    xy = _rotate_from_frame(raw[None, :2], c, s)[0] + origin[0]
    target = np.array([xy[0], xy[1], raw[2]])
    prev = obs2[0, 15:18]
    return (prev + (target - prev) / k).astype(np.float32), (1.0 if raw[3] >= 0 else -1.0)


# ---------------------------------------------------------------------------
# High-level variant "clothframe_high_v1" (opt-in). Same observation information, expressed relative to
# the corner the current pair picks (origin) and rotated like the low-level frame (x from the first pair's
# destination corner to the second's). Label = pick XY in this frame. No extra information is added:
# the demo's grasp point is NOT an input; the policy still learns where near the corner to grasp.
# Raw 33-D high observation: corners 0:12, goals 12:28, mode 28:30, pair one-hot 30:32, correction 32.
HIGH_FORMAT = "clothframe_high_v1"
HIGH_FEATURE_SIZE = 15  # corners in frame (12), pair one-hot (2), correction (1)


def _high_corners_world(obs):
    # The 33-D high observation stores corners NORMALIZED (policy_contract.encode_observation):
    # xy in [-1, 1] over the XY workspace, z divided by 0.3. Convert back to metres.
    from scripts.learning.policy_contract import XY_HIGH, XY_LOW
    corners = obs[:, :12].reshape(-1, 4, 3).copy()
    corners[:, :, :2] = XY_LOW + (corners[:, :, :2] + 1) * 0.5 * (XY_HIGH - XY_LOW)
    corners[:, :, 2] *= 0.3
    return corners


def _high_frame(obs, pairs):
    corners = _high_corners_world(obs)
    pair_index = np.argmax(obs[:, 30:32], axis=1)
    sources = np.array([pairs[0][0], pairs[1][0]])
    destinations = np.array([pairs[0][1], pairs[1][1]])
    origin = corners[np.arange(len(obs)), sources[pair_index], :2]
    axis = corners[:, destinations[1], :2] - corners[:, destinations[0], :2]
    theta = np.arctan2(axis[:, 1], axis[:, 0])
    return origin, np.cos(theta), np.sin(theta)


def encode_high_features(obs, pairs):
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    origin, c, s = _high_frame(obs, pairs)
    corners = _high_corners_world(obs)
    parts = []
    for k in range(4):
        parts += [_to_frame(corners[:, k, :2], origin, c, s), corners[:, k, 2:3]]
    parts += [obs[:, 30:33]]
    out = np.concatenate(parts, axis=1).astype(np.float32)
    assert out.shape[1] == HIGH_FEATURE_SIZE
    return out


def encode_high_actions(obs, pick_world_xy, pairs):
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    origin, c, s = _high_frame(obs, pairs)
    return _to_frame(np.atleast_2d(pick_world_xy), origin, c, s).astype(np.float32)


def decode_high_action(obs, raw_xy, pairs):
    obs2 = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    origin, c, s = _high_frame(obs2, pairs)
    return (_rotate_from_frame(np.atleast_2d(raw_xy).astype(np.float64), c, s) + origin)[0].astype(np.float32)
