"""Idle-hold preprocessing: long closed-gripper holds are dropped, motion and the opening step are kept."""
import json
from pathlib import Path

import numpy as np

import scripts.learning.demonstration_dataset as dd


def _episode(tmp_path, hold_steps, dt=1 / 120):
    n_move, n_release = 50, 20
    n = 1 + n_move + hold_steps + n_release
    phase = np.array(["ready"] + ["carry"] * (n_move + hold_steps) + ["physical_release"] * n_release)
    detail = np.array(["ready"] + ["fold_arc_1"] * n_move + ["lower"] * hold_steps + ["release"] * n_release)
    action = np.zeros((n, 8), np.float32); action[:, 3] = 1.0; action[:, 7] = -1.0
    action[1:1 + n_move, 0] = np.linspace(0.40, 0.45, n_move)
    action[1 + n_move:, 0] = 0.45
    action[1 + n_move + hold_steps:, 7] = 1.0  # open
    np.savez(tmp_path / "low_level.npz", time_s=np.arange(n) * dt, phase=phase, action=action,
             corners_w=np.zeros((n, 4, 3), np.float32), tcp_w=np.zeros((n, 3), np.float32),
             grasping=np.ones(n, bool))
    np.save(tmp_path / "low_level_phase_detail.npy", detail)
    return phase, detail, n_move, hold_steps


def _kept(tmp_path, phase, n):
    details = dd.load_phase_details(tmp_path, n, "physical", {})
    return [t for t in range(1, n) if dd.is_low_transition(phase, details, t)]


def test_long_hold_dropped_opening_kept(tmp_path):
    phase, detail, n_move, hold = _episode(tmp_path, hold_steps=360)
    n = len(phase)
    dd.IDLE_FILTER = None
    before = _kept(tmp_path, phase, n)
    dd.IDLE_FILTER = (0.0001, 2.0)
    try:
        after = _kept(tmp_path, phase, n)
    finally:
        dd.IDLE_FILTER = None
    opening = 1 + n_move + hold
    assert len(before) - len(after) == hold
    assert opening in after and all(t in after for t in range(2, 1 + n_move))


def test_short_hold_kept(tmp_path):
    phase, *_ = _episode(tmp_path, hold_steps=100)  # 0.83 s < 2 s
    n = len(phase)
    dd.IDLE_FILTER = None
    before = _kept(tmp_path, phase, n)
    dd.IDLE_FILTER = (0.0001, 2.0)
    try:
        after = _kept(tmp_path, phase, n)
    finally:
        dd.IDLE_FILTER = None
    assert after == before
