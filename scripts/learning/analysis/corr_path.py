"""Correction carries: does the hand reach the release point and stay there? What does the gripper output do?
Release point = demo opening state relative to the CURRENT destination corner: 38 mm before it along the
fold direction, on the line, TCP height 30 mm. Also: what would the policy do with the correction flag off?"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from scripts.learning import low_features as lf  # noqa: E402

run = Path("runs/learning") / sys.argv[1]; model_dir = Path("runs/learning") / sys.argv[2]
b = json.load(open(model_dir / "low_action_bounds.json")); pairs = [tuple(p) for p in b["pairs"]]
model = PPO.load(model_dir / "low_bc_ppo.zip", device="cpu")


def grip(obs):
    with torch.no_grad():
        return model.policy.get_distribution(torch.as_tensor(lf.encode_features(obs, pairs))).distribution.mean.numpy()[:, 3]


def demo_like_release(obs_rows, which):
    """Per row: distance of the TCP to the demo release state, relative to the current destination corner."""
    out = []
    for o in obs_rows:
        p = int(np.argmax(o[23:25])); src, dst = pairs[p]
        C = o[:12].reshape(4, 3); d = C[dst, :2]; s = C[src, :2]
        # fold direction = from the ORIGINAL source side towards the destination: use the other pair's destination axis
        axis = C[pairs[1][1], :2] - C[pairs[0][1], :2]; axis /= np.linalg.norm(axis)
        fold = np.array([-axis[1], axis[0]])
        if np.dot(d - C[pairs[1 - p][1], :2], fold) < 0:  # orient fold so it points from the free side to dst
            pass
        tcp = o[12:15]
        rel = tcp[:2] - d
        out.append((rel, tcp[2]))
    return out


print("seed | steps | min dist of TCP xy to dest corner [mm] | z at that moment | steps nearly still within 15 mm of the closest point | gripper raw max (corr flag on) | gripper raw max (corr flag OFF) | final xy dist to dest")
for f in sorted((run / "trajectories").glob("seed*.npy")):
    seed = int(f.stem[4:])
    a = np.load(f); o, c = a[:, :29], a[:, 29:]
    seg = lf.segment_ids(o, c)
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        if not o[idx[0], 28] > 0 or len(idx) < 50:
            continue
        rows = o[idx]
        p = int(np.argmax(rows[0, 23:25])); src, dst = pairs[p]
        dist = np.array([np.linalg.norm(r[12:14] - r[:12].reshape(4, 3)[dst, :2]) for r in rows]) * 1000
        k = int(np.argmin(dist))
        speed = np.r_[0, np.linalg.norm(np.diff(rows[:, 15:18], axis=0), axis=1) * 1000]
        near = np.linalg.norm(rows[:, 12:14] - rows[k, 12:14], axis=1) * 1000 < 15
        still_near = int(((speed < 0.05) & near).sum())
        off = rows.copy(); off[:, 28] = 0.0
        print(f"{seed} | {len(idx):5d} | {dist[k]:6.0f} | z {rows[k, 14] * 1000:5.1f} | {still_near:5d} | {grip(rows).max():+.2f} | {grip(off).max():+.2f} | {dist[-1]:5.0f}")
print("reference (first folds): demo opens with TCP ~38 mm before the destination corner, z 30 mm")
