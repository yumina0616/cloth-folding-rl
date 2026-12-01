"""Offline check of low-level BC models on validation demonstrations (no Isaac).

For each model: feed demonstration observations and compare predictions with the demo.
  open@release   share of the demo's opening steps (closed -> open) predicted as 'open'
  open@arc       share of moving arc steps (gripper closed) wrongly predicted as 'open'
  arrival dz     mean predicted height change at the long holds before release [mm/step]
  dir cos        mean cosine between predicted and demo position change on moving steps
Usage: python offline_check.py <bc_dir> [<bc_dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
import scripts.learning.demonstration_dataset as dd  # noqa: E402
from scripts.learning import low_features as lf  # noqa: E402


def predict_commands(model_dir, obs):
    bounds = json.load(open(model_dir / "low_action_bounds.json"))
    model = PPO.load(model_dir / "low_bc_ppo.zip", device="cpu")
    fmt = bounds.get("low_policy_format")
    lo, hi = np.array(bounds["low"], np.float32), np.array(bounds["high"], np.float32)
    x = lf.encode_features(obs, [tuple(p) for p in bounds["pairs"]]) if fmt else obs
    with torch.no_grad():
        a = model.policy.get_distribution(torch.as_tensor(x)).distribution.mean.clamp(-1, 1).numpy()
    if fmt:
        raw = a * hi
        pairs = [tuple(p) for p in bounds["pairs"]]
        xyz = np.stack([lf.decode_action(o, r, pairs)[0] for o, r in zip(obs, raw)])
        grip = np.where(raw[:, 3] >= 0, 1.0, -1.0)
    else:
        dec = lo + .5 * (a + 1) * (hi - lo)
        xyz, grip = dec[:, :3], np.where(dec[:, 3] >= 0, 1.0, -1.0)
    return xyz, grip


def main(model_dirs):
    model_dirs = [Path(d) for d in model_dirs]
    val = json.load(open(model_dirs[0] / "bc_training_config.json"))["validation_episodes"]
    obs_all, cmd_all, kind_all = [], [], []
    for path in val:
        folder = Path(path)
        dd.IDLE_FILTER = None
        ep = dd.load_episode(folder)  # every learned step, holds included
        with np.load(folder / "low_level.npz") as log:
            phases = log["phase"]
        details = np.load(folder / "low_level_phase_detail.npy")
        dd.IDLE_FILTER = (0.0001, 2.0)
        marked = dd.load_phase_details(folder, len(phases), "physical", {})
        dd.IDLE_FILTER = None
        steps = [t for t in range(1, len(phases)) if dd.is_low_transition(phases, details, t)]
        assert len(steps) == len(ep.low_observations)
        obs, cmd = ep.low_observations, ep.low_actions
        prev_grip, grip = obs[:, 22], cmd[:, 7]
        move = np.linalg.norm(cmd[:, :3] - obs[:, 15:18], axis=1)
        kind = np.full(len(steps), "", dtype=object)
        kind[(prev_grip < 0) & (grip > 0)] = "open"
        hold = np.array([str(marked[t]).endswith(dd.IDLE_SUFFIX) for t in steps])
        kind[hold] = "hold"
        kind[(kind == "") & (grip < 0) & (move > 1e-4)] = "arc"
        obs_all.append(obs); cmd_all.append(cmd); kind_all.append(kind)
    obs, cmd, kind = np.concatenate(obs_all), np.concatenate(cmd_all), np.concatenate(kind_all)
    print(f"validation episodes {len(val)}: open steps {np.sum(kind == 'open')}, hold steps {np.sum(kind == 'hold')}, arc steps {np.sum(kind == 'arc')}")
    for d in model_dirs:
        xyz, grip = predict_commands(d, obs)
        dz = (xyz[:, 2] - obs[:, 17]) * 1000
        arc = kind == "arc"
        pd, td = xyz[arc] - obs[arc, 15:18], cmd[arc, :3] - obs[arc, 15:18]
        cos = np.sum(pd * td, 1) / (np.linalg.norm(pd, axis=1) * np.linalg.norm(td, axis=1) + 1e-12)
        speed_ratio = np.median(np.linalg.norm(pd, axis=1) / (np.linalg.norm(td, axis=1) + 1e-12))
        print(f"{d.name}")
        print(f"   open@release {100 * np.mean(grip[kind == 'open'] > 0):5.1f}%   open@arc {100 * np.mean(grip[arc] > 0):5.2f}%   "
              f"open@hold {100 * np.mean(grip[kind == 'hold'] > 0):5.1f}%")
        print(f"   hold dz {np.mean(dz[kind == 'hold']):+.3f} mm/step   arc dir cos {np.mean(cos):.3f}   arc speed ratio (pred/demo, median) {speed_ratio:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
