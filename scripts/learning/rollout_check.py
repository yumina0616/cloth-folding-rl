"""C. Offline closed-loop check (no Isaac): run the low-level policy on its own commands.

For each validation carry segment: start from the demo's first state, then for every step
build the observation from the demo (cloth corners, pair, ...) but with the hand where the
POLICY put it (TCP and previous command = policy's last command; the IK lag is ignored).
The cloth does not react to the policy here, so this only checks the hand path: does it
drift (height), does it reach the demo's release point, and does it open there.
Usage: python rollout_check.py <bc_dir> [<bc_dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
import scripts.learning.demonstration_dataset as dd  # noqa: E402
from scripts.learning import low_features as lf  # noqa: E402


def load(model_dir):
    b = json.load(open(model_dir / "low_action_bounds.json"))
    m = PPO.load(model_dir / "low_bc_ppo.zip", device="cpu")
    return m, b


def step(m, b, obs):
    pairs = [tuple(p) for p in b["pairs"]]
    lo, hi = np.array(b["low"], np.float32), np.array(b["high"], np.float32)
    x = lf.encode_features(obs, pairs)
    with torch.no_grad():
        a = m.policy.get_distribution(torch.as_tensor(x)).distribution.mean.clamp(-1, 1).numpy()[0]
    if b["low_policy_format"] == lf.LOOKAHEAD_FORMAT:
        raw = lo + 0.5 * (a + 1) * (hi - lo)
        xyz, g = lf.decode_lookahead(obs, raw, pairs, b["lookahead_steps"])
    else:
        xyz, g = lf.decode_action(obs, a * hi, pairs)
    if "workspace_low" in b:
        xyz = np.clip(xyz, b["workspace_low"], b["workspace_high"])
    return xyz, g


def main(dirs):
    dirs = [Path(d) for d in dirs]
    val = json.load(open(dirs[0] / "bc_training_config.json"))["validation_episodes"][:30]
    dd.IDLE_FILTER = (0.0001, 2.0)
    segs = []
    for path in val:
        ep = dd.load_episode(Path(path))
        o, c = ep.low_observations, ep.low_actions
        seg = lf.segment_ids(o, c)
        for s in np.unique(seg):
            idx = np.where(seg == s)[0]
            if len(idx) > 100 and o[idx[0], 22] < 0:
                segs.append((o[idx], c[idx]))
    print(f"{len(segs)} validation carry segments")
    for d in dirs:
        m, b = load(d)
        max_z, end_err, opened, open_err, demo_z = [], [], [], [], []
        for o, c in segs:
            prev = o[0, 15:18].copy()
            demo_open = np.where(c[:, 7] > 0)[0]
            release = c[demo_open[0], :3] if len(demo_open) else c[-1, :3]
            limit = int(len(o) * 1.5)
            zs, got = [], None
            for t in range(limit):
                ob = o[min(t, len(o) - 1)].copy()
                ob[12:15] = prev
                ob[15:18] = prev
                ob[22] = -1.0
                xyz, g = step(m, b, ob)
                prev = xyz
                zs.append(xyz[2])
                if g > 0:
                    got = xyz
                    break
            max_z.append(max(zs)); demo_z.append(c[:, 2].max())
            opened.append(got is not None)
            if got is not None:
                open_err.append(np.linalg.norm(got[:2] - release[:2]))
            end_err.append(np.linalg.norm(prev[:2] - release[:2]))
        max_z, demo_z = np.array(max_z) * 1000, np.array(demo_z) * 1000
        print(d.name)
        print(f"   max hand z: median {np.median(max_z):.0f} mm, worst {max_z.max():.0f} mm (demo median {np.median(demo_z):.0f}, worst {demo_z.max():.0f});"
              f" runs above demo max + 20 mm: {np.mean(max_z > demo_z.max() + 20) * 100:.0f}%")
        print(f"   opened: {np.mean(opened) * 100:.0f}%   xy error at opening: median {np.median(open_err) * 1000 if open_err else float('nan'):.0f} mm"
              f"   xy error at end: median {np.median(end_err) * 1000:.0f} mm")


if __name__ == "__main__":
    main(sys.argv[1:])
