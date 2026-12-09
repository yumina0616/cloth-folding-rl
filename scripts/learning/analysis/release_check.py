"""Where is the hand when a carry ends without opening (timeout), compared with the demo release state?
Recomputes the policy's raw gripper output from the saved observations (no Isaac)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from scripts.learning import low_features as lf  # noqa: E402

run = Path(sys.argv[1]); model_dir = Path(sys.argv[2])
b = json.load(open(model_dir / "low_action_bounds.json"))
pairs = [tuple(p) for p in b["pairs"]]
model = PPO.load(model_dir / "low_bc_ppo.zip", device="cpu")
res = {r["seed"]: r for r in json.load(open(run / "results.json"))}


def gripper_raw(obs):
    x = lf.encode_features(obs, pairs)
    with torch.no_grad():
        return model.policy.get_distribution(torch.as_tensor(x)).distribution.mean.numpy()[:, 3]


print("seed pair steps | end: tcp_z  tcp_along  src_z  corner-tcp  speed(mm/s) | gripper raw: end  max_in_last_500  (opens if >= 0)")
for f in sorted((run / "trajectories").glob("seed*.npy")):
    seed = int(f.stem[4:])
    r = res.get(seed, {})
    if r.get("success") or "error" in r:
        continue
    a = np.load(f); obs = a[:, :29]; cmd = a[:, 29:]
    pair = np.argmax(obs[:, 23:25], axis=1)
    seg = lf.segment_ids(obs, cmd)
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        if len(idx) < 1000 or (cmd[idx, 7] > 0).any():
            continue  # only long segments that never opened
        p = int(pair[idx[0]]); src, dst = pairs[p]
        c0 = obs[idx[0], :12].reshape(4, 3); d0 = c0[dst, :2]; s0 = c0[src, :2]; fold = (d0 - s0) / np.linalg.norm(d0 - s0)
        e = idx[-1]; tcp = obs[e, 12:15]; corners = obs[e, :12].reshape(4, 3)
        speed = np.linalg.norm(obs[e, 12:15] - obs[max(idx[0], e - 120), 12:15]) * 1000  # mm per second
        g = gripper_raw(obs[idx])
        print(f"{seed} {p} {len(idx):5d} | {tcp[2]*1000:6.1f} {(tcp[:2]-d0)@fold*1000:9.1f} {corners[src,2]*1000:6.1f} "
              f"{np.linalg.norm(corners[src]-tcp)*1000:9.1f} {speed:9.1f} | {g[-1]:+.2f} {g[-500:].max():+.2f}")
print("demo release state: tcp_z 30.0 (p10-p90 29.9-30.0), tcp_along -37.9 (-43.3..-36.8), src_z 17.5 (9.9-19.6), corner-tcp along -14.3")
