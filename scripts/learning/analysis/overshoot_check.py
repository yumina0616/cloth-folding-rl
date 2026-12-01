"""Why does the carried corner overshoot? Per carry segment of evaluation trajectories:
- how far the destination corner itself moved on the table (dragged?)
- where the TCP ended relative to the destination corner's START position, along the fold direction
- the same numbers for validation demonstrations, for comparison
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
import scripts.learning.demonstration_dataset as dd  # noqa: E402

PAIRS = ((1, 0), (2, 3))


def segments(obs):
    """Split rows into carry segments by pair one-hot changes / gaps in the previous gripper (closed)."""
    pair = np.argmax(obs[:, 23:25], axis=1)
    cut = np.r_[0, np.where(np.diff(pair) != 0)[0] + 1, len(obs)]
    return [(a, b) for a, b in zip(cut[:-1], cut[1:]) if b - a > 20]


def describe(obs, label):
    out = []
    for a, b in segments(obs):
        pair = int(np.argmax(obs[a, 23:25]))
        src, dst = PAIRS[pair]
        corners = obs[a:b, :12].reshape(-1, 4, 3)
        tcp = obs[a:b, 12:15]
        d0 = corners[0, dst, :2]
        s0 = corners[0, src, :2]
        fold = (d0 - s0) / (np.linalg.norm(d0 - s0) + 1e-9)  # direction the corner should travel
        dst_drag = np.linalg.norm(corners[:, dst, :2] - d0, axis=1)
        tcp_along = (tcp[:, :2] - d0) @ fold  # >0: TCP beyond the destination corner's start position
        out.append((label, pair, b - a, dst_drag.max() * 1000, tcp_along.max() * 1000, tcp_along[-1] * 1000))
    return out


rows = []
for f in sorted(glob.glob(sys.argv[1] + "/trajectories/seed*.npy")):
    rows += describe(np.load(f)[:, :29], Path(f).stem)
res = {r["seed"]: r for r in json.load(open(sys.argv[1] + "/results.json"))} if Path(sys.argv[1] + "/results.json").is_file() else {}
print("EVAL (policy)            pair steps  dest_drag_max  tcp_beyond_dest_max  tcp_beyond_dest_end   [mm]")
for label, pair, n, drag, beyond, end in rows:
    seed = int(label[4:])
    ok = res.get(seed, {}).get("success")
    print(f"  {label} ok={ok!s:5} {pair}  {n:5d}   {drag:8.1f}        {beyond:8.1f}            {end:8.1f}")

cfg = json.load(open(Path(sys.argv[2]) / "bc_training_config.json"))  # argv[2]: the evaluated model folder
demo = []
for path in cfg["validation_episodes"][:30]:
    ep = dd.load_episode(Path(path))
    demo += describe(ep.low_observations, Path(path).name[:15])
d = np.array([r[3:] for r in demo])
print(f"DEMO (val, {len(demo)} segments): dest_drag_max median {np.median(d[:,0]):.1f} p90 {np.percentile(d[:,0],90):.1f} | "
      f"tcp_beyond_dest_max median {np.median(d[:,1]):.1f} p90 {np.percentile(d[:,1],90):.1f} max {d[:,1].max():.1f}")
