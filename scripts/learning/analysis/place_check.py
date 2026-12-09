"""First-pair placement: state at the opening step and the pair distance after settling.
The settled distance is read from the first observation of the next carry segment (pair 1)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from scripts.learning import low_features as lf  # noqa: E402

PAIRS = ((1, 0), (2, 3))


def runs(d):
    res = {r["seed"]: r for r in json.load(open(f"runs/learning/{d}/results.json"))}
    rows = []
    for f in sorted(Path(f"runs/learning/{d}/trajectories").glob("seed*.npy")):
        seed = int(f.stem[4:]); a = np.load(f); o, c = a[:, :29], a[:, 29:]
        seg = lf.segment_ids(o, c)
        first = np.where(seg == 0)[0]
        opens = first[c[first, 7] > 0]
        nxt = np.where(seg == 1)[0]
        if len(opens) == 0 or len(nxt) == 0:
            continue
        t = opens[0]; src, dst = PAIRS[0]
        c0 = o[first[0], :12].reshape(4, 3); d0 = c0[dst, :2]; s0 = c0[src, :2]; fold = (d0 - s0) / np.linalg.norm(d0 - s0)
        corners = o[t, :12].reshape(4, 3); tcp = o[t, 12:15]
        after = o[nxt[0], :12].reshape(4, 3)
        rows.append(dict(seed=seed, ok=res[seed].get("success"), corr=res[seed].get("correction_count", 0),
                         tcp_z=tcp[2] * 1000, tcp_along=(tcp[:2] - d0) @ fold * 1000,
                         src_z=corners[src, 2] * 1000, src_along=(corners[src, :2] - d0) @ fold * 1000,
                         settled=np.linalg.norm(after[src] - after[dst]) * 1000,
                         settled_along=(after[src, :2] - after[dst, :2]) @ fold * 1000))
    return rows


for d in sys.argv[1:]:
    rows = runs(d)
    print(d, f"(runs that placed pair 0 and started pair 1: {len(rows)})")
    for k in ("tcp_z", "tcp_along", "src_z", "src_along", "settled", "settled_along"):
        v = np.array([r[k] for r in rows])
        print(f"   {k:14s} median {np.median(v):7.1f}  p10 {np.percentile(v, 10):7.1f}  p90 {np.percentile(v, 90):7.1f}")
    print("   pair0 settled > 50 mm:", sum(r["settled"] > 50 for r in rows), "of", len(rows))
    for r in rows:
        print("     ", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
print("demo opening state: tcp_z 30.0, tcp_along -37.9, src_z 17.5, src_along -51.8")
