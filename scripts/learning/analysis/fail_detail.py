import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from scripts.learning import low_features as lf  # noqa: E402

run = Path(sys.argv[1]); seeds = [int(x) for x in sys.argv[2:]]
PAIRS = ((1, 0), (2, 3))
R = {r["seed"]: r for r in json.load(open(run / "results.json"))}
for s in seeds:
    r = R[s]
    print(f"===== seed {s} success={r['success']} iou={r['shape_metrics']['iou']:.3f} "
          f"final pair dist mm={[round(d * 1000) for d in r['pair_distances_m']]} corrections={r.get('correction_count')}")
    for e in r["transitions"]:
        keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                if k in ("event", "pair_index", "initialized", "grasp_attempts", "low_steps", "released",
                         "dropped", "slipped", "timeout", "pick_too_far")}
        print("   ", keep)
    picks = []
    for line in open(run / f"seed_{s}.log"):
        if line.startswith("[BC] Pick predicted"):
            m = re.findall(r"\[([-0-9.e]+), ([-0-9.e]+)\]", line); (a, b), (c, d) = m[:2]
            picks.append(round(1000 * math.hypot(float(a) - float(c), float(b) - float(d)), 1))
        if "[GRASPDBG]" in line or "[BRIDGE]" in line:
            print("     ", line.strip())
    print("    pick errors mm (in order):", picks)
    tf = run / "trajectories" / f"seed{s}.npy"
    if tf.is_file():
        a = np.load(tf); o, c = a[:, :29], a[:, 29:]
        gf = run / "trajectories" / f"seed{s}_gripper.npy"
        g = np.load(gf) if gf.is_file() else None
        seg = lf.segment_ids(o, c)
        for k in np.unique(seg):
            idx = np.where(seg == k)[0]
            p = int(np.argmax(o[idx[0], 23:25])); src, dst = PAIRS[p]
            C0 = o[idx[0], :12].reshape(4, 3); C1 = o[idx[-1], :12].reshape(4, 3)
            hold = np.linalg.norm(o[idx][:, :12].reshape(-1, 4, 3)[:, src] - o[idx][:, 12:15], axis=1) * 1000
            gap = (g[idx, 4] + g[idx, 5]) * 1000 if g is not None else None
            print(f"    carry seg {k}: pair {p} corr={bool(o[idx[0], 28])} steps {len(idx)} opened={bool((c[idx, 7] > 0).any())} "
                  f"pair dist {np.linalg.norm(C0[src] - C0[dst]) * 1000:.0f}->{np.linalg.norm(C1[src] - C1[dst]) * 1000:.0f} mm | "
                  f"corner-hand dist start/max/end {hold[0]:.0f}/{hold.max():.0f}/{hold[-1]:.0f} mm | max tcp z {o[idx, 14].max() * 1000:.0f} mm"
                  + (f" | finger gap start/min {gap[0]:.1f}/{gap.min():.1f} mm" if gap is not None else ""))
