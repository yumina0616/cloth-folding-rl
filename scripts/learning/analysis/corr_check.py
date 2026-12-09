"""What happens in correction segments: pick error, which corners move, pair distance before/after."""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root
from scripts.learning import low_features as lf  # noqa: E402

PAIRS = ((1, 0), (2, 3))
for d in sys.argv[1:]:
    run = Path("runs/learning") / d
    res = {r["seed"]: r for r in json.load(open(run / "results.json"))}
    print(d)
    rows = []
    for f in sorted((run / "trajectories").glob("seed*.npy")):
        seed = int(f.stem[4:]); r = res.get(seed, {})
        picks = []
        for line in open(run / f"seed_{seed}.log"):
            if line.startswith("[BC] Pick predicted"):
                m = re.findall(r"\[([-0-9.e]+), ([-0-9.e]+)\]", line); (a, b), (c, e) = m[:2]
                picks.append(1000 * math.hypot(float(a) - float(c), float(b) - float(e)))
        a = np.load(f); o, cmd = a[:, :29], a[:, 29:]
        seg = lf.segment_ids(o, cmd)
        k = 0
        for s in np.unique(seg):
            idx = np.where(seg == s)[0]
            if not o[idx[0], 28] > 0:
                continue
            p = int(np.argmax(o[idx[0], 23:25])); src, dst = PAIRS[p]
            C0 = o[idx[0], :12].reshape(4, 3); C1 = o[idx[-1], :12].reshape(4, 3)
            moved = np.linalg.norm(C1[:, :2] - C0[:, :2], axis=1) * 1000
            others = max(moved[j] for j in range(4) if j != src)
            pick_err = picks[2 + k] if len(picks) > 2 + k else float("nan")
            k += 1
            rows.append((seed, r.get("success"), p, pick_err, len(idx), bool((cmd[idx, 7] > 0).any()),
                         moved[src], others, np.linalg.norm(C0[src] - C0[dst]) * 1000, np.linalg.norm(C1[src] - C1[dst]) * 1000))
    print("  seed ok pair pick_err steps opened src_moved other_corner_max pair_dist before->after [mm]")
    for row in rows:
        print("  %d %-5s %d %6.0f %5d %-5s %7.0f %8.0f %8.0f -> %.0f" % row)
    rows = np.array([r[3:] for r in rows], dtype=float)
    if len(rows):
        print("  correction carries: %d | pick_err median %.0f | other corners moved >30 mm: %d | pair distance got worse: %d | opened: %d"
              % (len(rows), np.nanmedian(rows[:, 0]), int((rows[:, 4] > 30).sum()), int((rows[:, 6] > rows[:, 5]).sum()), int(rows[:, 2].sum())))
