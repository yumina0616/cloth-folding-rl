"""Paired comparison of two evaluate_bc_runs.py outputs on the same seeds.

    python3 scripts/learning/analysis/compare_evals.py runs/learning/cmp_v7_s2000x100/bc_v5 \
        runs/learning/cmp_v7_s2000x100/ppo_v7_best

Prints each summary, the per-seed disagreement counts and an exact McNemar
p-value (two-sided): only seeds where the two models disagree carry evidence.
"""
import json
import sys
from math import comb
from pathlib import Path


def load(folder):
    results = json.loads((Path(folder) / "results.json").read_text())
    return {r["seed"]: r for r in results if "error" not in r}


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(a_dir, b_dir):
    a, b = load(a_dir), load(b_dir)
    seeds = sorted(set(a) & set(b))
    for name, folder in ((Path(a_dir).name, a_dir), (Path(b_dir).name, b_dir)):
        s = json.loads((Path(folder) / "summary.json").read_text())
        print(f"{name}: {s.get('success_count')}/{s.get('episodes')} "
              f"ci95={[round(x, 3) for x in s.get('success_ci95', [])]} iou={s.get('mean_iou', 0):.3f} "
              f"dist={s.get('mean_corner_distance_m', 0) * 1000:.1f}mm slip={s.get('slip_rate', 0):.2f} "
              f"drop={s.get('drop_rate', 0):.2f} pick_fail={s.get('pick_failure_rate', 0):.2f} "
              f"timeout={s.get('timeout_rate', 0):.2f} errors={s.get('errors')}")
    only_a = [s for s in seeds if a[s]["success"] and not b[s]["success"]]
    only_b = [s for s in seeds if b[s]["success"] and not a[s]["success"]]
    both = sum(a[s]["success"] and b[s]["success"] for s in seeds)
    print(f"paired seeds={len(seeds)} both_success={both} "
          f"only_{Path(a_dir).name}={len(only_a)} only_{Path(b_dir).name}={len(only_b)}")
    print(f"McNemar exact p={mcnemar_exact(len(only_a), len(only_b)):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
