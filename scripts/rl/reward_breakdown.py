"""Step-0 reward log: per-episode sums of each reward term, from BC evaluation results.

Reads the results.json written by scripts/learning/evaluate_bc_runs.py (run_policy.py
--task evaluate puts reward_terms in every BC_EVAL line). The evaluation runs the BC
policy deterministically through the same HybridPPOBridge reward as PPO collection.

pick_fail is not part of the bridge reward: collect_ppo_episode gives the high-level
option PICK_FAIL_PENALTY per failed pick, so it is added here from the pick events for the same total.

Usage (repository root, any Python 3):
    python scripts/rl/reward_breakdown.py runs/learning/reward_log_bc_v5/results.json
Writes reward_breakdown.csv and reward_breakdown_summary.json next to results.json.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

# Same value as scripts/rl/fold_mdp.PICK_FAIL_PENALTY (not imported: this script needs no torch)
PICK_FAIL_PENALTY = -5.0
TERMS = ("dist", "success", "drop", "slip", "step", "pick_fail")


def episode_row(result):
    if "reward_terms" not in result:
        raise ValueError(
            f"seed {result.get('seed')}: no reward_terms. Run the evaluation with the "
            "reward-log version of run_policy.py / hybrid_ppo_bridge.py")
    events = result.get("transitions", [])
    row = {"seed": result.get("seed"), **result["reward_terms"]}
    row["pick_fail"] = float(PICK_FAIL_PENALTY * sum(
        e.get("event") == "pick" and not e.get("initialized", True) for e in events))
    row["total"] = sum(row[name] for name in TERMS)
    row["success_flag"] = bool(result.get("success"))
    row["iou"] = result.get("shape_metrics", {}).get("iou")
    row["corrections"] = result.get("correction_count")
    row["low_policy_steps"] = result.get("low_policy_steps")
    row["settle_reward_steps"] = result.get("settle_reward_steps")
    return row


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="results.json from evaluate_bc_runs.py")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    errors = [r for r in results if "error" in r]
    rows = [episode_row(r) for r in results if "error" not in r]
    if not rows:
        raise SystemExit("No finished episodes in results.json")

    columns = ["seed", *TERMS, "total", "success_flag", "iou", "corrections",
               "low_policy_steps", "settle_reward_steps"]
    out_csv = args.results.with_name("reward_breakdown.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'seed':>6} " + " ".join(f"{n:>9}" for n in (*TERMS, "total")) + "  ok   iou  corr  steps"
    print(header)
    for r in rows:
        iou = f"{r['iou']:.3f}" if r["iou"] is not None else "  -  "
        print(f"{r['seed']:>6} " + " ".join(f"{r[n]:>9.3f}" for n in (*TERMS, "total"))
              + f"  {'Y' if r['success_flag'] else 'n'}  {iou}  {r['corrections']!s:>4}  {r['low_policy_steps']}")

    summary = {
        "episodes": len(rows),
        "errors": len(errors),
        "success_rate": sum(r["success_flag"] for r in rows) / len(rows),
        "terms": {n: describe([r[n] for r in rows]) for n in (*TERMS, "total")},
        "by_outcome": {
            label: {n: describe([r[n] for r in rows if r["success_flag"] == flag])
                    for n in (*TERMS, "total")}
            for label, flag in (("success", True), ("failure", False))
        },
        "low_policy_steps": describe([r["low_policy_steps"] for r in rows]),
        "settle_reward_steps": describe([r["settle_reward_steps"] for r in rows]),
    }
    steps = [r["low_policy_steps"] for r in rows if r["low_policy_steps"]]
    if steps:
        # Helps choose a per-decision step penalty / gamma later (paste items 1 and 2).
        summary["dist_reward_per_policy_step"] = statistics.fmean(
            r["dist"] / r["low_policy_steps"] for r in rows if r["low_policy_steps"])
    out_json = args.results.with_name("reward_breakdown_summary.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(f"episodes={len(rows)} errors={len(errors)} success_rate={summary['success_rate']:.2f}")
    for n in (*TERMS, "total"):
        d = summary["terms"][n]
        print(f"  {n:>9}: mean {d['mean']:8.3f}  min {d['min']:8.3f}  max {d['max']:8.3f}")
    print(f"saved: {out_csv}\n       {out_json}")


if __name__ == "__main__":
    main()
