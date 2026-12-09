"""Evaluate one BC checkpoint on consecutive seeds with the SAME conditions as evaluate_multi.py.

Each seed runs scripts/learning/run_policy.py in its own Isaac process (evaluate_multi.evaluate).
Extra options (all off by default): GUI (--viz kit), final-view pictures, trajectories, videos,
oracle pick, corrections handled as first folds, gripper opening width / stiffness.
Writes <output>/results.json, summary.json, seed_<seed>.log and the optional folders.
Run from the repository root, e.g.
    python scripts/learning/evaluate_bc_runs.py --bc_dir runs/learning/bc_v5_highcf \n        --output runs/learning/eval_v5 --start_seed 1000 --episodes 30 --viz kit --final_views --corrections_as_first
"""
import argparse, json, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
import scripts.learning.evaluate_multi as em

parser = argparse.ArgumentParser()
parser.add_argument("--bc_dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--start_seed", type=int, default=1000)
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--viz", default="kit")
parser.add_argument("--isaaclab", type=Path, default=Path.home() / "IsaacLab/isaaclab.sh")
parser.add_argument("--open_width", type=float, default=None, help="Override the gripper opening width [m] (default 0.04)")
parser.add_argument("--final_views", action="store_true", help="Capture the final scene of every run (needs --viz kit)")
parser.add_argument("--trajectories", action="store_true", help="Save per-step observations/commands of every run")
parser.add_argument("--videos", action="store_true", help="Record an MP4 of every run into <output>/videos")
parser.add_argument("--corrections_as_first", action="store_true", help="Pass --corrections_as_first to run_policy")
parser.add_argument("--gripper_stiffness", type=float, default=None, help="Pass --gripper_stiffness to run_policy")
parser.add_argument("--gripper_hold_stiffness", type=float, default=None, help="Pass --gripper_hold_stiffness to run_policy")
parser.add_argument("--retries", type=int, default=None, help="Override run_policy --retries (default 1)")
parser.add_argument("--action_repeat", type=int, default=1, help="Pass --action_repeat to run_policy")
parser.add_argument("--max_repicks", type=int, default=0, help="Pass --max_repicks to run_policy")
parser.add_argument("--parallel_envs", type=int, default=1,
                    help="Isaac processes evaluating seeds at once (16 GB VRAM: 3); results stay in seed order")
parser.add_argument("--oracle_pick", action="store_true", help="집는 위치를 High-level 출력 대신 스크립트 기준 위치(핀치 정점)로")
args = parser.parse_args()

_run = em.run_isaac
def run_with_viz(cmd, *a, **kw):
    cmd = list(cmd)
    cmd[cmd.index("--viz") + 1] = args.viz   # none -> kit (나머지 조건은 그대로)
    if args.open_width is not None:
        cmd[cmd.index("--open_width") + 1] = str(args.open_width)
    if args.corrections_as_first:
        cmd.insert(cmd.index("--viz"), "--corrections_as_first")
    if args.retries is not None:
        cmd[cmd.index("--retries") + 1] = str(args.retries)
    if args.gripper_hold_stiffness is not None:
        cmd.insert(cmd.index("--viz"), "--gripper_hold_stiffness")
        cmd.insert(cmd.index("--viz"), str(args.gripper_hold_stiffness))
    if args.gripper_stiffness is not None:
        cmd.insert(cmd.index("--viz"), "--gripper_stiffness")
        cmd.insert(cmd.index("--viz"), str(args.gripper_stiffness))
    if args.videos:
        cmd.insert(cmd.index("--viz"), "--video_dir")
        cmd.insert(cmd.index("--viz"), str((args.output / "videos").resolve()))
    if args.trajectories:
        seed = cmd[cmd.index("--seed") + 1]
        cmd.insert(cmd.index("--viz"), "--trajectory")
        cmd.insert(cmd.index("--viz"), str((args.output / "trajectories" / f"seed{seed}.npy").resolve()))
    if args.final_views:
        seed = cmd[cmd.index("--seed") + 1]
        cmd.insert(cmd.index("--viz"), "--pre_correction_view")
        cmd.insert(cmd.index("--viz"), str((args.output / "final_views" / f"_seed{seed}_precorr.png").resolve()))
        cmd.insert(cmd.index("--viz"), "--final_view")
        cmd.insert(cmd.index("--viz"), str((args.output / "final_views" / f"_seed{seed}.png").resolve()))
    if args.oracle_pick:
        cmd.insert(cmd.index("--viz"), "--oracle_pick")
    if args.action_repeat != 1:
        cmd.insert(cmd.index("--viz"), "--action_repeat")
        cmd.insert(cmd.index("--viz"), str(args.action_repeat))
    print("[CMD]", " ".join(cmd), flush=True)
    return _run(cmd, *a, **kw)
em.run_isaac = run_with_viz

if args.episodes < 1 or args.parallel_envs < 1:
    parser.error("--episodes and --parallel_envs must be >= 1")
opts = argparse.Namespace(isaaclab=args.isaaclab, pos_jitter=0.03, yaw_jitter=30.0,
                          max_low_steps=5000, max_iterations=20000, max_corrections=2,
                          final_settle_seconds=3.0, terminal_settle_seconds=3.0,
                          max_repicks=args.max_repicks)
args.output.mkdir(parents=True, exist_ok=False)
seeds = list(range(args.start_seed, args.start_seed + args.episodes))
done = {}
lock = threading.Lock()


def run_seed(seed):
    print(f"[EVAL] seed {seed} ({seed - args.start_seed + 1}/{args.episodes})", flush=True)
    try:
        r = em.evaluate(opts, args.bc_dir.resolve(), seed, args.output / f"seed_{seed}.log")
        print(f"[EVAL] seed {seed}: success={r['success']} iou={r['shape_metrics']['iou']:.3f}", flush=True)
        tag = "ok" if r["success"] else "fail"
        raw_view = args.output / "final_views" / f"_seed{seed}.png"
        if raw_view.is_file():
            raw_view.rename(raw_view.with_name(f"seed{seed}_{tag}_iou{r['shape_metrics']['iou']:.3f}_2final.png"))
        pre_view = args.output / "final_views" / f"_seed{seed}_precorr.png"
        if pre_view.is_file():
            pre_view.rename(pre_view.with_name(f"seed{seed}_{tag}_iou{r['shape_metrics']['iou']:.3f}_1after_two_pairs.png"))
    except Exception as exc:
        r = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        print(f"[EVAL] seed {seed}: ERROR {r['error']}", flush=True)
    with lock:
        done[seed] = r
        partial = [done[s] for s in seeds if s in done]
        (args.output / "results.json").write_text(json.dumps(partial, indent=2, default=str))
    return r


with ThreadPoolExecutor(max_workers=args.parallel_envs) as pool:
    results = list(pool.map(run_seed, seeds))
(args.output / "results.json").write_text(json.dumps(results, indent=2, default=str))
ok = [r for r in results if "error" not in r]
summary = em.summarize(ok) if ok else {}
summary["errors"] = len(results) - len(ok)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
print("[SUMMARY]", json.dumps(summary), flush=True)
