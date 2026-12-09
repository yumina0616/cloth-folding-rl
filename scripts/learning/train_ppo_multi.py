"""Multi-episode PPO training using fresh Isaac processes."""
import argparse
import time
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from scripts.rl.ppo_policy_update import (
    PPOTransition,
    PrivilegedCritic,
    ppo_update,
)
from scripts.learning.policy_contract import VERSION
from scripts.learning.training_progress import progress
from scripts.learning.isaac_runner import run_isaac

ROOT = Path(__file__).resolve().parents[2]


def deserialize(episodes):
    return [
        [
            PPOTransition(
                observation=np.asarray(
                    t["observation"], dtype=np.float32),
                action=np.asarray(
                    t["action"], dtype=np.float32),
                log_prob=float(t["log_prob"]),
                value=float(t["value"]),
                reward=float(t["reward"]),
                done=bool(t["done"]),
                critic_obs=(None if t.get("critic_obs") is None
                            else np.asarray(t["critic_obs"], dtype=np.float32)),
            )
            for t in ep
        ]
        for ep in episodes
    ]


def plan_round_seeds(round_index, episodes_per_round, start_seed,
                     replay_fraction, failed_pool):
    """Seeds for one round -> [(seed, is_replay)].

    Fresh seeds stay on the same disjoint grid as before. Up to
    round(replay_fraction * episodes_per_round) of them are swapped for seeds
    whose latest episode failed (failed_pool, oldest first), chosen with a
    round-seeded RNG so a resumed run picks the same ones.
    """
    n_replay = min(int(round(replay_fraction * episodes_per_round)),
                   len(failed_pool), episodes_per_round)
    pool = sorted(failed_pool)
    rng = np.random.default_rng(start_seed + round_index)
    replay = sorted(rng.choice(pool, size=n_replay, replace=False).tolist()) if n_replay else []
    base = start_seed + round_index * episodes_per_round
    fresh = [base + e for e in range(episodes_per_round - n_replay)]
    return [(seed, False) for seed in fresh] + [(int(seed), True) for seed in replay]


def update_failed_pool(failed_pool, episode_reports):
    """Latest outcome per seed decides membership (a replayed seed that now succeeds leaves)."""
    for e in episode_reports:
        if e["metrics"]["success"]:
            failed_pool.discard(e["seed"])
        else:
            failed_pool.add(e["seed"])


def eval_key(summary):
    """Higher is better: success count, then lower mean corner distance."""
    return (summary["success_count"], -summary["mean_corner_distance_m"])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bc_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    # One environment per Isaac process: the batch for ONE update is the
    # episodes collected sequentially with the same frozen policy.
    parser.add_argument("--episodes_per_round", type=int, default=8)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--action_repeat", type=int, default=1,
                        help="Hold each low-level decision for this many physics steps")
    parser.add_argument("--parallel_envs", type=int, default=1,
                        help="Isaac processes collecting episodes at once (16 GB VRAM: 3)")
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--minibatch_size", type=int, default=64)
    parser.add_argument("--gamma_high", type=float, default=0.99,
                        help="Discount per high-level option (2-6 per episode)")
    parser.add_argument("--gamma_low", type=float, default=0.999,
                        help="Discount per physics step (1/120 s, ~900 steps per carry)")
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Fine-tuning rate (BC checkpoints carry 3e-4)")
    parser.add_argument("--target_kl", type=float, default=0.02,
                        help="Stop the actor update early past 1.5x this KL")
    # Low level: ~1000 steps per carry with reward only at the end. lambda 0.95
    # lets the terminal signal reach only ~20 steps back, so the rest of the
    # advantages were critic noise and the BC carry drifted into slips
    # (ppo_bc_v5_run1: 0/8 from round 5). Low gets its own, gentler settings.
    parser.add_argument("--gae_lambda_low", type=float, default=1.0,
                        help="Low-level GAE lambda (1.0 = Monte Carlo return)")
    parser.add_argument("--low_learning_rate", type=float, default=1e-5)
    parser.add_argument("--low_target_kl", type=float, default=0.005)
    parser.add_argument("--low_bc_kl_coef", type=float, default=1.0,
                        help="Weight of KL(low policy || original BC low policy)")
    parser.add_argument("--privileged_critic", action="store_true",
                        help="Asymmetric critics on simulator state (<level>_critic.pt); "
                             "start with --critic_warmup_rounds >= 2")
    parser.add_argument("--critic_learning_rate", type=float, default=3e-4)
    # High level: only 2-4 decisions per episode, so small minibatches.
    parser.add_argument("--high_minibatch_size", type=int, default=None,
                        help="High-level minibatch (default: --minibatch_size)")
    parser.add_argument("--high_bc_kl_coef", type=float, default=0.0,
                        help="Weight of KL(high policy || original BC high policy)")
    parser.add_argument("--freeze_high_actor", action="store_true",
                        help="Keep the high actor at its input weights; only its critic trains")
    parser.add_argument("--retries", type=int, default=1,
                        help="Grasp retries per pick in collection and evaluation")
    parser.add_argument("--episode_timeout", type=float, default=1800.0,
                        help="Seconds before a hung Isaac episode is killed and retried")
    parser.add_argument("--freeze_low_actor", action="store_true",
                        help="Train only the low critic; PPO updates the high actor only")
    parser.add_argument("--eval_every", type=int, default=0,
                        help="Deterministic evaluation every N rounds (0 = off)")
    parser.add_argument("--eval_episodes", type=int, default=5)
    parser.add_argument("--eval_start_seed", type=int, default=1000)
    parser.add_argument("--eval_parallel_envs", type=int, default=None,
                        help="Isaac processes for the periodic evaluation (default: --parallel_envs)")
    parser.add_argument("--rollback_margin", type=float, default=0.0,
                        help="If a periodic evaluation falls this far (success rate) below the best "
                             "one, the next round starts again from the best checkpoint (0 = off)")
    parser.add_argument("--max_repicks", type=int, default=0,
                        help="Failed picks per episode the high level may redo (0 = a failed pick ends it)")
    parser.add_argument("--success_bonus", type=float, default=10.0,
                        help="Reward for a successful fold in collection")
    parser.add_argument("--failure_replay_fraction", type=float, default=0.0,
                        help="Share of each round's episodes that rerun initial conditions "
                             "(seeds) whose latest episode failed (0 = off)")
    parser.add_argument("--max_low_steps", type=int, default=5000)
    parser.add_argument("--max_iterations", type=int, default=20000)
    parser.add_argument("--pos_jitter", type=float, default=0.03)
    parser.add_argument("--yaw_jitter", type=float, default=30.0)
    parser.add_argument("--max_corrections", type=int, default=2)
    parser.add_argument("--final_settle_seconds", type=float, default=3.0)
    parser.add_argument("--terminal_settle_seconds", type=float, default=3.0)
    parser.add_argument(
        "--isaaclab", type=Path,
        default=Path.home() / "IsaacLab/isaaclab.sh"
    )

    parser.add_argument(
        "--corrections_as_first", action="store_true",
        help="Clear the correction flag for the policies (match a BC "
             "evaluation run with --corrections_as_first, e.g. BC v5)"
    )
    parser.add_argument(
        "--critic_warmup_rounds", type=int, default=0,
        help="First N rounds update only the value heads (BC does not "
             "pretrain critics; actor stays at the BC weights meanwhile)"
    )

    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from the last completed round"
    )

    args = parser.parse_args()

    if min(args.rounds, args.episodes_per_round,
           args.ppo_epochs, args.minibatch_size,
           args.max_low_steps, args.max_iterations) < 1:
        parser.error("Counts and step limits must be positive")

    if not 0 <= args.yaw_jitter < 45 or args.pos_jitter < 0:
        parser.error("Invalid initial pose jitter")

    if args.action_repeat < 1:
        parser.error("--action_repeat must be >= 1")
    if args.parallel_envs < 1:
        parser.error("--parallel_envs must be >= 1")
    if args.critic_warmup_rounds < 0:
        parser.error("--critic_warmup_rounds must be >= 0")
    if not (0 < args.gamma_high <= 1 and 0 < args.gamma_low <= 1
            and 0 <= args.gae_lambda <= 1 and 0 <= args.gae_lambda_low <= 1):
        parser.error("gamma must be in (0, 1], gae_lambda in [0, 1]")
    if min(args.learning_rate, args.target_kl,
           args.low_learning_rate, args.low_target_kl) <= 0:
        parser.error("learning rates and target KLs must be positive")
    if args.low_bc_kl_coef < 0 or args.high_bc_kl_coef < 0:
        parser.error("BC KL coefficients must be >= 0")
    if args.critic_learning_rate <= 0:
        parser.error("--critic_learning_rate must be positive")
    if args.high_minibatch_size is None:
        args.high_minibatch_size = args.minibatch_size
    if args.high_minibatch_size < 1:
        parser.error("--high_minibatch_size must be >= 1")
    if args.eval_every < 0 or args.eval_episodes < 1:
        parser.error("Invalid evaluation schedule")
    if args.eval_parallel_envs is None:
        args.eval_parallel_envs = args.parallel_envs
    if args.eval_parallel_envs < 1:
        parser.error("--eval_parallel_envs must be >= 1")
    if not 0 <= args.rollback_margin <= 1:
        parser.error("--rollback_margin must be in [0, 1]")
    if args.rollback_margin and not args.eval_every:
        parser.error("--rollback_margin needs --eval_every")
    if args.max_repicks < 0 or args.success_bonus < 0:
        parser.error("--max_repicks and --success_bonus must be >= 0")
    if not 0 <= args.failure_replay_fraction < 1:
        parser.error("--failure_replay_fraction must be in [0, 1)")

    current = args.bc_dir.resolve()
    output = args.output.resolve()

    settings = {
        "bc_dir": str(current),
        "episodes_per_round": args.episodes_per_round,
        "start_seed": args.start_seed,
        "ppo_epochs": args.ppo_epochs,
        "minibatch_size": args.minibatch_size,
        "gamma_high": args.gamma_high,
        "gamma_low": args.gamma_low,
        "gae_lambda": args.gae_lambda,
        "learning_rate": args.learning_rate,
        "target_kl": args.target_kl,
        "gae_lambda_low": args.gae_lambda_low,
        "low_learning_rate": args.low_learning_rate,
        "low_target_kl": args.low_target_kl,
        "low_bc_kl_coef": args.low_bc_kl_coef,
        "freeze_low_actor": args.freeze_low_actor,
        "privileged_critic": args.privileged_critic,
        "action_repeat": args.action_repeat,
        "critic_learning_rate": args.critic_learning_rate,
        "high_minibatch_size": args.high_minibatch_size,
        "high_bc_kl_coef": args.high_bc_kl_coef,
        "max_low_steps": args.max_low_steps,
        "max_iterations": args.max_iterations,
        "pos_jitter": args.pos_jitter,
        "yaw_jitter": args.yaw_jitter,
        "max_corrections": args.max_corrections,
        "final_settle_seconds": args.final_settle_seconds,
        "terminal_settle_seconds": args.terminal_settle_seconds,
        "table_friction": 0.8,
        "table_static_friction": 0.85,
        "isaaclab": str(args.isaaclab.resolve()),
    }
    # Only stored when used, so runs saved before these options still resume.
    if args.corrections_as_first:
        settings["corrections_as_first"] = True
    if args.critic_warmup_rounds:
        settings["critic_warmup_rounds"] = args.critic_warmup_rounds
    if args.freeze_high_actor:
        settings["freeze_high_actor"] = True
    if args.retries != 1:
        settings["retries"] = args.retries
    if args.max_repicks:
        settings["max_repicks"] = args.max_repicks
    if args.success_bonus != 10.0:
        settings["success_bonus"] = args.success_bonus
    if args.failure_replay_fraction:
        settings["failure_replay_fraction"] = args.failure_replay_fraction
    if args.rollback_margin:
        settings["rollback_margin"] = args.rollback_margin

    start_round = 0
    settings_path = output / "training_config.json"
    failed_pool = set()
    best = None  # {"round", "eval", "checkpoint"}

    if args.resume:
        if not settings_path.is_file():
            raise RuntimeError(
                "Resume requires training_config.json "
                "from a compatible training run"
            )

        previous = json.loads(settings_path.read_text())

        if previous != settings:
            raise ValueError(
                "Training settings differ from saved settings"
            )

        round_dirs = sorted(
            d for d in output.glob("round_*")
            if d.is_dir() and d.name[6:].isdigit()
        )

        incomplete = []

        for folder in round_dirs:
            number = int(folder.name[6:])
            report_path = folder / "report.json"
            checkpoint = folder / "checkpoint"

            complete = (
                report_path.is_file()
                and all(
                    (checkpoint / name).is_file()
                    for name in (
                        "high_bc_ppo.zip",
                        "low_bc_ppo.zip",
                        "low_action_bounds.json",
                    )
                )
            )

            if not complete:
                incomplete.append(folder)
                continue

            report = json.loads(report_path.read_text())

            if number != start_round + 1 or incomplete:
                raise RuntimeError(
                    "Checkpoint sequence is not contiguous"
                )

            if (
                report["round"] != number
                or len(report["episodes"])
                != args.episodes_per_round
            ):
                raise RuntimeError("Invalid round report")

            start_round = number
            # A rollback round names the checkpoint the next round started from.
            current = Path(report.get("next_checkpoint", checkpoint))
            update_failed_pool(failed_pool, report["episodes"])
            if "eval" in report and (best is None or eval_key(report["eval"]) > eval_key(best["eval"])):
                best = {"round": number, "eval": report["eval"], "checkpoint": str(checkpoint)}

        if args.rounds < start_round:
            raise ValueError(
                "Requested total rounds is below completed rounds"
            )

        for folder in incomplete:
            backup = output / (
                f"interrupted_{folder.name}_{time.time_ns()}"
            )
            folder.rename(backup)
            print(
                "[RECOVERY] Preserved incomplete round:",
                backup, flush=True
            )

        print(
            f"[RESUME] Completed rounds: {start_round}",
            flush=True
        )
        print(
            f"[RESUME] Next round: {start_round + 1}",
            flush=True
        )
        print(
            f"[RESUME] Checkpoint: {current}",
            flush=True
        )

    else:
        output.mkdir(parents=True, exist_ok=False)
        tmp = settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings, indent=2))
        tmp.replace(settings_path)

    for name in (
        "high_bc_ppo.zip",
        "low_bc_ppo.zip",
        "low_action_bounds.json",
    ):
        if not (current / name).is_file():
            raise FileNotFoundError(current / name)

    # The original BC low policy: the KL anchor stays fixed across rounds.
    low_anchor = PPO.load(args.bc_dir.resolve() / "low_bc_ppo.zip", device="cpu")
    high_anchor = PPO.load(args.bc_dir.resolve() / "high_bc_ppo.zip", device="cpu")

    for r in progress(
        range(start_round, args.rounds),
        args.rounds - start_round,
        "PPO remaining rounds",
    ):
        round_dir = output / f"round_{r+1:04d}"
        round_dir.mkdir()

        rollout_dir = round_dir / "rollouts"
        rollout_dir.mkdir()

        high_episodes = []
        low_episodes = []
        episode_reports = []

        # Keep the policy fixed throughout this rollout batch. Episodes are
        # independent Isaac processes, so up to --parallel_envs run at once
        # (~3.3 GB VRAM each); results are consumed in seed order.
        jobs = []
        round_seeds = plan_round_seeds(
            r, args.episodes_per_round, args.start_seed,
            args.failure_replay_fraction, failed_pool)
        replayed = {seed for seed, is_replay in round_seeds if is_replay}
        for e, (seed, _) in enumerate(round_seeds):

            rollout = rollout_dir / f"episode_{seed}.json"
            log = rollout_dir / f"episode_{seed}.log"

            cmd = [
                str(args.isaaclab),
                "-p",
                "scripts/learning/run_policy.py",
                "--task", "collect",
                "--bc_dir", str(current),
                "--rollout_output", str(rollout),
                "--seed", str(seed),
                "--pos_jitter", str(args.pos_jitter),
                "--yaw_jitter", str(args.yaw_jitter),
                "--grasp_mode", "physical",
                "--num_envs", "1",
                "--episodes", "1",
                "--max_low_steps", str(args.max_low_steps),
                "--max_iterations", str(args.max_iterations),
                "--success_distance", "0.05",
                "--shape_iou_threshold", "0.75",
                "--cloth_x", "0.5",
                "--cloth_y", "-0.05",
                "--cloth_size", "0.3",
                "--cloth_thickness", "0.003",
                "--cloth_density", "180",
                "--mesh_refinement", "32",
                "--youngs_modulus", "1000000",
                "--bend_stiffness", "185.1851851852",
                "--poissons_ratio", "0.25",
                "--damping", "0.25",
                "--cloth_friction", "10.0",
                "--cloth_static_friction", "10.5",
                "--table_friction", "0.8",
                "--table_static_friction", "0.85",
                "--table_length", "1.5",
                "--table_width", "0.9",
                "--finger_friction", "1.5",
                "--finger_static_friction", "2.0",
                "--gripper_effort", "70",
                "--open_width", "0.04",
                "--press_depth", "0.0",
                "--retries", str(args.retries),
                "--max_repicks", str(args.max_repicks),
                "--success_bonus", str(args.success_bonus),
                "--settle_seconds", "0.5",
                "--max_corrections", str(args.max_corrections),
                "--final_settle_seconds", str(args.final_settle_seconds),
                "--terminal_settle_seconds", str(args.terminal_settle_seconds),
                "--viz", "none",
                "presets=isaacsim_physx",
            ]
            if args.corrections_as_first:
                cmd.insert(cmd.index("--viz"), "--corrections_as_first")
            if args.action_repeat != 1:
                cmd.insert(cmd.index("--viz"), "--action_repeat")
                cmd.insert(cmd.index("--viz"), str(args.action_repeat))

            jobs.append((e, seed, rollout, log, cmd))

        def run_job(job):
            e, seed, rollout, log, cmd = job
            print(
                f"[COLLECT] round={r+1} "
                f"episode={e+1} seed={seed}",
                flush=True
            )
            run_isaac(cmd, log, rollout.is_file, cwd=ROOT,
                      timeout_s=args.episode_timeout, label=f"seed {seed}")
            return job

        with ThreadPoolExecutor(max_workers=args.parallel_envs) as pool:
            finished = list(progress(
                pool.map(run_job, jobs),
                len(jobs),
                f"PPO round {r + 1}/{args.rounds} episodes",
            ))

        for e, seed, rollout, log, cmd in finished:
            data = json.loads(rollout.read_text())

            if data["contract"] != VERSION:
                raise ValueError("Policy contract mismatch")
            if data["seed"] != seed:
                raise ValueError("Rollout seed mismatch")

            high = deserialize(data["high"])
            low = deserialize(data["low"])

            high_episodes.extend(high)
            low_episodes.extend(low)

            report = {
                "seed": seed,
                "replay": seed in replayed,
                "metrics": data["metrics"],
                "x": data["start_x"],
                "y": data["start_y"],
                "yaw_deg": data["measured_yaw_deg"],
                "high_samples": sum(map(len, high)),
                "low_samples": sum(map(len, low)),
                "reward": sum(
                    t.reward for ep in high for t in ep
                ),
            }

            episode_reports.append(report)

            print(
                "[ROLLOUT] " + json.dumps(report),
                flush=True
            )

        # Update only after collecting all fresh episodes.
        torch.manual_seed(args.start_seed + r)
        np.random.seed(args.start_seed + r)

        high_model = PPO.load(
            current / "high_bc_ppo.zip", device="cpu")
        low_model = PPO.load(
            current / "low_bc_ppo.zip", device="cpu")

        update_actor = r >= args.critic_warmup_rounds
        update_args = {
            "epochs": args.ppo_epochs,
            "minibatch_size": args.minibatch_size,
            "update_actor": update_actor,
            "gae_lambda": args.gae_lambda,
            "learning_rate": args.learning_rate,
            "target_kl": args.target_kl,
        }
        if not update_actor:
            print(
                f"[CRITIC_WARMUP] round={r+1}: value heads only, "
                "actors keep their weights",
                flush=True
            )

        critics = {}
        if args.privileged_critic:
            for level, episodes in (("high", high_episodes), ("low", low_episodes)):
                if episodes:
                    critics[level] = PrivilegedCritic.load_or_create(
                        current / f"{level}_critic.pt",
                        len(episodes[0][0].critic_obs),
                        learning_rate=args.critic_learning_rate)

        high_args = dict(update_args, minibatch_size=args.high_minibatch_size,
                         critic=critics.get("high"))
        if args.freeze_high_actor:
            high_args["update_actor"] = False
        if update_actor and args.high_bc_kl_coef > 0:
            high_args["anchor_model"] = high_anchor
            high_args["anchor_coef"] = args.high_bc_kl_coef
        high_stats = ppo_update(
            high_model, high_episodes,
            gamma=args.gamma_high, **high_args)

        if low_episodes:
            low_args = dict(
                update_args,
                update_actor=update_actor and not args.freeze_low_actor,
                gae_lambda=args.gae_lambda_low,
                learning_rate=args.low_learning_rate,
                target_kl=args.low_target_kl,
                critic=critics.get("low"),
            )
            if low_args["update_actor"] and args.low_bc_kl_coef > 0:
                low_args["anchor_model"] = low_anchor
                low_args["anchor_coef"] = args.low_bc_kl_coef
            low_stats = ppo_update(
                low_model, low_episodes,
                gamma=args.gamma_low, **low_args)
        else:
            low_stats = {
                "samples": 0,
                "updates": 0,
                "skipped": True,
            }

        checkpoint = round_dir / "checkpoint"
        checkpoint.mkdir()

        high_model.save(checkpoint / "high_bc_ppo")
        low_model.save(checkpoint / "low_bc_ppo")
        for level in ("high", "low"):
            if level in critics:
                critics[level].save(checkpoint / f"{level}_critic.pt")
            elif (current / f"{level}_critic.pt").exists():
                shutil.copy2(current / f"{level}_critic.pt", checkpoint / f"{level}_critic.pt")

        shutil.copy2(
            current / "low_action_bounds.json",
            checkpoint / "low_action_bounds.json",
        )

        report = {
            "round": r + 1,
            "input_checkpoint": str(current),
            "actor_updated": update_actor,
            "episodes": episode_reports,
            "high_update": high_stats,
            "low_update": low_stats,
            "rollout_success_rate": float(np.mean(
                [e["metrics"]["success"] for e in episode_reports])),
            "rollout_mean_reward": float(np.mean(
                [e["reward"] for e in episode_reports])),
        }
        fresh = [e for e in episode_reports if not e["replay"]]
        if len(fresh) != len(episode_reports):
            # Replayed seeds failed before, so only fresh seeds track progress.
            report["rollout_success_rate_fresh"] = (float(np.mean(
                [e["metrics"]["success"] for e in fresh])) if fresh else None)
            report["replay_seeds"] = sorted(replayed)
        update_failed_pool(failed_pool, episode_reports)
        next_checkpoint = checkpoint

        if args.eval_every and (r + 1) % args.eval_every == 0:
            # Same deterministic evaluation as the BC baseline (fixed seeds),
            # so rounds are comparable with the BC result.
            eval_dir = round_dir / "eval"
            eval_cmd = [
                sys.executable, "scripts/learning/evaluate_bc_runs.py",
                "--bc_dir", str(checkpoint),
                "--output", str(eval_dir),
                "--start_seed", str(args.eval_start_seed),
                "--episodes", str(args.eval_episodes),
                "--viz", "none",
                "--isaaclab", str(args.isaaclab),
            ]
            if args.corrections_as_first:
                eval_cmd.append("--corrections_as_first")
            if args.action_repeat != 1:
                eval_cmd += ["--action_repeat", str(args.action_repeat)]
            if args.retries != 1:
                eval_cmd += ["--retries", str(args.retries)]
            if args.max_repicks:
                eval_cmd += ["--max_repicks", str(args.max_repicks)]
            if args.eval_parallel_envs != 1:
                eval_cmd += ["--parallel_envs", str(args.eval_parallel_envs)]
            print(f"[EVAL] round={r+1} {args.eval_episodes} episodes", flush=True)
            with (round_dir / "eval.log").open("w") as f:
                subprocess.run(eval_cmd, cwd=ROOT, stdout=f,
                               stderr=subprocess.STDOUT, check=True)
            report["eval"] = json.loads(
                (eval_dir / "summary.json").read_text())
            print("[EVAL] " + json.dumps(report["eval"]), flush=True)

            if best is None or eval_key(report["eval"]) > eval_key(best["eval"]):
                best = {"round": r + 1, "eval": report["eval"], "checkpoint": str(checkpoint)}
                temp_best = output / f"best_tmp_{time.time_ns()}"
                shutil.copytree(checkpoint, temp_best)
                (temp_best / "best.json").write_text(json.dumps(best, indent=2))
                if (output / "best").exists():
                    shutil.rmtree(output / "best")
                temp_best.rename(output / "best")
                print(f"[BEST] round={r+1} success={report['eval']['success_count']}"
                      f"/{report['eval']['episodes']}", flush=True)
            elif (args.rollback_margin and report["eval"]["success_rate"]
                  < best["eval"]["success_rate"] - args.rollback_margin):
                next_checkpoint = Path(best["checkpoint"])
                report["rolled_back_to"] = best["round"]
                print(f"[ROLLBACK] round={r+1} success {report['eval']['success_rate']:.2f} < "
                      f"best {best['eval']['success_rate']:.2f} - {args.rollback_margin}: "
                      f"next round starts from round {best['round']}", flush=True)
        report["next_checkpoint"] = str(next_checkpoint)

        report_path = round_dir / "report.json"
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        tmp.replace(report_path)

        print(
            "[CHECKPOINT] Saved:", checkpoint,
            flush=True
        )

        # The updated policy becomes the next round's policy (or the best one after a rollback).
        current = next_checkpoint

        print(
            "[PPO_ROUND] " + json.dumps(report),
            flush=True
        )

    final_dir = output / "final"
    temp_final = output / f"final_tmp_{time.time_ns()}"

    shutil.copytree(current, temp_final)

    if final_dir.exists():
        backup = output / f"previous_final_{time.time_ns()}"
        final_dir.rename(backup)

    temp_final.rename(final_dir)

    print(
        "[COMPLETE] Final model:",
        output / "final",
        flush=True
    )
    if best is not None:
        print(f"[COMPLETE] Best evaluated model: {output / 'best'} (round {best['round']}, "
              f"{best['eval']['success_count']}/{best['eval']['episodes']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\\n[INTERRUPTED] Training stopped by user. "
            "Completed round checkpoints are preserved. "
            "Use --resume to continue.",
            flush=True
        )
        sys.exit(130)
