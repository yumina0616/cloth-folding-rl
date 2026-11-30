"""Compare BC, PPO and low-level Diffusion on matched seeds."""

import argparse
import json
import subprocess
from pathlib import Path
from scripts.learning.training_progress import progress

from scripts.learning.evaluate_multi import (
    evaluate as evaluate_baseline,
    summarize,
)


ROOT = Path(__file__).resolve().parents[2]


def build_diffusion_command(args, seed, result_path):

    return [
        str(args.isaaclab),
        "-p",
        "scripts/diffusion/run_diffusion_policy.py",
        "--task", "evaluate",
        "--bc_dir", str(args.bc_dir),
        "--diffusion_checkpoint", str(args.diffusion_checkpoint),
        "--result_output", str(result_path),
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
        "--retries", "1",
        "--settle_seconds", "0.5",
        "--max_corrections", str(args.max_corrections),
        "--final_settle_seconds", str(args.final_settle_seconds),
        "--terminal_settle_seconds", str(args.terminal_settle_seconds),
        "--viz", "none",
        "presets=isaacsim_physx",
    ]


def evaluate_diffusion(args, seed, log):

    result_path = log.with_suffix(".json")

    cmd = build_diffusion_command(
        args,
        seed,
        result_path,
    )

    with log.open("w", encoding="utf-8") as file:

        subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=file,
            stderr=subprocess.STDOUT,
            check=True,
        )

    if not result_path.is_file():
        raise RuntimeError(
            f"Missing Diffusion result: {result_path}"
        )

    result = json.loads(
        result_path.read_text(encoding="utf-8")
    )

    if not result["completed"]:
        raise RuntimeError(
            f"Incomplete evaluation: {log}"
        )

    if result["seed"] != seed:
        raise RuntimeError(
            f"Seed mismatch: {log}"
        )

    lines = log.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    initial = [
        json.loads(line[len("[INIT] "):])
        for line in lines
        if line.startswith("[INIT] {")
    ]

    if len(initial) != 1 or initial[0]["seed"] != seed:
        raise RuntimeError(
            f"Invalid initial condition: {log}"
        )

    result["initial"] = initial[0]

    events = result["transitions"]

    for key in (
        "slipped",
        "dropped",
        "timeout",
        "lift_verified",
    ):
        result[key] = any(
            event.get(key, False)
            for event in events
        )

    result["pick_failed"] = any(
        event["event"] == "pick"
        and not event["initialized"]
        for event in events
    )

    return result


def check_matched_initial_conditions(results):

    if not results:
        raise ValueError("No evaluation results")

    reference = results[0]["initial"]

    for result in results[1:]:

        if result["initial"] != reference:
            raise RuntimeError(
                "Unmatched initial conditions"
            )


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--bc_dir", type=Path, required=True
    )

    parser.add_argument(
        "--ppo_dir", type=Path, required=True
    )

    parser.add_argument(
        "--diffusion_checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output", type=Path, required=True
    )

    parser.add_argument(
        "--episodes", type=int, default=10
    )

    parser.add_argument(
        "--start_seed", type=int, default=1000
    )

    parser.add_argument(
        "--max_low_steps", type=int, default=5000
    )

    parser.add_argument(
        "--max_iterations", type=int, default=20000
    )

    parser.add_argument(
        "--pos_jitter", type=float, default=0.03
    )

    parser.add_argument(
        "--yaw_jitter", type=float, default=30.0
    )

    parser.add_argument(
        "--max_corrections", type=int, default=2
    )

    parser.add_argument(
        "--final_settle_seconds",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--terminal_settle_seconds",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--isaaclab",
        type=Path,
        default=Path.home() / "IsaacLab/isaaclab.sh",
    )

    args = parser.parse_args()

    if min(
        args.episodes,
        args.max_low_steps,
        args.max_iterations,
    ) < 1:
        parser.error("Counts and limits must be positive")

    args.bc_dir = args.bc_dir.resolve()
    args.ppo_dir = args.ppo_dir.resolve()

    args.diffusion_checkpoint = (
        args.diffusion_checkpoint.resolve()
    )

    args.isaaclab = args.isaaclab.resolve()

    for folder in (args.bc_dir, args.ppo_dir):

        for name in (
            "high_bc_ppo.zip",
            "low_bc_ppo.zip",
            "low_action_bounds.json",
        ):
            path = folder / name

            if not path.is_file():
                raise FileNotFoundError(path)

    if not args.diffusion_checkpoint.is_file():
        raise FileNotFoundError(
            args.diffusion_checkpoint
        )

    output = args.output.resolve()

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    models = {
        "bc": args.bc_dir,
        "ppo": args.ppo_dir,
        "diffusion": args.diffusion_checkpoint,
    }

    results = {
        name: [] for name in models
    }

    for name in models:
        (output / name).mkdir()

    seeds = list(range(
        args.start_seed,
        args.start_seed + args.episodes,
    ))

    for seed in progress(
        seeds,
        len(seeds),
        "BC/PPO/Diffusion evaluation seeds",
    ):

        current_results = []

        for name, checkpoint in models.items():

            folder = output / name

            log = folder / f"episode_{seed}.log"

            print(
                f"[EVALUATE] model={name} seed={seed}",
                flush=True,
            )

            if name == "diffusion":

                result = evaluate_diffusion(
                    args, seed, log
                )

            else:

                result = evaluate_baseline(
                    args,
                    checkpoint,
                    seed,
                    log,
                )

            write_json(
                folder / f"episode_{seed}.json",
                result,
            )

            results[name].append(result)

            current_results.append(result)

            print(
                "[RESULT] " + json.dumps({
                    "model": name,
                    "seed": seed,
                    "success": result["success"],
                    "iou": result["shape_metrics"]["iou"],
                    "slipped": result["slipped"],
                    "timeout": result["timeout"],
                }),
                flush=True,
            )

        check_matched_initial_conditions(
            current_results
        )

    summary = {
        name: summarize(model_results)
        for name, model_results in results.items()
    }

    summary["models"] = {
        name: str(path)
        for name, path in models.items()
    }

    summary["diffusion_high_checkpoint"] = str(
        args.bc_dir / "high_bc_ppo.zip"
    )

    summary["seeds"] = seeds

    write_json(
        output / "comparison.json",
        summary,
    )

    print(
        "[COMPARISON] " + json.dumps(summary),
        flush=True,
    )

    print("[COMPLETE]", output, flush=True)


if __name__ == "__main__":
    main()
