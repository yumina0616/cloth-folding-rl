"""Evaluate high-level BC and low-level Diffusion in Isaac Lab."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.diffusion.diffusion_agent import (
    DiffusionAgent,
)

from scripts.diffusion.diffusion_episode import (
    run_diffusion_episode,
)

from scripts.learning.policy_contract import (
    VERSION,
    HIGH_OBS_SIZE,
)


def load_high_bc(path, device="cpu"):

    from stable_baselines3 import PPO

    model = PPO.load(
        Path(path),
        device=device,
    )

    if getattr(model, "cloth_contract", None) != VERSION:
        raise ValueError("High BC contract mismatch")

    if getattr(model, "cloth_policy_level", None) != "high":
        raise ValueError("Expected high-level BC checkpoint")

    if "physical" not in getattr(
        model, "cloth_training_modes", []
    ):
        raise ValueError("High BC requires physical training data")

    if (
        model.observation_space.shape != (HIGH_OBS_SIZE,)
        or model.action_space.shape != (2,)
    ):
        raise ValueError("High BC dimension mismatch")

    return model


def main():

    # Reuse the baseline runner's environment dependencies and parser.
    from scripts.learning import run_policy as baseline

    parser = baseline.build_parser()

    parser.description = __doc__

    parser.add_argument(
        "--diffusion_checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--diffusion_device",
        default=None,
    )

    parser.add_argument(
        "--result_output",
        type=Path,
        default=Path("runs/diffusion/evaluation.json"),
    )

    baseline.apply_config_defaults(
        parser,
        sys.argv[1:],
    )

    baseline.add_launcher_args(parser)

    args, hydra_args = baseline.setup_preset_cli(parser)

    if args.task != "evaluate":
        parser.error("Diffusion runner supports evaluation only")

    if args.grasp_mode != "physical":
        parser.error("Diffusion requires physical grasp mode")

    if args.num_envs != 1 or args.episodes != 1:
        parser.error("Use one environment and episode per process")

    if (
        args.max_low_steps < 1
        or args.max_iterations < 1
        or args.settle_seconds < 0
        or args.final_settle_seconds < 0
        or args.terminal_settle_seconds < 0
        or args.max_corrections < 0
        or args.success_distance <= 0
    ):
        parser.error("Invalid evaluation settings")

    sys.argv = [sys.argv[0], *hydra_args]

    high_path = args.bc_dir / "high_bc_ppo.zip"

    high_model = load_high_bc(
        high_path,
        device=args.device,
    )

    agent = DiffusionAgent.load(
        args.diffusion_checkpoint,
        device=args.diffusion_device or args.device,
        seed=args.seed,
    )

    cfg, _ = baseline.resolve_cloth_task_config(
        "Isaac-Lift-Cloth-Franka",
        "",
    )

    cfg.seed = args.seed

    rng = random.Random(args.seed)

    start_x = args.cloth_x + rng.uniform(
        -args.pos_jitter,
        args.pos_jitter,
    )

    start_y = args.cloth_y + rng.uniform(
        -args.pos_jitter,
        args.pos_jitter,
    )

    start_yaw = args.cloth_yaw_deg + (
        rng.uniform(
            -args.yaw_jitter,
            args.yaw_jitter,
        )
        if args.yaw_jitter
        else 0.0
    )

    print("[INIT]", json.dumps({
        "seed": args.seed,
        "x": start_x,
        "y": start_y,
        "yaw_deg": start_yaw,
    }), flush=True)

    cfg.sim.device = args.device

    material = cfg.scene.deformable.spawn.physics_material

    material.surface_bend_stiffness = args.bend_stiffness
    material.youngs_modulus = args.youngs_modulus
    material.surface_thickness = args.cloth_thickness
    material.density = args.cloth_density

    if args.poissons_ratio is not None:
        material.poissons_ratio = args.poissons_ratio

    if args.damping is not None:
        material.elasticity_damping = args.damping
        material.bend_damping = args.damping

    if args.cloth_friction is not None:

        material.dynamic_friction = args.cloth_friction

        material.static_friction = (
            args.cloth_static_friction
            if args.cloth_static_friction is not None
            else args.cloth_friction
        )

    cfg.scene.deformable.spawn.deformable_props.self_collision = True

    cfg.scene.deformable.spawn.size = (
        args.cloth_size,
        args.cloth_size,
    )

    cfg.scene.deformable.spawn.edge_refinement = args.mesh_refinement

    cfg.scene.deformable.init_state.pos = (
        start_x,
        start_y,
        .012,
    )

    cfg.scene.deformable.init_state.rot = (
        1.0, 0.0, 0.0, 0.0
    )

    cfg.scene.table.spawn.size = (
        args.table_length,
        args.table_width,
        1.05,
    )

    if args.table_friction is not None:

        cfg.scene.table.spawn.physics_material = (
            baseline.sim_utils.RigidBodyMaterialCfg(
                static_friction=(
                    args.table_static_friction
                    if args.table_static_friction is not None
                    else args.table_friction
                ),
                dynamic_friction=args.table_friction,
                restitution=0.,
                friction_combine_mode="min",
            )
        )

    baseline.configure_fold_cfg(
        cfg,
        1,
        grasp_mode=args.grasp_mode,
        open_width=args.open_width,
        finger_friction=args.finger_friction,
        finger_static_friction=args.finger_static_friction,
        gripper_effort=args.gripper_effort,
    )

    table_top = (
        float(cfg.scene.table.init_state.pos[2])
        + 1.05 / 2
    )

    with baseline.launch_simulation(cfg, args):

        env = baseline.gym.make(
            "Isaac-Lift-Cloth-Franka",
            cfg=cfg,
        )

        executor = None

        try:

            env.reset()

            with torch.no_grad():

                executor = baseline.BatchedFoldExecutor(
                    env,
                    grasp_mode=args.grasp_mode,
                    table_z=table_top,
                    cloth_thickness=args.cloth_thickness,
                    open_width=args.open_width,
                    press_depth=args.press_depth,
                    retries=args.retries,
                )

                executor.hold(120)

                if start_yaw != 0.0:

                    rotated = baseline.rotate_nodes_about_center(
                        executor.nodes()[0],
                        math.radians(start_yaw),
                    ).unsqueeze(0).contiguous()

                    cloth = executor.cloth

                    for name, values in (
                        ("write_nodal_pos_to_sim", rotated),
                        (
                            "write_nodal_velocity_to_sim",
                            torch.zeros_like(rotated),
                        ),
                    ):
                        writer = (
                            getattr(cloth, name + "_index", None)
                            or getattr(cloth, name)
                        )

                        writer(values, env_ids=[0])

                    executor.hold(120)

                executor.detect_corners()

                measured_yaw = math.degrees(
                    baseline.cloth_yaw_from_corners(
                        executor.corners()[0]
                    )
                )

                initial_corners = executor.corners().clone()

                root = executor.robot.data.root_pos_w

                root_xy = baseline._as_numpy(root)[0, :2]

                robot_xy = torch.as_tensor(
                    root_xy,
                    device=executor.device,
                )

                yaw = baseline.cloth_yaw_from_corners(
                    initial_corners[0]
                )

                pairs = baseline.axis_pairs(
                    initial_corners[0],
                    robot_xy,
                    "y",
                    yaw,
                )

                def shape_success_fn(i):

                    ok, _ = baseline.fold_shape_success(
                        executor.nodes()[i],
                        initial_corners[i],
                        executor.corners()[i],
                        pairs,
                        min_iou=args.shape_iou_threshold,
                        cloth_size=args.cloth_size,
                    )

                    return bool(ok)

                bridge = baseline.HybridPPOBridge(
                    executor,
                    pairs,
                    success_threshold=args.success_distance,
                    settle_seconds=args.settle_seconds,
                    final_settle_seconds=args.final_settle_seconds,
                    terminal_settle_seconds=args.terminal_settle_seconds,
                    max_corrections=args.max_corrections,
                    retreat_after_release=True,
                    max_low_steps=args.max_low_steps,
                    shape_success_fn=shape_success_fn,
                )

                result = run_diffusion_episode(
                    bridge,
                    high_model,
                    agent,
                    max_iterations=args.max_iterations,
                    oracle_pick=args.oracle_pick,
                )

                shape_ok, shape_metrics = baseline.fold_shape_success(
                    executor.nodes()[0],
                    initial_corners[0],
                    executor.corners()[0],
                    pairs,
                    min_iou=args.shape_iou_threshold,
                    cloth_size=args.cloth_size,
                )

                result["corner_success"] = result["success"]
                result["shape_success"] = bool(shape_ok)
                result["shape_metrics"] = shape_metrics

                result["success"] = bool(
                    result["corner_success"] and shape_ok
                )

                result.update({
                    "contract": VERSION,
                    "seed": args.seed,
                    "start_x": start_x,
                    "start_y": start_y,
                    "start_yaw_deg": start_yaw,
                    "measured_yaw_deg": measured_yaw,
                    "high_checkpoint": str(high_path),
                    "low_checkpoint": str(
                        args.diffusion_checkpoint
                    ),
                    "oracle_pick": args.oracle_pick,
                    "obs_horizon": agent.obs_horizon,
                    "pred_horizon": agent.pred_horizon,
                    "action_horizon": agent.action_horizon,
                    "success_distance": args.success_distance,
                    "shape_iou_threshold": args.shape_iou_threshold,
                })

                args.result_output.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                temporary = args.result_output.with_suffix(".tmp")

                temporary.write_text(
                    json.dumps(
                        result,
                        indent=2,
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )

                temporary.replace(args.result_output)

                print(
                    "DIFFUSION_EVAL "
                    + json.dumps(result),
                    flush=True,
                )

        finally:

            try:
                if executor is not None:
                    executor.release_all()
            finally:
                env.close()


if __name__ == "__main__":
    main()
