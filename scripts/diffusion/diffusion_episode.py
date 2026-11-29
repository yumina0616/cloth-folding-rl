"""Execute a diffusion-controlled folding episode."""

import numpy as np
import torch

from scripts.learning.policy_contract import (
    decode_action,
    encode_observation,
    encode_low_observation,
)

from scripts.rl.fold_mdp import pair_distances


def as_numpy(value):
    if hasattr(value, "torch"):
        value = value.torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def policy_observation(bridge, level):
    state = bridge.observation()

    corners = as_numpy(state["corners_w"])[0]
    pair_index = int(as_numpy(state["pair_index"])[0])
    correction = bool(as_numpy(state["correction"])[0])

    if level == "high":
        return encode_observation(
            corners,
            bridge.pairs,
            "physical",
            pair_index,
            correction,
        )

    if level != "low":
        raise ValueError("Unknown policy level")

    return encode_low_observation(
        corners,
        as_numpy(state["tcp_w"])[0],
        as_numpy(state["ik_action_root"])[0],
        pair_index,
        bool(as_numpy(state["grasping"])[0]),
        as_numpy(state["pair_distances_m"])[0],
        correction,
    )


def run_diffusion_episode(
    bridge,
    high_model,
    agent,
    *,
    max_iterations,
    oracle_pick=False,
):
    if bridge.n != 1:
        raise ValueError("Expected exactly one environment")

    if max_iterations < 1:
        raise ValueError("Invalid iteration limit")

    agent.reset()

    log = []
    total_reward = 0.0
    total_low_steps = 0
    total_plans = 0

    for _ in range(max_iterations):

        phase = int(bridge.phase[0].item())

        if phase == bridge.DONE:
            break

        if phase == bridge.PICK:

            # Never reuse observations or actions from another pick.
            agent.reset()

            obs = policy_observation(bridge, "high")

            output, _ = high_model.predict(
                obs,
                deterministic=True,
            )

            pick_xy = decode_action(output)

            source = bridge.pairs[
                int(bridge.pair_index[0])
            ][0]

            source_tensor = torch.tensor(
                [source],
                device=bridge.device,
            )

            reference_xy = as_numpy(
                bridge.ex.grasp_target(source_tensor)
            )[0, :2]

            predicted_xy = pick_xy.copy()

            if oracle_pick:
                pick_xy = reference_xy.copy()

            print(
                "[DIFFUSION] Pick predicted:",
                predicted_xy.tolist(),
                "reference:",
                reference_xy.tolist(),
                flush=True,
            )

            _, info = bridge.begin_pick(
                torch.as_tensor(
                    pick_xy[None, :],
                    device=bridge.device,
                )
            )

            skipped = (
                "correction_skipped" in info
                and bool(info["correction_skipped"][0])
            )

            log.append({
                "event": "correction_skipped" if skipped else "pick",
                "pair_index": int(bridge.pair_index[0]),
                "world_pick_xy": pick_xy.tolist(),
                "initialized": bool(
                    info["pick_initialized"][0]
                ),
                "grasp_verified": bool(info.get(
                    "grasp_verified", info["pick_initialized"]
                )[0]),
                "grasp_attempts": int(info.get(
                    "grasp_attempts", info["pick_initialized"].long()
                )[0]),
                "grasp_retry_count": int(info.get(
                    "grasp_retry_count", torch.zeros_like(
                        info["pick_initialized"], dtype=torch.long
                    )
                )[0]),
            })

            continue

        if phase == bridge.CARRY:

            obs = policy_observation(
                bridge,
                "low",
            )

            previous_plans = agent.plan_count

            command = agent.predict_command(obs)

            total_plans += (
                agent.plan_count - previous_plans
            )

            total_low_steps += 1

            root_action = torch.as_tensor(
                command[None, :],
                device=bridge.device,
            )

        elif phase == bridge.SETTLE:

            # Settling must not generate new policy actions.
            root_action = (
                bridge.ex.action.detach().clone()
            )

        else:
            raise RuntimeError(
                f"Unknown bridge phase: {phase}"
            )

        _, reward, _, info = bridge.step_low_level(
            root_action
        )

        total_reward += float(reward[0])

        if "slip_event" in info and bool(info["slip_event"][0]):
            log.append({
                "event": "slip",
                "slipped": True,
                "pair_index": int(info["pair_index"][0]),
                "low_steps": int(bridge.low_steps[0]),
                "reward": float(reward[0]),
                "invalid": bool(info["invalid"][0]),
            })

        new_phase = int(bridge.phase[0].item())

        if phase == bridge.CARRY and new_phase != bridge.CARRY:
            # Discard queued actions after release or failure.
            agent.reset()

        if (
            bool(info["released"][0])
            or bool(info["fold_success"][0])
            or bool(info["invalid"][0])
            or new_phase == bridge.PICK
        ):
            log.append({
                "event": "low_transition",
                "phase": new_phase,
                "pair_index": int(info["pair_index"][0]),
                "released": bool(info["released"][0]),
                "invalid": bool(info["invalid"][0]),
                "dropped": bool(
                    info["status"]["dropped"][0]
                ),
                "slipped": bool(
                    info["status"]["slipped"][0]
                ),
                "lift_verified": bool(
                    info["status"]["lift_verified"][0]
                ),
                "timeout": bool(info["timeout"][0]),
                "low_steps": int(bridge.low_steps[0]),
                "correction_count": int(
                    bridge.correction_count[0]
                ),
                "reward": float(reward[0]),
            })

    completed = int(bridge.phase[0]) == bridge.DONE

    agent.reset()

    if not completed:
        raise RuntimeError(
            "Evaluation exceeded max_iterations"
        )

    final_distances = pair_distances(
        bridge.ex.corners(),
        bridge.pairs,
    )[0]

    corner_success = bool(
        (final_distances <= bridge.threshold).all()
        and not bool(bridge.invalid[0])
        and int(bridge.initial_pairs_completed[0]) == 2
        and completed
    )

    return {
        "method": "high_bc_low_diffusion",
        "completed": completed,
        "correction_count": int(
            bridge.correction_count[0]
        ),
        "invalid": bool(bridge.invalid[0]),
        "pair_distances_m": as_numpy(
            final_distances
        ).tolist(),
        "success": corner_success,
        "total_reward": total_reward,
        "total_low_steps": total_low_steps,
        "diffusion_plans": total_plans,
        "transitions": log,
    }
