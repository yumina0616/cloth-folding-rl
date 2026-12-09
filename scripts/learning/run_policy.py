"""Evaluate separate high/low BC checkpoints in the Isaac cloth-folding executor.

This runner replaces the legacy four-dimensional pick+place policy evaluation.
It runs ONE fresh Isaac episode per invocation because BatchedFoldExecutor and
HybridPPOBridge do not yet implement a safe full cloth/robot reset.

A limited --task ppo mode collects ONE complete on-policy episode and runs
one update for each separate actor-critic. It is a connection test, NOT a
validated multi-episode training loop: safe per-environment cloth reset and
long-horizon rollout batching remain unimplemented.

Example (Isaac Lab Python, from the repository root):
  ... -u scripts/learning/run_policy.py --task evaluate \
      --bc_dir runs/learning/bc_hierarchical --grasp_mode physical \
      --viz none presets=isaacsim_physx
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "scripts" / "grasp"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import setup_preset_cli
from task_config_compat import resolve_cloth_task_config
import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401: register Isaac-Lift-Cloth-Franka

from rectangular_fold_geometry import (
    rectangular_pairs, axis_pairs,
    cloth_yaw_from_corners, rotate_nodes_about_center,
)
from run_config import DEFAULT_CONFIG, apply_config_defaults
from scripts.learning.policy_contract import (
    VERSION, decode_action, decode_low_action,
    decode_low_policy_action,
    encode_observation, encode_low_observation,
    HIGH_OBS_SIZE, LOW_OBS_SIZE,
)
from scripts.rl.fold_executor import BatchedFoldExecutor, configure_fold_cfg
from scripts.rl.hybrid_ppo_bridge import HybridPPOBridge
from scripts.rl.fold_mdp import PICK_FAIL_PENALTY, SUCCESS_BONUS, pair_distances
from scripts.metrics.fold_shape_metric import fold_shape_success


def _as_numpy(tensor):
    if hasattr(tensor, "torch"):
        tensor = tensor.torch
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


LOW_VARIANT = {"format": None, "pairs": None, "workspace": None, "lookahead": None}
HIGH_VARIANT = {"format": None, "pairs": None, "low": None, "high": None}
PRE_CORRECTION_VIEW = {"path": None, "done": False}
# When True, the policies see the correction flag as 0 (corrections handled like first folds).
# The logged trajectory keeps the real flag.
# Low-level decision interval: one policy decision is held for k physics steps
# (1/120 s each). k=1 is the BC training setting.
ACTION_REPEAT = {"k": 1}
CORRECTIONS_AS_FIRST = {"on": False}  # capture once, right before the first correction pick


def capture_view(path, hold):
    """Save a GUI viewport capture (needs --viz kit). hold(n) advances the renderer n frames."""
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        viewport = get_active_viewport()
        if viewport is None:
            print("[BC] view not saved: no active viewport (headless?)", flush=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        capture_viewport_to_file(viewport, str(path))
        hold(30)  # the capture is written by the renderer over the next frames
        print(f"[BC] view saved: {path}", flush=True)
    except Exception as exc:
        print(f"[BC] view not saved: {type(exc).__name__}: {exc}", flush=True)


TRAJECTORY = []
# Per policy step: finger joint applied effort (2), computed effort (2), joint position (2)
GRIPPER_LOG = {"rows": [], "ids": None, "warned": False}


def log_gripper(robot):
    try:
        if GRIPPER_LOG["ids"] is None:
            GRIPPER_LOG["ids"] = list(robot.find_joints("panda_finger_joint.*")[0])
            print(f"[BC] gripper log joints {GRIPPER_LOG['ids']}", flush=True)
        ids = GRIPPER_LOG["ids"]
        d = robot.data
        row = [float(v) for name in ("applied_torque", "computed_torque", "joint_pos")
               for v in _as_numpy(getattr(d, name))[0, ids]]
        GRIPPER_LOG["rows"].append(row)
    except Exception as exc:
        if not GRIPPER_LOG["warned"]:
            print(f"[BC] gripper log failed: {type(exc).__name__}: {exc}", flush=True)
            GRIPPER_LOG["warned"] = True  # per policy step: raw 29-D observation and the 8-D command sent (filled when --trajectory is set)


def load_bc_models(bc_dir, grasp_mode, device="cpu"):
    """Load two independently pretrained PPO actors and their low-action bounds."""
    from stable_baselines3 import PPO

    bc_dir = Path(bc_dir)
    bounds_file = bc_dir / "low_action_bounds.json"
    data = json.loads(bounds_file.read_text(encoding="utf-8"))
    if data.get("contract") != VERSION or data.get("action_frame") != "robot_root":
        raise ValueError("Low-level action bounds do not match the policy contract/coordinate frame")
    low = np.asarray(data["low"], dtype=np.float32)
    high = np.asarray(data["high"], dtype=np.float32)
    if low.shape not in ((4,), (8,)) or high.shape != low.shape or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high <= low):
        raise ValueError("Invalid saved low-level action bounds")

    LOW_VARIANT["format"] = data.get("low_policy_format")
    LOW_VARIANT["pairs"] = [tuple(p) for p in data["pairs"]] if "pairs" in data else None
    LOW_VARIANT["workspace"] = ((np.asarray(data["workspace_low"], np.float32), np.asarray(data["workspace_high"], np.float32))
                                if "workspace_low" in data else None)
    if LOW_VARIANT["format"] is not None:
        print(f"[BC] command workspace clamp: {data.get('workspace_low')} .. {data.get('workspace_high')}", flush=True)
    low_obs_size = LOW_OBS_SIZE
    high_obs_size = HIGH_OBS_SIZE
    HIGH_VARIANT["format"] = data.get("high_policy_format")
    if HIGH_VARIANT["format"] is not None:
        from scripts.learning import low_features as lf
        if HIGH_VARIANT["format"] != lf.HIGH_FORMAT:
            raise ValueError(f"Unknown high_policy_format {HIGH_VARIANT['format']}")
        HIGH_VARIANT["pairs"] = [tuple(p) for p in data["high_pairs"]]
        HIGH_VARIANT["low"] = np.asarray(data["high_low"], dtype=np.float32)
        HIGH_VARIANT["high"] = np.asarray(data["high_high"], dtype=np.float32)
        high_obs_size = lf.HIGH_FEATURE_SIZE
        print(f"[BC] high-level variant {HIGH_VARIANT['format']}", flush=True)
    if LOW_VARIANT["format"] is not None:
        from scripts.learning import low_features as lf
        LOW_VARIANT["lookahead"] = data.get("lookahead_steps")
        if LOW_VARIANT["format"] not in (lf.FORMAT, lf.LOOKAHEAD_FORMAT):
            raise ValueError(f"Unknown low_policy_format {LOW_VARIANT['format']}")
        low_obs_size = lf.FEATURE_SIZE
        print(f"[BC] low-level variant {LOW_VARIANT['format']} (lookahead {LOW_VARIANT['lookahead']}), pairs {LOW_VARIANT['pairs']}", flush=True)

    models = {}
    for level, expected_obs, expected_act in (
        ("high", high_obs_size, 2), ("low", low_obs_size, len(low))
    ):
        path = bc_dir / (level + "_bc_ppo.zip")
        model = PPO.load(path, device=device)
        if getattr(model, "cloth_contract", None) != VERSION:
            raise ValueError(f"{path}: model uses a different policy contract")
        if getattr(model, "cloth_policy_level", None) != level:
            raise ValueError(f"{path}: checkpoint belongs to a different policy level")
        if grasp_mode not in getattr(model, "cloth_training_modes", []):
            raise ValueError(f"{path}: no BC demonstrations for grasp_mode={grasp_mode}")
        if model.observation_space.shape != (expected_obs,) or model.action_space.shape != (expected_act,):
            raise ValueError(f"{path}: observation/action dimensions do not match")
        models[level] = model
    return models["high"], models["low"], low, high


def policy_observation(bridge, grasp_mode, level):
    """Encode the SAME observation order as the BC dataset (one environment only)."""
    state = bridge.observation()
    corners = _as_numpy(state["corners_w"])[0]
    pair_idx = int(_as_numpy(state["pair_index"])[0])
    correction = bool(_as_numpy(state["correction"])[0])

    if level == "high":
        return encode_observation(
            corners, bridge.pairs, grasp_mode,
            pair_idx, correction,
        )
    if level != "low":
        raise ValueError("Expected high or low policy")
    tcp = _as_numpy(state["tcp_w"])[0]
    previous = _as_numpy(state["ik_action_root"])[0]
    grasping = bool(_as_numpy(state["grasping"])[0])
    distances = _as_numpy(state["pair_distances_m"])[0]
    return encode_low_observation(
        corners, tcp, previous, pair_idx,
        grasping, distances, correction,
    )


CRITIC_EXTRA_DIM = 39


def critic_observation(bridge, policy_obs):
    """Policy input + privileged state for the asymmetric critic (training only).

    The actor never sees this. Adds what decides success but the policy
    features leave out: the full corner/TCP state, where the held vertex sits
    relative to the TCP (a slip precursor), a cloth-shape summary, and
    progress/time (the step penalty and timeout make value time dependent).
    """
    ex = bridge.ex
    corners = _as_numpy(ex.corners())[0].reshape(-1)                  # 12
    tcp = _as_numpy(ex.tcp())[0]                                      # 3
    nodes = _as_numpy(ex.nodes())[0]                                  # (V, 3)
    distances = _as_numpy(pair_distances(ex.corners(), bridge.pairs))[0]  # 2
    held = int(_as_numpy(ex.held_vertex)[0])
    held_offset = (nodes[held] - tcp) if held >= 0 else np.zeros(3)   # 3
    lo, hi = nodes.min(0), nodes.max(0)
    shape = np.concatenate([nodes.mean(0), nodes.std(0), lo, hi,      # 12 + 1
                            [float((nodes[:, 2] > lo[2] + 0.01).mean())]])
    progress_state = np.array([
        float(held >= 0),
        float(_as_numpy(bridge.pair_index)[0]),
        float(_as_numpy(bridge.initial_pairs_completed)[0]),
        float(_as_numpy(bridge.correction_count)[0]),
        float(_as_numpy(bridge.low_steps)[0]) / float(bridge.max_low_steps),
        float(_as_numpy(bridge.policy_steps)[0] + _as_numpy(bridge.settle_steps)[0]) / 10000.0,
    ])                                                                # 6
    extra = np.concatenate([corners, tcp, distances, held_offset, shape, progress_state])
    assert extra.shape == (CRITIC_EXTRA_DIM,), extra.shape
    return np.concatenate([np.asarray(policy_obs, dtype=np.float32),
                           extra.astype(np.float32)])


def high_policy_input(obs):
    """Raw 33-D high observation -> (model input, decode(model output) -> world pick XY).

    Shared by evaluation and PPO collection so both feed the policy exactly
    what it was trained on (clothframe_high_v1 features, correction flag).
    """
    if CORRECTIONS_AS_FIRST["on"]:
        obs = obs.copy(); obs[-1] = 0.0  # last high-level entry = correction flag
    if HIGH_VARIANT["format"] is None:
        return obs, decode_action
    from scripts.learning import low_features as lf
    features = lf.encode_high_features(obs, HIGH_VARIANT["pairs"])[0]

    def decode(output):
        raw = HIGH_VARIANT["low"] + 0.5 * (np.clip(output, -1, 1) + 1) * (HIGH_VARIANT["high"] - HIGH_VARIANT["low"])
        return lf.decode_high_action(obs, raw, HIGH_VARIANT["pairs"])

    return features, decode


def low_policy_input(obs, fixed_quat, lower, upper, pairs):
    """Raw 29-D low observation -> (model input, decode(model output) -> 8-D command, fixed_quat).

    Shared by evaluation and PPO collection (lookahead/delta clothframe
    formats, absolute 4-D and 8-D formats).
    """
    if LOW_VARIANT["format"] is not None:
        from scripts.learning import low_features as lf
        if fixed_quat is None:
            fixed_quat = obs[18:22].copy()
            if [tuple(p) for p in pairs] != LOW_VARIANT["pairs"]:
                raise ValueError("Bridge goal pairs differ from the trained low-level policy")
        policy_obs = obs
        if CORRECTIONS_AS_FIRST["on"]:
            policy_obs = obs.copy(); policy_obs[28] = 0.0  # low-level correction flag
        features = lf.encode_features(policy_obs, LOW_VARIANT["pairs"])[0]
        quat = fixed_quat / np.linalg.norm(fixed_quat)

        def decode(output):
            if LOW_VARIANT["format"] == lf.LOOKAHEAD_FORMAT:
                raw = lower + 0.5 * (np.clip(output, -1, 1) + 1) * (upper - lower)
                xyz, gripper = lf.decode_lookahead(obs, raw, LOW_VARIANT["pairs"], LOW_VARIANT["lookahead"])
            else:
                raw = np.clip(output, -1, 1) * upper
                xyz, gripper = lf.decode_action(obs, raw, LOW_VARIANT["pairs"])
            if LOW_VARIANT["workspace"] is not None:
                # Same protection the absolute format had through its action bounds:
                # keep the command inside the training workspace (+ margin).
                xyz = np.clip(xyz, *LOW_VARIANT["workspace"])
            return np.concatenate([xyz, quat, [gripper]]).astype(np.float32)

        return features, decode, fixed_quat
    if len(lower) == 4:
        if fixed_quat is None:
            fixed_quat = obs[18:22].copy()
        quat = fixed_quat
        return obs, (lambda output: decode_low_policy_action(output, lower, upper, quat)), fixed_quat
    return obs, (lambda output: decode_low_action(output, lower, upper)), fixed_quat


def run_episode(bridge, high_model, low_model, grasp_mode, low_bounds, *, max_iterations, oracle_pick=False):
    """Run one episode using frozen BC policies; no PPO gradient updates."""
    lower, upper = low_bounds
    fixed_quat = None
    log = []
    held_action, hold_left = None, 0
    for _ in range(max_iterations):
        phase = int(bridge.phase[0].item())
        if phase == bridge.DONE:
            if PRE_CORRECTION_VIEW["path"] is not None and not PRE_CORRECTION_VIEW["done"]:
                # No correction happened: the first picture is the state after both pairs were placed
                capture_view(PRE_CORRECTION_VIEW["path"], bridge.ex.hold)
                PRE_CORRECTION_VIEW["done"] = True
            break
        if phase == bridge.PICK:
            if (PRE_CORRECTION_VIEW["path"] is not None and not PRE_CORRECTION_VIEW["done"]
                    and int(bridge.correction_count[0]) > 0):
                # Both pairs placed and the fold check failed: capture before the first re-grasp
                capture_view(PRE_CORRECTION_VIEW["path"], bridge.ex.hold)
                PRE_CORRECTION_VIEW["done"] = True
            fixed_quat = None
            held_action, hold_left = None, 0
            obs = policy_observation(bridge, grasp_mode, "high")
            policy_obs, decode_pick = high_policy_input(obs)
            output, _ = high_model.predict(policy_obs, deterministic=True)
            pick_xy = decode_pick(output)
            source = bridge.pairs[int(bridge.pair_index[0])][0]
            source_tensor = torch.tensor([source], device=bridge.device)
            reference_xy = _as_numpy(bridge.ex.grasp_target(source_tensor))[0, :2]
            predicted_xy = pick_xy.copy()
            if oracle_pick:
                pick_xy = reference_xy.copy()
            print("[BC] Pick predicted:", predicted_xy.tolist(),
                  "reference:", reference_xy.tolist(), flush=True)
            _, info = bridge.begin_pick(torch.as_tensor(pick_xy[None, :], device=bridge.device))
            skipped = ("correction_skipped" in info and bool(info["correction_skipped"][0]))

            log.append({"event": "correction_skipped" if skipped else "pick",
                        "pair_index": int(bridge.pair_index[0]),
                        "world_pick_xy": pick_xy.tolist(),
                        "initialized": bool(info["pick_initialized"][0]),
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
                        )[0])})
        else:
            # SETTLE advances the simulator without taking an additional actor decision.
            if phase == bridge.SETTLE:
                root_action = bridge.ex.action.detach().clone()
                held_action, hold_left = None, 0
            else:
                obs = policy_observation(bridge, grasp_mode, "low")
                policy_obs, decode_command, fixed_quat = low_policy_input(
                    obs, fixed_quat, lower, upper, bridge.pairs)
                if hold_left > 0:
                    # Held decision: keep the policy output (lookahead target), but
                    # decode it against the current state so the hand keeps moving.
                    output = held_action
                    hold_left -= 1
                else:
                    output, _ = low_model.predict(policy_obs, deterministic=True)
                    held_action, hold_left = output, ACTION_REPEAT["k"] - 1
                command = decode_command(output)
                root_action = torch.as_tensor(command[None, :], device=bridge.device)
                TRAJECTORY.append(np.concatenate([obs, command]).astype(np.float32))
                log_gripper(bridge.ex.robot)
            _, reward, _, info = bridge.step_low_level(root_action)

            if "slip_event" in info and bool(info["slip_event"][0]):
                log.append({
                    "event": "slip",
                    "slipped": True,
                    "pair_index": int(info["pair_index"][0]),
                    "low_steps": int(bridge.low_steps[0]),
                    "reward": float(reward[0]),
                    "invalid": bool(info["invalid"][0]),
                })

            if bool(info["released"][0]) or bool(info["fold_success"][0]) or bool(info["invalid"][0]):
                log.append({"event": "low_transition", "phase": int(info["phase"][0]),
                            "pair_index": int(info["pair_index"][0]),
                            "released": bool(info["released"][0]),
                            "invalid": bool(info["invalid"][0]),
                            "dropped": bool(info["status"]["dropped"][0]),
                            "slipped": bool(info["status"]["slipped"][0]),
                            "lift_verified": bool(info["status"]["lift_verified"][0]),
                            "timeout": bool(info["timeout"][0]),
                            "low_steps": int(bridge.low_steps[0]),
                            "reward": float(reward[0])})
    else:
        raise RuntimeError("Evaluation exceeded max_iterations; episode did not finish")
    corners = bridge.ex.corners()
    final_distances = pair_distances(corners, bridge.pairs)[0]
    return {
        "completed": int(bridge.phase[0]) == bridge.DONE,
        "correction_count": int(bridge.correction_count[0]),
        "repick_count": int(getattr(bridge, "repick_count", [0])[0]),
        "invalid": bool(bridge.invalid[0]),
        "pair_distances_m": _as_numpy(final_distances).tolist(),
        "success": bool((final_distances <= bridge.threshold).all() and not bool(bridge.invalid[0])
                        and int(bridge.initial_pairs_completed[0]) == 2
                        and int(bridge.phase[0]) == bridge.DONE),
        "transitions": log,
        # Episode sums of each reward term (same reward as PPO collection).
        **(bridge.reward_log() if hasattr(bridge, "reward_log") else {}),
    }




def collect_ppo_episode(bridge, high_model, low_model,
                        grasp_mode, low_bounds, *,
                        max_iterations, allow_empty_low=False):
    """Collect one fresh, complete on-policy episode from the existing bridge.

    High-level decisions are temporal options: their reward is the sum of the
    subsequent low-level and settling rewards. A low-level trajectory ends on
    each release/failure, even if the full fold proceeds to another pick.
    Never include settling frames as new actor decisions.
    """
    from scripts.rl.ppo_policy_update import PPOTransition, sample_action

    critic_fn = globals().get("critic_observation")  # tests load this function alone

    def _critic_obs(bridge, policy_obs):
        return None if critic_fn is None else critic_fn(bridge, policy_obs)

    lower, upper = low_bounds
    fixed_quat = None
    high_transitions = []
    low_episodes = []
    current_low = []
    pending_high = None
    events = []
    repeat = globals().get("ACTION_REPEAT", {"k": 1})["k"]
    held_action, hold_left = None, 0
    for _ in range(max_iterations):
        phase = int(bridge.phase[0].item())
        if phase == bridge.DONE:
            break
        if phase == bridge.PICK:
            fixed_quat = None
            held_action, hold_left = None, 0
            if pending_high is not None:
                raise RuntimeError("Previous option has not finished")
            obs = policy_observation(bridge, grasp_mode, "high")
            # Same model input/decoding as evaluation (tests load this function alone).
            high_input = globals().get("high_policy_input")
            policy_obs, decode_pick = (high_input(obs) if high_input is not None
                                       else (obs, decode_action))
            raw, value, log_prob = sample_action(high_model, policy_obs)
            pick_xy = decode_pick(raw)
            _, info = bridge.begin_pick(torch.as_tensor(pick_xy[None, :], device=bridge.device))
            # Store what the policy actually saw, so the PPO update matches it.
            pending_high = PPOTransition(policy_obs, raw, log_prob, value, 0.0, False,
                                         critic_obs=_critic_obs(bridge, policy_obs))
            skipped = ("correction_skipped" in info and bool(info["correction_skipped"][0]))

            events.append({
                "event": "correction_skipped" if skipped else "pick",
                "pair_index": int(bridge.pair_index[0]),
                "initialized": bool(info["pick_initialized"][0]),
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

            if skipped:
                # No low-level action was executed.
                # Keep the high-level option until terminal settling ends.
                continue

            if not bool(info["pick_initialized"][0]) and int(bridge.phase[0]) == bridge.PICK:
                # Failed pick within the repick budget: the fold continues with a
                # new high-level decision. This option ends with the penalty only;
                # the earlier carry is not blamed because the fold goes on.
                pending_high.reward += PICK_FAIL_PENALTY
                high_transitions.append(pending_high)
                pending_high = None
                continue

            if not bool(info["pick_initialized"][0]):
                # Failed scripted pick: no low-level action exists for this option.
                pending_high.reward += PICK_FAIL_PENALTY
                pending_high.done = True
                high_transitions.append(pending_high)
                pending_high = None
                if current_low:
                    # The fold ends here: the earlier carry shares this failure.
                    current_low[-1].reward += PICK_FAIL_PENALTY
                    current_low[-1].done = True
                    low_episodes.append(current_low)
                    current_low = []
                break
            continue

        if phase == bridge.CARRY:
            held = hold_left > 0
            obs = policy_observation(bridge, grasp_mode, "low")
            low_input = globals().get("low_policy_input")  # tests load this function alone
            if low_input is not None:
                policy_obs, decode_command, fixed_quat = low_input(
                    obs, fixed_quat, lower, upper, bridge.pairs)
            else:
                policy_obs = obs
                if len(lower) == 4:
                    if fixed_quat is None:
                        fixed_quat = obs[18:22].copy()
                    quat = fixed_quat
                    decode_command = lambda r: decode_low_policy_action(r, lower, upper, quat)
                else:
                    decode_command = lambda r: decode_low_action(r, lower, upper)
            if held:
                # Held decision: keep the policy output (lookahead target) and decode
                # it against the current state, so the hand keeps its normal speed.
                raw = held_action
                hold_left -= 1
            else:
                raw, value, log_prob = sample_action(low_model, policy_obs)
                held_action, hold_left = raw, repeat - 1
            command = decode_command(raw)
            root_action = torch.as_tensor(command[None, :], device=bridge.device)
            _, rewards, _, info = bridge.step_low_level(root_action)
            reward = float(rewards[0].item())
            if held:
                # The reward of held steps belongs to the decision that is held.
                current_low[-1].reward += reward
            else:
                current_low.append(PPOTransition(policy_obs, raw, log_prob, value, reward, False,
                                                 critic_obs=_critic_obs(bridge, policy_obs)))
        elif phase == bridge.SETTLE:
            held_action, hold_left = None, 0
            # No new policy action: give delayed settling reward to the most
            # recent real action (and to its high-level pick option).
            if not current_low and not bool(
                bridge.terminal_settling[0]
            ):
                raise RuntimeError("Settling without any low-level decision")
            root_action = bridge.ex.action.detach().clone()
            _, rewards, _, info = bridge.step_low_level(root_action)
            reward = float(rewards[0].item())
            if current_low:
                current_low[-1].reward += reward
        else:
            raise RuntimeError(f"Unknown bridge phase: {phase}")

        pending_high.reward += reward

        if "slip_event" in info and bool(info["slip_event"][0]):
            events.append({
                "event": "slip",
                "slipped": True,
                "pair_index": int(info["pair_index"][0]),
                "low_steps": int(bridge.low_steps[0]),
                "reward": reward,
                "invalid": bool(info["invalid"][0]),
            })

        new_phase = int(bridge.phase[0].item())
        if new_phase in (bridge.PICK, bridge.DONE):
            events.append({
                "event": "low_transition",
                "slipped": bool(info["status"]["slipped"][0]),
                "dropped": bool(info["status"]["dropped"][0]),
                "lift_verified": bool(info["status"]["lift_verified"][0]),
                "timeout": bool(info["timeout"][0]),
                "released": bool(info["released"][0]),
                "invalid": bool(info["invalid"][0]),
                "low_samples": len(current_low),
            })
            # One low trajectory per whole fold: the first carry keeps
            # going through the next pick, so its GAE return includes the
            # final fold result (success bonus/shape), not just its own carry.
            if current_low and new_phase == bridge.DONE:
                current_low[-1].done = True
                low_episodes.append(current_low)
                current_low = []
            elif not current_low and new_phase != bridge.DONE:
                raise RuntimeError(
                    "Nonterminal option without low-level actions"
                )
            pending_high.done = new_phase == bridge.DONE
            high_transitions.append(pending_high)
            pending_high = None
    else:
        raise RuntimeError("PPO rollout exceeded max_iterations; discarded incomplete data")

    if int(bridge.phase[0].item()) != bridge.DONE or pending_high is not None or current_low:
        raise RuntimeError("PPO rollout incomplete; do not update on partial trajectories")
    if not high_transitions or not high_transitions[-1].done:
        raise RuntimeError("Missing terminal high-level transition")
    # Failed first picks can train high alone, but the two-policy updater
    # explicitly requires both policies to have at least one real sample.
    if not low_episodes and not allow_empty_low:
        raise RuntimeError("No low-level samples; skip the two-policy update")
    bridge.rollout_events = events
    return [high_transitions], low_episodes


def train_one_ppo_episode(bridge, high_model, low_model, grasp_mode, low_bounds,
                          *, max_iterations, output_dir, epochs=4, minibatch_size=64):
    """Collect then update both BC-initialized PPO policies ONCE.

    Only one Isaac scene/episode is supported per process, because the current
    executor has no verified cloth+robot reset. Call a fresh process for another
    episode; do not treat this as a full multi-episode trainer.
    """
    from scripts.rl.ppo_policy_update import update_two_policies

    high_episodes, low_episodes = collect_ppo_episode(
        bridge, high_model, low_model, grasp_mode, low_bounds,
        max_iterations=max_iterations,
    )
    stats = update_two_policies(high_model, low_model, high_episodes,
                                low_episodes, epochs=epochs,
                                minibatch_size=minibatch_size)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    high_model.save(output_dir / "high_ppo_latest")
    low_model.save(output_dir / "low_ppo_latest")
    # Save decoding bounds alongside the updated models for later evaluation.
    from scripts.learning.policy_contract import VERSION
    lower, upper = low_bounds
    (output_dir / "low_action_bounds.json").write_text(
        json.dumps({"contract": VERSION, "action_frame": "robot_root",
                    "action_order": (
                        ["x", "y", "z", "gripper"]
                        if len(lower) == 4 else
                        ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]
                    ),
                    "low": np.asarray(lower).tolist(),
                    "high": np.asarray(upper).tolist()}, indent=2), encoding="utf-8")
    (output_dir / "ppo_update_report.json").write_text(
        json.dumps({"warning": "one episode only; not a multi-episode PPO training run",
                    "high_options": sum(len(ep) for ep in high_episodes),
                    "low_decisions": sum(len(ep) for ep in low_episodes),
                    "update": stats}, indent=2), encoding="utf-8")
    return stats


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["evaluate", "ppo", "collect"], default="evaluate")
    parser.add_argument("--ppo_output", type=Path, default=Path("runs/learning/ppo_single_episode"))
    parser.add_argument(
        "--rollout_output",
        type=Path,
        default=Path("runs/learning/rollout.json"))
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--ppo_minibatch_size", type=int, default=64)
    parser.add_argument("--bc_dir", type=Path, default=Path("runs/learning/bc_hierarchical"))
    parser.add_argument("--grasp_mode", choices=["virtual", "physical"], default="physical")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max_low_steps", type=int, default=5000)
    parser.add_argument("--max_iterations", type=int, default=20000)
    parser.add_argument("--settle_seconds", type=float, default=0.5)
    parser.add_argument("--final_settle_seconds", type=float, default=3.0)
    parser.add_argument("--terminal_settle_seconds", type=float, default=3.0)
    parser.add_argument("--max_corrections", type=int, default=2)
    parser.add_argument("--success_distance", type=float, default=.05)
    parser.add_argument("--cloth_x", type=float, default=.5)
    parser.add_argument("--cloth_y", type=float, default=-.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pos_jitter", type=float, default=0.03)
    parser.add_argument("--yaw_jitter", type=float, default=30.0)
    parser.add_argument("--cloth_yaw_deg", type=float, default=0.0)
    parser.add_argument("--cloth_size", type=float, default=.30)
    parser.add_argument("--mesh_refinement", type=float, default=32.)
    parser.add_argument("--cloth_thickness", type=float, default=.003)
    parser.add_argument("--cloth_density", type=float, default=1000. / 3.)
    parser.add_argument("--youngs_modulus", type=float, default=2e5 / 3.)
    parser.add_argument("--bend_stiffness", type=float, default=2e4 / 108.)
    parser.add_argument("--poissons_ratio", type=float)
    parser.add_argument("--damping", type=float)
    parser.add_argument("--cloth_friction", type=float)
    parser.add_argument("--cloth_static_friction", type=float)
    parser.add_argument("--table_friction", type=float, default=0.8)
    parser.add_argument("--table_static_friction", type=float, default=0.85)
    parser.add_argument("--table_length", type=float, default=1.5)
    parser.add_argument("--table_width", type=float, default=.9)
    parser.add_argument("--open_width", type=float, default=.04)
    parser.add_argument("--press_depth", type=float, default=0.)
    parser.add_argument("--finger_friction", type=float, default=1.5)
    parser.add_argument("--finger_static_friction", type=float, default=2.)
    parser.add_argument("--gripper_effort", type=float, default=70.)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--max_repicks", type=int, default=0,
                        help="Failed picks per episode the high level may redo at a new spot (0 = a failed pick ends the episode)")
    parser.add_argument("--success_bonus", type=float, default=SUCCESS_BONUS,
                        help="Reward for a successful fold (collection reward only)")
    parser.add_argument("--oracle_pick", action="store_true")
    parser.add_argument("--gripper_hold_stiffness", type=float, default=None,
                        help="Raise finger stiffness to this value [N/m] only after the fingers have closed")
    parser.add_argument("--gripper_stiffness", type=float, default=500.0,
                        help="Finger drive stiffness [N/m]; squeeze force ~= stiffness x remaining finger travel (500 -> ~1.4 N)")
    parser.add_argument("--video_dir", type=Path, default=None,
                        help="Record an MP4 of the evaluation episode into this folder (needs --viz kit)")
    parser.add_argument("--trajectory", type=Path, default=None,
                        help="Save per-step low-level observations (29) and commands (8) of the evaluation episode (.npy)")
    parser.add_argument("--action_repeat", type=int, default=1,
                        help="Hold each low-level decision for this many physics steps")
    parser.add_argument("--corrections_as_first", action="store_true",
                        help="Policies see corrections as first folds (correction flag cleared in their inputs)")
    parser.add_argument("--pre_correction_view", type=Path, default=None,
                        help="Save a GUI viewport capture right before the first correction re-grasp (needs --viz kit)")
    parser.add_argument("--final_view", type=Path, default=None,
                        help="Save a GUI viewport capture (PNG) when the evaluation episode ends (needs --viz kit)")
    parser.add_argument("--shape_iou_threshold", type=float, default=0.75)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser


def main():
    parser = build_parser()
    apply_config_defaults(parser, sys.argv[1:])
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    if args.num_envs != 1 or args.episodes != 1:
        parser.error("Current evaluation supports exactly one environment and one episode per process")
    if args.ppo_epochs < 1 or args.ppo_minibatch_size < 1:
        parser.error("PPO epochs and minibatch size must be positive")
    if args.max_low_steps < 1 or args.max_iterations < 1 or args.settle_seconds < 0:
        parser.error("Invalid step limits / settling duration")
    if args.success_distance <= 0:
        parser.error("success_distance must be positive")
    sys.argv = [sys.argv[0], *hydra_args]
    high_model, low_model, lower, upper = load_bc_models(args.bc_dir, args.grasp_mode, args.device)

    cfg, _ = resolve_cloth_task_config("Isaac-Lift-Cloth-Franka", "")
    cfg.seed = args.seed

    rng = random.Random(args.seed)
    start_x = args.cloth_x + rng.uniform(
        -args.pos_jitter, args.pos_jitter)
    start_y = args.cloth_y + rng.uniform(
        -args.pos_jitter, args.pos_jitter)
    start_yaw = args.cloth_yaw_deg + (
        rng.uniform(-args.yaw_jitter, args.yaw_jitter)
        if args.yaw_jitter else 0.0)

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
        material.static_friction = (args.cloth_static_friction if args.cloth_static_friction is not None else args.cloth_friction)
    cfg.scene.deformable.spawn.deformable_props.self_collision = True
    cfg.scene.deformable.spawn.size = (args.cloth_size, args.cloth_size)
    cfg.scene.deformable.spawn.edge_refinement = args.mesh_refinement
    cfg.scene.deformable.init_state.pos = (start_x, start_y, .012)
    cfg.scene.deformable.init_state.rot = (1.0, 0.0, 0.0, 0.0)
    cfg.scene.table.spawn.size = (args.table_length, args.table_width, 1.05)
    if args.table_friction is not None:
        cfg.scene.table.spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=(args.table_static_friction if args.table_static_friction is not None else args.table_friction),
            dynamic_friction=args.table_friction, restitution=0., friction_combine_mode="min")
    configure_fold_cfg(cfg, 1, grasp_mode=args.grasp_mode, open_width=args.open_width,
                       finger_friction=args.finger_friction, finger_static_friction=args.finger_static_friction,
                       gripper_effort=args.gripper_effort, gripper_stiffness=args.gripper_stiffness)
    table_top = float(cfg.scene.table.init_state.pos[2]) + 1.05 / 2
    # Fixed GUI camera (same view as scripts/grasp/grasp_cloth_corner.py) so every run's
    # final view capture looks at the cloth instead of the default empty view.
    from isaaclab.visualizers import VisualizerCfg
    cfg.viewer.eye = (1.05, 0.55, 0.55)
    cfg.viewer.lookat = (0.45, -0.05, 0.03)
    cfg.sim.default_visualizer_cfg = VisualizerCfg(eye=cfg.viewer.eye, lookat=cfg.viewer.lookat)

    if args.video_dir is not None:
        # Same recorder setup as scripts/grasp/rectangular_fold_demo.py (~30 FPS, real-time playback),
        # but every run is saved (success or not).
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        from isaaclab_visualizers.kit import KitVisualizerCfg
        stride = max(1, round(1.0 / (30 * cfg.sim.dt)))
        fps = max(1, round(1.0 / (stride * cfg.sim.dt)))
        args.enable_cameras = True
        args.visualizer = ["kit"]
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(eye=cfg.viewer.eye, lookat=cfg.viewer.lookat,
                                                    window_width=640, window_height=480)]
        args.video_dir.mkdir(parents=True, exist_ok=True)
        cfg.video_recorders = [VideoRecorderCfg(
            source="visualizer:kit", output_dir=str(args.video_dir),
            output_filename_prefix=f"seed{args.seed}", fps=fps, frame_stride=stride,
            video_length=sys.maxsize)]
        print(f"[BC] recording {fps} FPS video to {args.video_dir}", flush=True)

    with launch_simulation(cfg, args):
        env = gym.make("Isaac-Lift-Cloth-Franka", cfg=cfg)
        try:
            env.reset()
            with torch.no_grad():
                executor = BatchedFoldExecutor(
                    env, grasp_mode=args.grasp_mode, table_z=table_top,
                    cloth_thickness=args.cloth_thickness, open_width=args.open_width,
                    press_depth=args.press_depth, retries=args.retries)
                executor.grip_close_stiffness = args.gripper_stiffness
                executor.grip_hold_stiffness = args.gripper_hold_stiffness
                if args.gripper_hold_stiffness is not None:
                    print(f"[BC] gripper: close at {args.gripper_stiffness} N/m, hold at {args.gripper_hold_stiffness} N/m", flush=True)
                executor.hold(120)

                if start_yaw != 0.0:
                    rotated = rotate_nodes_about_center(
                        executor.nodes()[0],
                        math.radians(start_yaw)
                    ).unsqueeze(0).contiguous()

                    cloth = executor.cloth

                    for name, values in (
                        ("write_nodal_pos_to_sim", rotated),
                        ("write_nodal_velocity_to_sim",
                         torch.zeros_like(rotated)),
                    ):
                        writer = (
                            getattr(cloth, name + "_index", None)
                            or getattr(cloth, name)
                        )
                        writer(values, env_ids=[0])

                    executor.hold(120)

                executor.detect_corners()

                measured_yaw = math.degrees(
                    cloth_yaw_from_corners(executor.corners()[0])
                )
                print("[INIT] Measured yaw:",
                      measured_yaw, flush=True)
                initial_corners = executor.corners().clone()
                root = executor.robot.data.root_pos_w
                root_xy = _as_numpy(root)[0, :2]
                robot_xy = torch.as_tensor(root_xy, device=executor.device)
                if args.grasp_mode == "physical":
                    yaw = cloth_yaw_from_corners(initial_corners[0])
                    pairs = axis_pairs(initial_corners[0], robot_xy, "y", yaw)
                else:
                    pairs = rectangular_pairs(initial_corners[0], robot_xy)
                print("[BC] Initial corners:", initial_corners.tolist(), flush=True)
                print("[BC] Goal pairs:", pairs, flush=True)
                def shape_success_fn(i):
                    ok, _ = fold_shape_success(
                        executor.nodes()[i],
                        initial_corners[i],
                        executor.corners()[i],
                        pairs,
                        min_iou=args.shape_iou_threshold,
                        cloth_size=args.cloth_size,
                    )
                    return bool(ok)

                bridge = HybridPPOBridge(executor, pairs,
                                         success_threshold=args.success_distance,
                                         settle_seconds=args.settle_seconds,
                                         final_settle_seconds=args.final_settle_seconds,
                                         terminal_settle_seconds=args.terminal_settle_seconds,
                                         max_corrections=args.max_corrections,
                                         retreat_after_release=True,
                                         max_low_steps=args.max_low_steps,
                                         shape_success_fn=shape_success_fn,
                                         max_repicks=args.max_repicks,
                                         success_bonus=args.success_bonus)
                # All tasks (evaluate, collect, ppo) feed the policies the same inputs.
                CORRECTIONS_AS_FIRST["on"] = bool(args.corrections_as_first)
                if args.action_repeat < 1:
                    raise ValueError("--action_repeat must be >= 1")
                ACTION_REPEAT["k"] = int(args.action_repeat)
                if args.action_repeat > 1:
                    print(f"[BC] low-level decisions held for {args.action_repeat} steps", flush=True)
                if args.corrections_as_first:
                    print("[BC] corrections handled as first folds (correction flag cleared for the policies)", flush=True)
                if args.task == "collect":
                    torch.manual_seed(args.seed)
                    np.random.seed(args.seed)

                    high_eps, low_eps = collect_ppo_episode(
                        bridge, high_model, low_model,
                        args.grasp_mode, (lower, upper),
                        max_iterations=args.max_iterations,
                        allow_empty_low=True,
                    )

                    def serialize(episodes):
                        return [[{
                            "observation": t.observation.tolist(),
                            "action": t.action.tolist(),
                            "log_prob": float(t.log_prob),
                            "value": float(t.value),
                            "reward": float(t.reward),
                            "done": bool(t.done),
                            "critic_obs": (None if t.critic_obs is None
                                           else np.asarray(t.critic_obs).tolist()),
                        } for t in ep] for ep in episodes]

                    final_corners = executor.corners()
                    distances = pair_distances(
                        final_corners, pairs)[0]

                    shape_ok, shape_metrics = fold_shape_success(
                        executor.nodes()[0],
                        initial_corners[0],
                        final_corners[0],
                        pairs,
                        min_iou=args.shape_iou_threshold,
                        cloth_size=args.cloth_size,
                    )

                    corner_ok = bool(
                        (distances <= args.success_distance).all()
                        and not bool(bridge.invalid[0])
                        and int(bridge.initial_pairs_completed[0]) == 2
                        and int(bridge.phase[0]) == bridge.DONE
                    )

                    events = bridge.rollout_events
                    metrics = {
                        "transitions": events,
                        "slipped": any(e.get("slipped", False) for e in events),
                        "dropped": any(e.get("dropped", False) for e in events),
                        "timeout": any(e.get("timeout", False) for e in events),
                        "lift_verified": any(e.get("lift_verified", False) for e in events),
                        "pick_failed": any(
                            e["event"] == "pick" and not e["initialized"]
                            for e in events
                        ),
                        "completed": int(bridge.phase[0]) == bridge.DONE,
                        "correction_count": int(bridge.correction_count[0]),
                        "repick_count": int(bridge.repick_count[0]),
                        "invalid": bool(bridge.invalid[0]),
                        "corner_success": corner_ok,
                        "shape_success": bool(shape_ok),
                        "success": bool(corner_ok and shape_ok),
                        "pair_distances_m": _as_numpy(distances).tolist(),
                        "shape_metrics": shape_metrics,
                        **bridge.reward_log(),
                        # collect_ppo_episode adds PICK_FAIL_PENALTY to the high-level option per failed pick
                        "pick_fail_penalty": float(PICK_FAIL_PENALTY * sum(
                            e["event"] == "pick" and not e["initialized"] for e in events)),
                    }

                    data = {
                        "metrics": metrics,
                        "contract": VERSION,
                        "seed": args.seed,
                        "start_x": start_x,
                        "start_y": start_y,
                        "start_yaw_deg": start_yaw,
                        "measured_yaw_deg": measured_yaw,
                        "high": serialize(high_eps),
                        "low": serialize(low_eps),
                    }

                    args.rollout_output.parent.mkdir(
                        parents=True, exist_ok=True)

                    temp = args.rollout_output.with_suffix(".tmp")
                    temp.write_text(
                        json.dumps(data, allow_nan=False),
                        encoding="utf-8")
                    temp.replace(args.rollout_output)

                    print("PPO_ROLLOUT " + json.dumps({
                        "seed": args.seed,
                        "high_samples": sum(map(len, high_eps)),
                        "low_samples": sum(map(len, low_eps)),
                        "high_reward": sum(
                            t.reward for ep in high_eps for t in ep),
                        "output": str(args.rollout_output),
                        "metrics": metrics,
                    }), flush=True)

                elif args.task == "ppo":
                    stats = train_one_ppo_episode(
                        bridge, high_model, low_model, args.grasp_mode,
                        (lower, upper), max_iterations=args.max_iterations,
                        output_dir=args.ppo_output, epochs=args.ppo_epochs,
                        minibatch_size=args.ppo_minibatch_size)
                    print("PPO_SINGLE_EPISODE " + json.dumps(stats, ensure_ascii=False), flush=True)
                else:
                    PRE_CORRECTION_VIEW["path"] = args.pre_correction_view
                    result = run_episode(bridge, high_model, low_model,
                                         args.grasp_mode, (lower, upper),
                                         max_iterations=args.max_iterations,
                                         oracle_pick=args.oracle_pick)
                    shape_ok, shape_metrics = fold_shape_success(
                        executor.nodes()[0], initial_corners[0],
                        executor.corners()[0], pairs,
                        min_iou=args.shape_iou_threshold,
                        cloth_size=args.cloth_size)
                    result["corner_success"] = result["success"]
                    result["shape_success"] = bool(shape_ok)
                    result["shape_metrics"] = shape_metrics
                    result["success"] = bool(result["success"] and shape_ok)
                    print("BC_EVAL " + json.dumps(result, ensure_ascii=False), flush=True)
                    if args.final_view is not None:
                        capture_view(args.final_view, executor.hold)
                    if args.trajectory is not None and TRAJECTORY:
                        args.trajectory.parent.mkdir(parents=True, exist_ok=True)
                        np.save(args.trajectory, np.stack(TRAJECTORY))
                        if GRIPPER_LOG["rows"] and len(GRIPPER_LOG["rows"]) == len(TRAJECTORY):
                            np.save(args.trajectory.with_name(args.trajectory.stem + "_gripper.npy"),
                                    np.asarray(GRIPPER_LOG["rows"], dtype=np.float32))
                        print(f"[BC] trajectory: {args.trajectory} ({len(TRAJECTORY)} steps)", flush=True)
                executor.release_all()
        finally:
            env.close()


if __name__ == "__main__":
    main()
