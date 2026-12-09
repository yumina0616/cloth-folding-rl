"""Stage 6: batched hybrid pick/low-level rollout bridge for BatchedFoldExecutor.

This is NOT a full PPO trainer or Gym environment. Its API splits a decision into:
  begin_pick(pick_xy): pick policy chooses world XY, script grasps, lifts and verifies;
  step_low_level(action): low-level actor supplies absolute root-frame 8D IK goals.

For a first integration test, source corner order is fixed by `pairs` (robot-near
first, then second). Done environments remain masked until a *full* scene reset.
The executor's scripted grasp is blocking for all parallel environments; therefore
this bridge is not yet suitable for high-throughput asynchronous PPO rollouts.
"""
from __future__ import annotations

import math
import torch

from scripts.rl.fold_mdp import (
    REWARD_TERMS, SUCCESS_BONUS, fold_reward, fold_reward_terms, fold_success, pair_distances,
)


class HybridPPOBridge:
    PICK = 0
    CARRY = 1
    SETTLE = 2
    DONE = 3

    def __init__(self, executor, pairs, *, success_threshold=0.02,
                 settle_seconds=1.0, max_low_steps=5000,
                 shape_success_fn=None, final_settle_seconds=0.0,
                 max_corrections=0, retreat_after_release=False,
                 terminal_settle_seconds=0.0, max_repicks=0,
                 success_bonus=SUCCESS_BONUS):
        if len(pairs) != 2:
            raise ValueError("Expected exactly two ordered source-destination pairs")
        if success_threshold <= 0 or settle_seconds < 0 or max_low_steps < 1:
            raise ValueError("Invalid threshold, settle duration, or step limit")
        if not math.isfinite(final_settle_seconds) or final_settle_seconds < 0:
            raise ValueError("Invalid final settle duration")
        if not isinstance(max_corrections, int) or max_corrections < 0:
            raise ValueError("Invalid correction limit")
        self.ex = executor
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        self.n, self.device = executor.num_envs, executor.device
        self.threshold = float(success_threshold)
        self.settle_steps = math.ceil(settle_seconds / executor.base.physics_dt)
        self.final_settle_steps = math.ceil(
            final_settle_seconds / executor.base.physics_dt)
        if not math.isfinite(terminal_settle_seconds) or terminal_settle_seconds < 0:
            raise ValueError("Invalid terminal settle duration")

        self.terminal_settle_steps = math.ceil(
            terminal_settle_seconds / executor.base.physics_dt
        )

        self.max_corrections = max_corrections
        # Failed picks the high level may redo per episode (the scripted grasp
        # already opened the gripper and backed off). 0 = a failed pick ends it.
        if not isinstance(max_repicks, int) or max_repicks < 0:
            raise ValueError("Invalid repick limit")
        self.max_repicks = max_repicks
        if not math.isfinite(success_bonus) or success_bonus < 0:
            raise ValueError("Invalid success bonus")
        self.success_bonus = float(success_bonus)
        self.retreat_after_release = retreat_after_release
        if retreat_after_release and self.n != 1:
            raise ValueError("Scripted retreat currently requires one environment")
        self.max_low_steps = max_low_steps
        self.shape_success_fn = shape_success_fn
        self.reset_tracking()

    def reset_tracking(self):
        """Only call AFTER resetting Isaac and constructing/resetting the executor.

        Executor reset semantics are not implemented here; this resets ONLY bridge counters.
        """
        self.phase = torch.full((self.n,), self.PICK, device=self.device, dtype=torch.long)
        self.pair_index = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.low_steps = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.wait_steps = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.invalid = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.initial_pairs_completed = torch.zeros(
            self.n, device=self.device, dtype=torch.long)
        self.correction_count = torch.zeros(
            self.n, device=self.device, dtype=torch.long)
        self.terminal_settling = torch.zeros(
            self.n, device=self.device, dtype=torch.bool
        )
        self.grasp_retry_count = torch.zeros_like(self.low_steps)
        self.repick_count = torch.zeros_like(self.low_steps)
        self.total_grasp_retries = torch.zeros_like(self.low_steps)
        self.slip_penalized = torch.zeros_like(self.invalid)

        # Per-episode sums of each reward term (step-0 reward log). Logging only:
        # the reward returned by step_low_level() is unchanged.
        self.reward_terms = {name: torch.zeros(self.n, device=self.device)
                             for name in REWARD_TERMS}
        self.policy_steps = torch.zeros_like(self.low_steps)   # steps with a low-level action
        self.settle_steps = torch.zeros_like(self.low_steps)   # rewarded steps without an action

        self.prev_corners = self.ex.corners().clone()

    def reward_log(self, env=0):
        """Episode sums of each reward term for one environment (plain floats)."""
        terms = {name: float(value[env]) for name, value in self.reward_terms.items()}
        return {"reward_terms": terms, "reward_total": sum(terms.values()),
                "low_policy_steps": int(self.policy_steps[env]),
                "settle_reward_steps": int(self.settle_steps[env])}

    def observation(self):
        """Tensor observations for both policies; all coordinates are WORLD except ik_action.

        Do not change order or coordinate frame without changing BC preprocessing.
        """
        n = self.n
        return {
            "corners_w": self.ex.corners().clone(),           # (N,4,3)
            "tcp_w": self.ex.tcp().clone(),                   # (N,3)
            "ik_action_root": self.ex.action.clone(),        # (N,8)
            "phase": self.phase.clone(),                     # (N,)
            "pair_index": self.pair_index.clone(),           # (N,)
            "correction": (self.correction_count > 0).clone(),
            "grasping": (self.ex.held_vertex >= 0).clone(),   # (N,)
            "pair_distances_m": pair_distances(self.ex.corners(), self.pairs),
        }

    def begin_pick(self, pick_xy):
        """Execute scripted approach/close for envs requesting pick (BLOCKING).

        pick_xy is (N,2) WORLD coordinates. For non-PICK envs input is ignored.
        Physical grasping includes scripted lift and verification.
        Only verified grasps enter the learned carry phase.
        """
        pick_xy = torch.as_tensor(pick_xy, device=self.device, dtype=self.ex.corners().dtype)
        if pick_xy.shape != (self.n, 2) or not bool(torch.isfinite(pick_xy).all()):
            raise ValueError(f"pick_xy must be finite with shape ({self.n}, 2)")
        active = self.phase == self.PICK
        if not bool(active.any()):
            raise RuntimeError("No environment awaiting a pick")
        # Source order is fixed; policy chooses WHERE inside that corner region to grasp.
        sources = torch.tensor([p[0] for p in self.pairs], device=self.device)
        source = sources[self.pair_index.clamp(max=1)]
        # Note: executor.policy_grasp_target currently validates ALL rows, even inactive.
        # Supply the legacy target in inactive rows so only active selection matters.
        xy = pick_xy.clone()
        if bool((~active).any()):
            fallback = self.ex.grasp_target(source)[:, :2]
            xy[~active] = fallback[~active]
        correction = active & (self.correction_count > 0)
        kwargs = {"active": active, "pick_xy": xy,
                  "policy_controls_lift": False}

        if bool(correction.any()):
            kwargs["correction"] = correction

            if self.n == 1 and self.terminal_settle_steps > 0:
                kwargs["correction_pairs"] = self.pairs
                kwargs["correction_threshold"] = self.threshold

        # A policy pick farther than 3 cm from every cloth point is recorded as a failed
        # grasp for that environment instead of raising (which ended the whole evaluation run).
        too_far = torch.zeros_like(active)
        if hasattr(self.ex, "nodes"):  # real executor (test doubles have no cloth mesh)
            nodes = self.ex.nodes()
            nearest = torch.linalg.vector_norm(
                nodes[:, :, :2] - xy[:, None, :].to(nodes.dtype), dim=-1).min(dim=1).values
            too_far = active & (nearest > 0.03)
        if bool(too_far.any()):
            print(f"[BRIDGE] pick too far from the cloth ({(nearest[too_far] * 1000).tolist()} mm): failed grasp", flush=True)
            kwargs["pick_xy"] = torch.where(too_far[:, None], self.ex.grasp_target(source)[:, :2], xy)
            kwargs["active"] = active & ~too_far
            if "correction" in kwargs:
                kwargs["correction"] = kwargs["correction"] & ~too_far
        if bool(kwargs["active"].any()):
            ok, info = self.ex.grasp_corner(source, **kwargs)
        else:
            ok, info = torch.zeros_like(active), {}
        ok = ok & ~too_far
        info["pick_too_far"] = too_far
        skipped = info.get(
            "correction_skipped",
            torch.zeros_like(active),
        ) & active

        failed = active & ~ok & ~skipped
        # Within the repick budget a failed pick returns to PICK (new high-level
        # decision on the current cloth); past it the episode ends as before.
        repick = failed & (self.repick_count < self.max_repicks)
        self.repick_count += repick.long()
        terminal = failed & ~repick

        self.invalid |= terminal
        self.phase = torch.where(active & ok, self.CARRY, self.phase)
        self.phase = torch.where(terminal, self.DONE, self.phase)

        # Skipping an unnecessary correction is not a failed grasp.
        self.phase = torch.where(skipped, self.SETTLE, self.phase)
        self.terminal_settling |= skipped
        self.wait_steps = torch.where(skipped, 0, self.wait_steps)

        self.correction_count -= skipped.long()
        self.low_steps = torch.where(active, 0, self.low_steps)
        self.slip_penalized &= ~active
        attempts = info.get("attempts", ok.long())
        retry_count = (attempts - 1).clamp_min(0)

        self.grasp_retry_count = torch.where(
            active, retry_count, self.grasp_retry_count
        )
        self.total_grasp_retries += torch.where(
            active, retry_count, 0
        )

        # The scripted grasp takes physics steps and can move the cloth; avoid rewarding
        # those steps as if they were low-level policy actions.
        self.prev_corners = self.ex.corners().clone()
        return self.observation(), {
            "pick_initialized": ok,
            "grasp_verified": ok.clone(),
            "grasp_attempts": attempts.clone(),
            "grasp_retry_count": self.grasp_retry_count.clone(),
            "total_grasp_retries": self.total_grasp_retries.clone(),
            "correction_skipped": skipped,
            "repick": repick,
            "repick_count": self.repick_count.clone(),
            "details": info,
        }

    def step_low_level(self, action):
        """Advance ONE physics step for all N envs, return (obs, reward, done, info).

        Active policy actions are expected to contain a correctly framed IK quaternion.
        Reward is assigned ONLY for low-level steps; for now release settling is
        nonblocking, and no actor action is applied to settling/done envs.
        """
        if not bool(((self.phase == self.CARRY) | (self.phase == self.SETTLE)).any()):
            raise RuntimeError("No carrying or settling environment; call begin_pick first")
        active = self.phase == self.CARRY
        before = self.ex.corners().clone()
        # During settling no policy action is needed. Supply the last valid IK
        # command; inactive rows must not force the actor to emit valid quats.
        command = self.ex.action.clone()
        if bool(active.any()):
            incoming = torch.as_tensor(action, device=self.device, dtype=command.dtype)
            if incoming.shape != command.shape:
                raise ValueError(f"Expected action shape {tuple(command.shape)}")
            command[active] = incoming[active]
        status = self.ex.step_policy_action(command, active=active)

        if self.retreat_after_release:
            retreat_mask = (
                active
                & status["released"]
                & status["lift_verified"]
                & ~status["dropped"]
                & (self.low_steps + 1 < self.max_low_steps)
            )
            if bool(retreat_mask.any()):
                self.ex.retreat_after_release(retreat_mask)
        after = self.ex.corners().clone()
        self.low_steps += active.long()
        released = active & status["released"]
        # Penalize the first slip in each grasp without terminating.
        slip_event = active & status["slipped"] & ~self.slip_penalized
        self.slip_penalized |= slip_event

        # Dropping remains a terminal failure.
        failure = active & status["dropped"]
        timeout = active & (self.low_steps >= self.max_low_steps)


        # Releasing before lift verification is a failed attempt.
        if self.ex.physical:
            failure |= released & ~status["lift_verified"]
        # Released environments wait for cloth to settle before proceeding.
        self.phase = torch.where(released, self.SETTLE, self.phase)
        self.wait_steps = torch.where(released, 0, self.wait_steps)
        self.phase = torch.where(failure | timeout, self.DONE, self.phase)
        self.invalid |= failure | timeout

        settling = self.phase == self.SETTLE
        if self.max_corrections == 0 and self.final_settle_steps == 0:
            self.wait_steps += settling.long()
        else:
            self.wait_steps += (settling & ~released).long()
        required_steps = torch.where(
            self.initial_pairs_completed >= 1,
            max(1, self.settle_steps + self.final_settle_steps),
            max(1, self.settle_steps),
        )

        # The demo skips another correction check after exhausting
        # the correction budget and proceeds to terminal settling.
        if self.terminal_settle_steps > 0 and self.max_corrections > 0:
            exhausted = (
                (self.initial_pairs_completed >= 2)
                & (self.correction_count >= self.max_corrections)
            )
            required_steps = torch.where(
                exhausted,
                max(1, self.settle_steps),
                required_steps,
            )

        terminal_completed = (
            settling
            & self.terminal_settling
            & (self.wait_steps >= self.terminal_settle_steps)
        )

        completed = (
            settling
            & ~self.terminal_settling
            & (self.wait_steps >= required_steps)
        )

        self.invalid |= completed & self.ex.physical & ~status["lift_verified"]

        good = completed & ~self.invalid

        # Track completed initial folds independently of pair_index.
        initial_placement = good & (self.initial_pairs_completed < 2)
        self.initial_pairs_completed += initial_placement.long()

        next_pair = good & (self.initial_pairs_completed == 1)
        evaluate = good & (self.initial_pairs_completed >= 2)

        distances = pair_distances(after, self.pairs)
        all_pairs_success = fold_success(
            after, self.pairs, self.threshold)

        # Select the worst pair only when the distance criterion fails.
        correction_required = (
            evaluate
            & ~all_pairs_success
            & torch.isfinite(distances).all(dim=1)
            & (self.correction_count < self.max_corrections)
        )

        worst_pair = distances.argmax(dim=1)

        self.pair_index = torch.where(
            next_pair, 1, self.pair_index)
        self.pair_index = torch.where(
            correction_required, worst_pair, self.pair_index)

        self.correction_count += correction_required.long()

        request_pick = next_pair | correction_required
        final_pair = evaluate & ~correction_required

        if self.terminal_settle_steps > 0:
            start_terminal = final_pair
            self.terminal_settling |= start_terminal

            self.wait_steps = torch.where(
                start_terminal, 0, self.wait_steps
            )

            final_pair = terminal_completed & ~self.invalid
            self.terminal_settling &= ~terminal_completed

        self.phase = torch.where(
            request_pick, self.PICK, self.phase)
        self.phase = torch.where(
            final_pair | (completed & self.invalid),
            self.DONE, self.phase)

        success = final_pair & all_pairs_success

        if self.shape_success_fn is not None:
            for i in torch.where(success)[0].tolist():
                success[i] = bool(self.shape_success_fn(i))

        # Final success bonus only once, on completion; no false repeated bonus.
        reward = fold_reward(
            before, after, self.pairs, success,
            failure | slip_event, success_bonus=self.success_bonus,
        )
        rewarded = active | completed | terminal_completed
        reward = torch.where(
            rewarded,
            reward,
            torch.zeros_like(reward),
        )
        terms = fold_reward_terms(
            before, after, self.pairs, success,
            failure, slip_event & ~failure, success_bonus=self.success_bonus,
        )
        for name, value in terms.items():
            self.reward_terms[name] += torch.where(rewarded, value, torch.zeros_like(value))
        self.policy_steps += active.long()
        self.settle_steps += (rewarded & ~active).long()
        done = self.phase == self.DONE
        self.prev_corners = self.ex.corners().clone()
        return self.observation(), reward, done, {
            "total_grasp_retries": self.total_grasp_retries.clone(),
            "phase": self.phase.clone(), "released": released,
            "pick_required": self.phase == self.PICK,
            "fold_success": success, "invalid": self.invalid.clone(),
            "timeout": timeout, "pair_index": self.pair_index.clone(),
            "status": status,
            "slip_event": slip_event.clone(),
            "correction_required": correction_required,
            "correction_count": self.correction_count.clone(),
            "initial_pairs_completed": self.initial_pairs_completed.clone(),
        }
