"""Inference agent for the low-level Diffusion Policy."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from scripts.diffusion.diffusion_policy import DiffusionPolicy

from scripts.learning.policy_contract import (
    VERSION,
    LOW_OBS_SIZE,
    LOW_ACTION_SIZE,
    _check_low_bounds,
    decode_low_action,
)


from scripts.diffusion.diffusion_action import (
    check_action_bounds,
    decode_action_4d,
)


class DiffusionAgent:
    """Execute action chunks using a rolling observation history."""

    def __init__(
        self,
        model,
        normalization,
        action_horizon,
        *,
        device="cpu",
        seed=0,
    ):
        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

        if (
            model.obs_dim != LOW_OBS_SIZE
            or model.action_dim not in (4, LOW_ACTION_SIZE)
        ):
            raise ValueError("Policy dimensions mismatch")

        self.action_dim = model.action_dim
        self.fixed_quat = None

        self.obs_horizon = model.obs_horizon
        self.pred_horizon = model.pred_horizon
        self.action_horizon = int(action_horizon)

        if not 1 <= self.action_horizon <= self.pred_horizon:
            raise ValueError("Invalid action horizon")

        self.obs_mean = np.asarray(
            normalization["obs_mean"],
            dtype=np.float32,
        )

        self.obs_std = np.asarray(
            normalization["obs_std"],
            dtype=np.float32,
        )

        if (
            self.obs_mean.shape != (LOW_OBS_SIZE,)
            or self.obs_std.shape != (LOW_OBS_SIZE,)
            or not np.isfinite(self.obs_mean).all()
            or not np.isfinite(self.obs_std).all()
            or np.any(self.obs_std <= 0)
        ):
            raise ValueError("Invalid observation normalization")

        self.action_low, self.action_high = check_action_bounds(
            normalization["action_low"],
            normalization["action_high"],
        )

        if self.action_low.shape != (self.action_dim,):
            raise ValueError("Action bounds and model mismatch")

        self.generator = torch.Generator(
            device=self.device
        ).manual_seed(seed)

        self.observations = deque(
            maxlen=self.obs_horizon
        )

        self.action_queue = deque()

        self.plan_count = 0

    @classmethod
    def load(cls, checkpoint_path, *, device="cpu", seed=0):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["contract"] != VERSION:
            raise ValueError("Policy contract mismatch")

        if "physical" not in checkpoint["training_modes"]:
            raise ValueError("Expected physical folding policy")

        model = DiffusionPolicy(
            **checkpoint["config"]
        )

        model.load_state_dict(
            checkpoint["model"]
        )

        return cls(
            model,
            checkpoint["normalization"],
            checkpoint["action_horizon"],
            device=device,
            seed=seed,
        )

    def reset(self, *, seed=None):
        """Clear all state at episode or pick boundaries."""

        self.fixed_quat = None
        self.observations.clear()
        self.action_queue.clear()

        self.plan_count = 0

        if seed is not None:
            self.generator.manual_seed(seed)

    def _append_observation(self, observation):

        observation = np.asarray(
            observation,
            dtype=np.float32,
        )

        if (
            observation.shape != (LOW_OBS_SIZE,)
            or not np.isfinite(observation).all()
        ):
            raise ValueError("Invalid policy observation")

        normalized = (
            observation - self.obs_mean
        ) / self.obs_std

        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized observation")

        self.observations.append(
            normalized.copy()
        )

        # Duplicate the first observation when history is short.
        while len(self.observations) < self.obs_horizon:
            self.observations.appendleft(
                normalized.copy()
            )

    @torch.no_grad()
    def _replan(self):

        obs = torch.from_numpy(
            np.stack(self.observations)
        ).unsqueeze(0).to(self.device)

        sequence = self.model.sample(
            obs,
            generator=self.generator,
        )

        if sequence.shape != (
            1,
            self.pred_horizon,
            self.action_dim,
        ):
            raise RuntimeError("Invalid predicted action sequence")

        if not torch.isfinite(sequence).all():
            raise RuntimeError("Non-finite predicted action")

        sequence = (
            sequence[0, :self.action_horizon]
            .clamp(-1, 1)
            .cpu()
            .numpy()
        )

        self.action_queue.extend(
            action.copy() for action in sequence
        )

        self.plan_count += 1

    def predict(self, observation):
        """Return one normalized 8-D policy action."""

        # Update history on every control step, not only replanning.
        self._append_observation(observation)

        if not self.action_queue:
            self._replan()

        return self.action_queue.popleft()

    def predict_command(self, observation):
        """Return one decoded robot-root IK command."""

        if self.action_dim == 4:
            observation = np.asarray(
                observation, dtype=np.float32
            )

            if observation.shape != (LOW_OBS_SIZE,):
                raise ValueError("Invalid observation shape")

            if self.fixed_quat is None:
                self.fixed_quat = observation[18:22].copy()

            action = self.predict(observation)

            return decode_action_4d(
                action,
                self.action_low,
                self.action_high,
                self.fixed_quat,
            )

        action = self.predict(observation)

        return decode_low_action(
            action,
            self.action_low,
            self.action_high,
        )

    @property
    def remaining_actions(self):
        return len(self.action_queue)
