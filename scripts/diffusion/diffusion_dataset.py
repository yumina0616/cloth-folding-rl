"""Boundary-aware low-level dataset for Diffusion Policy."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.learning.demonstration_dataset import (
    load_episode,
    _check_log,
    load_phase_details,
    is_low_transition,
)

from scripts.learning.policy_contract import (
    LOW_OBS_SIZE,
    LOW_ACTION_SIZE,
    _check_low_bounds,
)


from scripts.diffusion.diffusion_action import (
    ACTION_INDICES,
    check_action_bounds,
)


@dataclass
class DiffusionEpisode:
    path: str
    mode: str
    low_observations: np.ndarray
    low_actions: np.ndarray
    low_segments: tuple


def load_diffusion_episode(directory):
    folder = Path(directory)
    episode = load_episode(folder)

    records = [
        json.loads(line)
        for line in (folder / "high_level.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    segments = []
    cursor = 0

    with np.load(folder / "low_level.npz", allow_pickle=False) as log:
        phases, _, _, _, _ = _check_log(log)

        context = json.loads(
            (folder / "context.json").read_text(
                encoding="utf-8"
            )
        )

        details = load_phase_details(
            folder, len(phases), episode.mode, context
        )

        for record in records:
            start = record["low_level_start"]
            end = record["low_level_end"]
            segment_start = cursor

            for t in range(start + 1, end):
                valid = is_low_transition(
                    phases, details, t
                )

                if valid:
                    cursor += 1
                else:
                    if cursor > segment_start:
                        segments.append((segment_start, cursor))
                    segment_start = cursor

            if cursor > segment_start:
                segments.append((segment_start, cursor))

    if cursor != len(episode.low_actions):
        raise ValueError("Diffusion boundaries do not match BC samples")

    return DiffusionEpisode(
        path=episode.path,
        mode=episode.mode,
        low_observations=episode.low_observations,
        low_actions=episode.low_actions,
        low_segments=tuple(segments),
    )


def load_diffusion_episodes(roots):
    paths = sorted({
        p.parent.resolve()
        for root in roots
        for p in Path(root).rglob("high_level.jsonl")
    })

    episodes = []
    rejected = []

    for path in paths:
        try:
            episodes.append(load_diffusion_episode(path))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            rejected.append({
                "path": str(path),
                "reason": str(exc),
            })

    return episodes, rejected


def observation_statistics(train_episodes):
    if not train_episodes:
        raise ValueError("No training episodes")

    obs = np.concatenate([
        ep.low_observations
        for ep in train_episodes
    ]).astype(np.float32)

    if (
        obs.ndim != 2
        or obs.shape[1] != LOW_OBS_SIZE
        or len(obs) == 0
        or not np.isfinite(obs).all()
    ):
        raise ValueError("Invalid observations")

    mean = obs.mean(axis=0)
    std = np.maximum(obs.std(axis=0), 0.01)

    # Preserve quaternion and discrete observations.
    skip_indices = [18, 19, 20, 21, 22, 23, 24, 25, 28]
    mean[skip_indices] = 0.0
    std[skip_indices] = 1.0

    return mean, std


class DiffusionSequenceDataset(Dataset):

    def __init__(
        self,
        episodes,
        action_low,
        action_high,
        obs_mean,
        obs_std,
        *,
        obs_horizon=2,
        pred_horizon=16,
        action_horizon=8,
        training=True,
    ):
        if obs_horizon < 1:
            raise ValueError("Invalid observation horizon")

        if not 1 <= action_horizon <= pred_horizon:
            raise ValueError("Invalid action horizons")

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon

        self.action_low, self.action_high = check_action_bounds(
            action_low, action_high
        )

        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)

        if (
            self.obs_mean.shape != (LOW_OBS_SIZE,)
            or self.obs_std.shape != (LOW_OBS_SIZE,)
            or not np.isfinite(self.obs_mean).all()
            or not np.isfinite(self.obs_std).all()
            or np.any(self.obs_std <= 0)
        ):
            raise ValueError("Invalid observation statistics")

        self.episodes = []
        self.samples = []

        for ep in episodes:
            obs = np.asarray(ep.low_observations, dtype=np.float32)
            actions = np.asarray(ep.low_actions, dtype=np.float32)
            n = len(obs)

            if (
                obs.shape != (n, LOW_OBS_SIZE)
                or actions.shape != (n, LOW_ACTION_SIZE)
                or not np.isfinite(obs).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError("Invalid episode arrays")

            if np.any(np.linalg.norm(actions[:, 3:7], axis=1) < 1e-6):
                raise ValueError("Zero action quaternion")

            if not ep.low_segments:
                raise ValueError("Missing segment boundaries")

            if len(self.action_low) == 4:
                actions = actions[:, ACTION_INDICES]

            normalized_obs = (obs - self.obs_mean) / self.obs_std

            normalized_actions = (
                2 * (actions - self.action_low)
                / (self.action_high - self.action_low)
                - 1
            )

            if training and np.any(np.abs(normalized_actions) > 1.0001):
                raise ValueError("Training action outside saved bounds")

            ep_index = len(self.episodes)

            self.episodes.append((
                normalized_obs.astype(np.float32),
                normalized_actions.astype(np.float32),
            ))

            previous_end = 0

            for start, end in ep.low_segments:
                if not (
                    0 <= start < end <= n
                    and start == previous_end
                ):
                    raise ValueError("Invalid segment boundaries")

                for t in range(start, end):
                    self.samples.append((ep_index, start, end, t))

                previous_end = end

            if previous_end != n:
                raise ValueError("Segment boundaries do not cover episode")

        if not self.samples:
            raise ValueError("No diffusion samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ep_index, start, end, t = self.samples[index]

        obs, actions = self.episodes[ep_index]

        obs_indices = np.arange(
            t - self.obs_horizon + 1,
            t + 1,
        )

        obs_indices = np.clip(obs_indices, start, end - 1)

        action_indices = np.arange(t, t + self.pred_horizon)
        mask = action_indices < end

        action_indices = np.clip(action_indices, start, end - 1)

        return {
            "obs": torch.from_numpy(obs[obs_indices].copy()),
            "actions": torch.from_numpy(actions[action_indices].copy()),
            "mask": torch.from_numpy(mask.astype(np.float32)),
        }
