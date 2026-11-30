import numpy as np
import pytest
import torch

from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episodes,
)

from scripts.diffusion.train_diffusion import train

from scripts.diffusion.diffusion_agent import (
    DiffusionAgent,
)

from scripts.learning.test_demonstration_dataset import (
    make_episode,
)


def test_training_to_inference(tmp_path):

    data = tmp_path / "data"
    data.mkdir()

    for i in range(3):
        make_episode(data, f"ep{i}")

    episodes, rejected = load_diffusion_episodes(
        [data]
    )

    assert len(episodes) == 3
    assert len(rejected) == 0

    output = tmp_path / "training"

    report = train(
        episodes,
        output,
        epochs=2,
        batch_size=4,
        seed=0,
        device="cpu",
        obs_horizon=2,
        pred_horizon=4,
        action_horizon=2,
        hidden_dim=8,
        num_blocks=1,
        diffusion_steps=4,
    )

    assert len(report["history"]) == 2

    checkpoint = output / "diffusion_best.pt"

    assert checkpoint.is_file()

    agent = DiffusionAgent.load(
        checkpoint,
        device="cpu",
        seed=0,
    )

    episode = episodes[0]

    for i in range(4):

        obs = episode.low_observations[i]

        command = agent.predict_command(obs)

        assert command.shape == (8,)
        assert np.isfinite(command).all()

        assert np.linalg.norm(
            command[3:7]
        ) == pytest.approx(1.0, abs=1e-5)

        assert command[7] in (-1.0, 1.0)

        assert np.all(
            command[:3] >= agent.action_low[:3] - 1e-6
        )

        assert np.all(
            command[:3] <= agent.action_high[:3] + 1e-6
        )

    assert agent.plan_count == 2

    agent.reset()

    assert agent.remaining_actions == 0
    assert len(agent.observations) == 0

    command = agent.predict_command(
        episode.low_observations[0]
    )

    assert command.shape == (8,)
    assert agent.plan_count == 1
