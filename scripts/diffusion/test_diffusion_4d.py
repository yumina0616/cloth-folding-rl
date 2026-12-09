import numpy as np

from scripts.diffusion.diffusion_action import decode_action_4d
from scripts.diffusion.diffusion_dataset import (
    observation_statistics,
    DiffusionSequenceDataset,
)
from scripts.diffusion.test_diffusion_dataset import make_episode


def test_stable_normalization():
    ep = make_episode()
    mean, std = observation_statistics([ep])

    skip = [18, 19, 20, 21, 22, 23, 24, 25, 28]

    np.testing.assert_allclose(mean[skip], 0.0)
    np.testing.assert_allclose(std[skip], 1.0)

    assert std[2] >= 0.009999


def test_four_dimensional_dataset():
    ep = make_episode()

    dataset = DiffusionSequenceDataset(
        [ep],
        np.full(4, -1, dtype=np.float32),
        np.full(4, 1, dtype=np.float32),
        np.zeros(29, dtype=np.float32),
        np.ones(29, dtype=np.float32),
    )

    assert dataset[0]["actions"].shape == (16, 4)
    assert dataset[0]["actions"][0, 3] == -1


def test_fixed_quaternion():
    quat = np.array([0.8, 0.6, 0.0, 0.0])

    for gripper in (-1.0, 1.0):
        command = decode_action_4d(
            [0.1, 0.2, 0.3, gripper],
            [-1.0] * 4,
            [1.0] * 4,
            quat,
        )

        assert command.shape == (8,)
        np.testing.assert_allclose(command[3:7], quat)
        assert command[7] == gripper


def test_agent_preserves_quaternion_until_reset():
    import torch
    from scripts.diffusion.diffusion_agent import DiffusionAgent

    class FakeModel(torch.nn.Module):
        obs_dim = 29
        action_dim = 4
        obs_horizon = 2
        pred_horizon = 4

        def sample(self, obs, generator=None):
            return torch.zeros((1, 4, 4), device=obs.device)

    agent = DiffusionAgent(
        FakeModel(),
        {
            "obs_mean": [0.0] * 29,
            "obs_std": [1.0] * 29,
            "action_low": [-1.0] * 4,
            "action_high": [1.0] * 4,
        },
        action_horizon=2,
    )

    obs = np.zeros(29, dtype=np.float32)

    quat1 = [1.0, 0.0, 0.0, 0.0]
    quat2 = [0.8, 0.6, 0.0, 0.0]

    obs[18:22] = quat1
    first = agent.predict_command(obs)

    obs[18:22] = quat2
    second = agent.predict_command(obs)
    third = agent.predict_command(obs)

    np.testing.assert_allclose(first[3:7], quat1)
    np.testing.assert_allclose(second[3:7], quat1)
    np.testing.assert_allclose(third[3:7], quat1)

    agent.reset()

    fourth = agent.predict_command(obs)

    np.testing.assert_allclose(fourth[3:7], quat2)
