import numpy as np
import pytest
import torch

from scripts.diffusion.diffusion_agent import DiffusionAgent
from scripts.diffusion.diffusion_policy import DiffusionPolicy


class FakePolicy(torch.nn.Module):

    obs_dim = 28
    action_dim = 8
    obs_horizon = 2
    pred_horizon = 4

    def __init__(self):
        super().__init__()
        self.calls = []

    def sample(self, obs, *, generator=None):
        self.calls.append(
            obs.detach().cpu().clone()
        )

        actions = torch.zeros(
            (1, 4, 8),
            device=obs.device,
        )

        actions[0, :, 0] = torch.tensor(
            [0.1, 0.2, 0.3, 0.4],
            device=obs.device,
        )

        actions[0, :, 3] = 1.0
        actions[0, :, 7] = -1.0

        return actions


def normalization():
    return {
        "obs_mean": [0.0] * 28,
        "obs_std": [1.0] * 28,
        "action_low": [-1.0] * 8,
        "action_high": [1.0] * 8,
    }


def make_agent():
    return DiffusionAgent(
        FakePolicy(),
        normalization(),
        action_horizon=2,
    )


def test_action_chunk_execution():
    agent = make_agent()
    obs = np.zeros(28, dtype=np.float32)

    first = agent.predict(obs)
    second = agent.predict(obs)

    assert first[0] == pytest.approx(0.1)
    assert second[0] == pytest.approx(0.2)
    assert len(agent.model.calls) == 1
    assert agent.remaining_actions == 0

    third = agent.predict(obs)

    assert third[0] == pytest.approx(0.1)
    assert len(agent.model.calls) == 2


def test_first_observation_padding():
    agent = make_agent()

    obs = np.ones(28, dtype=np.float32)
    agent.predict(obs)

    history = agent.model.calls[0]

    assert history.shape == (1, 2, 28)

    torch.testing.assert_close(
        history[0, 0],
        history[0, 1],
    )


def test_history_updated_every_step():
    agent = make_agent()

    for i in range(3):
        agent.predict(
            np.full(28, i, dtype=np.float32)
        )

    history = agent.model.calls[-1]

    torch.testing.assert_close(
        history[0, :, 0],
        torch.tensor([1.0, 2.0]),
    )


def test_reset_discards_previous_pick():
    agent = make_agent()

    agent.predict(
        np.zeros(28, dtype=np.float32)
    )

    assert agent.remaining_actions == 1

    agent.reset()

    assert agent.remaining_actions == 0
    assert len(agent.observations) == 0

    agent.predict(
        np.full(28, 10, dtype=np.float32)
    )

    torch.testing.assert_close(
        agent.model.calls[-1],
        torch.full((1, 2, 28), 10.0),
    )


def test_decoded_command():
    agent = make_agent()

    command = agent.predict_command(
        np.zeros(28, dtype=np.float32)
    )

    assert command.shape == (8,)
    assert np.isfinite(command).all()

    assert np.linalg.norm(
        command[3:7]
    ) == pytest.approx(1.0)

    assert command[7] == -1.0


def test_invalid_observation():
    agent = make_agent()

    with pytest.raises(ValueError):
        agent.predict(np.zeros(30))

    with pytest.raises(ValueError):
        agent.predict(
            np.full(28, np.nan)
        )


def test_observation_normalization():
    norm = normalization()
    norm["obs_mean"] = [2.0] * 28
    norm["obs_std"] = [2.0] * 28

    agent = DiffusionAgent(
        FakePolicy(),
        norm,
        action_horizon=2,
    )

    agent.predict(
        np.full(28, 6, dtype=np.float32)
    )

    torch.testing.assert_close(
        agent.model.calls[0],
        torch.full((1, 2, 28), 2.0),
    )


def test_checkpoint_loading(tmp_path):
    from scripts.learning.policy_contract import VERSION

    model = DiffusionPolicy(
        obs_horizon=2,
        pred_horizon=4,
        hidden_dim=8,
        num_blocks=1,
        diffusion_steps=4,
    )

    path = tmp_path / "diffusion_best.pt"

    torch.save({
        "contract": VERSION,
        "config": model.config,
        "model": model.state_dict(),
        "normalization": normalization(),
        "action_horizon": 2,
        "training_modes": ["physical"],
    }, path)

    agent = DiffusionAgent.load(
        path,
        device="cpu",
        seed=0,
    )

    action = agent.predict(
        np.zeros(28, dtype=np.float32)
    )

    assert action.shape == (8,)
    assert np.isfinite(action).all()
    assert np.all(np.abs(action) <= 1)
