import numpy as np
import pytest

from scripts.learning.policy_contract import (
    extract_low_policy_action,
    normalize_low_policy_action,
    decode_low_policy_action,
)


def test_extract_action():
    raw = [0.4, 0.2, 0.3, 1, 0, 0, 0, -1]

    action = extract_low_policy_action(raw)

    assert action.shape == (4,)
    np.testing.assert_allclose(action, [0.4, 0.2, 0.3, -1])


def test_action_roundtrip():
    action = [0.4, 0.2, 0.3, -1]
    quat = [0.8, 0.6, 0.0, 0.0]
    low = [-1.0] * 4
    high = [1.0] * 4

    normalized = normalize_low_policy_action(action, low, high)
    decoded = decode_low_policy_action(normalized, low, high, quat)

    assert normalized.shape == (4,)
    assert decoded.shape == (8,)

    np.testing.assert_allclose(decoded[:3], action[:3], atol=1e-6)
    np.testing.assert_allclose(decoded[3:7], quat, atol=1e-6)
    assert decoded[7] == -1


def test_gripper_discretization():
    for value in [-0.3, 0.3]:
        decoded = decode_low_policy_action(
            [0, 0, 0, value],
            [-1] * 4,
            [1] * 4,
            [1, 0, 0, 0],
        )

        assert decoded[7] == np.sign(value)


def test_invalid_quaternion():
    with pytest.raises(ValueError, match="quaternion"):
        decode_low_policy_action(
            [0] * 4,
            [-1] * 4,
            [1] * 4,
            [0] * 4,
        )


def test_bc_training_4d(tmp_path):
    import json
    from stable_baselines3 import PPO
    from scripts.learning.train_bc import train
    from scripts.learning.demonstration_dataset import load_episode
    from scripts.learning.test_demonstration_dataset import make_episode

    episodes = [
        load_episode(make_episode(tmp_path, f"ep{i}"))
        for i in range(3)
    ]

    output = tmp_path / "bc_4d"

    train(
        episodes,
        output,
        epochs=1,
        batch_size=4,
        device="cpu",
    )

    high = PPO.load(output / "high_bc_ppo.zip", device="cpu")
    low = PPO.load(output / "low_bc_ppo.zip", device="cpu")

    assert high.observation_space.shape == (33,)
    assert high.action_space.shape == (2,)
    assert low.observation_space.shape == (29,)
    assert low.action_space.shape == (4,)

    bounds = json.loads(
        (output / "low_action_bounds.json").read_text(encoding="utf-8")
    )

    assert len(bounds["low"]) == 4
    assert len(bounds["high"]) == 4
    assert bounds["action_order"] == ["x", "y", "z", "gripper"]

    action, _ = low.predict(
        episodes[0].low_observations[0],
        deterministic=True,
    )

    assert action.shape == (4,)
    assert np.isfinite(action).all()


def test_ppo_update_4d():
    from scripts.learning.train_bc import _make_model
    from scripts.rl.ppo_policy_update import (
        PPOTransition,
        sample_action,
        ppo_update,
    )

    model = _make_model("low", seed=0, device="cpu")

    assert model.action_space.shape == (4,)

    transitions = []

    for i in range(8):
        obs = np.zeros(29, dtype=np.float32)
        obs[18] = 1.0

        action, value, log_prob = sample_action(model, obs)

        assert action.shape == (4,)

        transitions.append(
            PPOTransition(
                obs,
                action,
                log_prob,
                value,
                float(i),
                i == 7,
            )
        )

    result = ppo_update(
        model,
        [transitions],
        epochs=1,
        minibatch_size=4,
    )

    assert result["samples"] == 8
    assert result["updates"] > 0
    assert np.isfinite(result["mean_loss"])
