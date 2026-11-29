import numpy as np
import pytest
import torch

from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episode,
    observation_statistics,
)

from scripts.diffusion.train_diffusion import train

from scripts.learning.demonstration_dataset import (
    split_episodes,
)

from scripts.learning.test_demonstration_dataset import (
    make_episode,
)


def make_episodes(tmp_path):
    return [
        load_diffusion_episode(
            make_episode(tmp_path, f"ep{i}")
        )
        for i in range(3)
    ]


def small_options():
    return {
        "batch_size": 4,
        "seed": 0,
        "device": "cpu",
        "obs_horizon": 2,
        "pred_horizon": 4,
        "action_horizon": 2,
        "hidden_dim": 8,
        "num_blocks": 1,
        "diffusion_steps": 4,
    }


def test_training_smoke_and_checkpoint(tmp_path):
    episodes = make_episodes(tmp_path)

    output = tmp_path / "training"

    report = train(
        episodes,
        output,
        epochs=1,
        **small_options(),
    )

    assert len(report["history"]) == 1

    assert np.isfinite(
        report["best_validation_loss"]
    )

    assert (output / "diffusion_best.pt").is_file()
    assert (output / "diffusion_latest.pt").is_file()
    assert (
        output / "diffusion_training_report.json"
    ).is_file()

    checkpoint = torch.load(
        output / "diffusion_best.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["action_horizon"] == 2
    assert checkpoint["config"]["obs_dim"] == 28
    assert checkpoint["config"]["action_dim"] == 8

    assert all(
        torch.isfinite(value).all()
        for value in checkpoint["model"].values()
    )

    train_set, val_set = split_episodes(
        episodes, 0.2, 0
    )

    assert report["settings"]["train_episodes"] == [
        ep.path for ep in train_set
    ]

    assert report["settings"]["validation_episodes"] == [
        ep.path for ep in val_set
    ]

    mean, std = observation_statistics(train_set)

    np.testing.assert_allclose(
        checkpoint["normalization"]["obs_mean"],
        mean,
    )

    np.testing.assert_allclose(
        checkpoint["normalization"]["obs_std"],
        std,
    )


def test_resume_training(tmp_path):
    episodes = make_episodes(tmp_path)
    output = tmp_path / "resume"

    first = train(
        episodes,
        output,
        epochs=1,
        **small_options(),
    )

    resumed = train(
        episodes,
        output,
        epochs=2,
        resume=True,
        **small_options(),
    )

    assert len(resumed["history"]) == 2
    assert resumed["history"][0] == first["history"][0]

    checkpoint = torch.load(
        output / "diffusion_latest.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["completed_epochs"] == 2


def test_resume_rejects_changed_settings(tmp_path):
    episodes = make_episodes(tmp_path)
    output = tmp_path / "resume"

    train(
        episodes,
        output,
        epochs=1,
        **small_options(),
    )

    changed = small_options()
    changed["learning_rate"] = 0.001

    with pytest.raises(ValueError, match="settings"):
        train(
            episodes,
            output,
            epochs=2,
            resume=True,
            **changed,
        )
