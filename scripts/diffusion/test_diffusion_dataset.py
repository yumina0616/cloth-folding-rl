from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.diffusion.diffusion_dataset import (
    DiffusionSequenceDataset,
    observation_statistics,
)


def make_episode():
    obs = np.zeros((9, 29), dtype=np.float32)
    obs[:, 0] = np.arange(9)

    actions = np.zeros((9, 8), dtype=np.float32)
    actions[:, 0] = np.arange(9) / 10
    actions[:, 3] = 1.0
    actions[:, 7] = -1.0

    return SimpleNamespace(
        low_observations=obs,
        low_actions=actions,
        low_segments=((0, 3), (3, 6), (6, 9)),
    )


def make_dataset(episodes=None):
    if episodes is None:
        episodes = [make_episode()]

    return DiffusionSequenceDataset(
        episodes,
        np.full(8, -1, dtype=np.float32),
        np.full(8, 1, dtype=np.float32),
        np.zeros(29, dtype=np.float32),
        np.ones(29, dtype=np.float32),
        obs_horizon=2,
        pred_horizon=4,
        action_horizon=2,
    )


def test_sequence_shapes():
    dataset = make_dataset()
    assert len(dataset) == 9

    sample = dataset[0]

    assert sample["obs"].shape == (2, 29)
    assert sample["actions"].shape == (4, 8)
    assert sample["mask"].shape == (4,)


def test_observation_start_padding():
    dataset = make_dataset()

    torch.testing.assert_close(
        dataset[3]["obs"][:, 0],
        torch.tensor([3.0, 3.0]),
    )


def test_action_does_not_cross_segment():
    dataset = make_dataset()

    torch.testing.assert_close(
        dataset[2]["actions"][:, 0],
        torch.tensor([0.2, 0.2, 0.2, 0.2]),
    )

    torch.testing.assert_close(
        dataset[2]["mask"],
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
    )


def test_action_temporal_alignment():
    dataset = make_dataset()

    torch.testing.assert_close(
        dataset[1]["obs"][:, 0],
        torch.tensor([0.0, 1.0]),
    )

    torch.testing.assert_close(
        dataset[1]["actions"][:, 0],
        torch.tensor([0.1, 0.2, 0.2, 0.2]),
    )

    torch.testing.assert_close(
        dataset[1]["mask"],
        torch.tensor([1.0, 1.0, 0.0, 0.0]),
    )


def test_correction_segment_is_independent():
    dataset = make_dataset()

    torch.testing.assert_close(
        dataset[6]["obs"][:, 0],
        torch.tensor([6.0, 6.0]),
    )

    torch.testing.assert_close(
        dataset[6]["actions"][:, 0],
        torch.tensor([0.6, 0.7, 0.8, 0.8]),
    )

    torch.testing.assert_close(
        dataset[6]["mask"],
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
    )


def test_does_not_cross_episode():
    first = make_episode()
    second = make_episode()

    second.low_observations[:, 0] += 100

    dataset = make_dataset([first, second])

    torch.testing.assert_close(
        dataset[9]["obs"][:, 0],
        torch.tensor([100.0, 100.0]),
    )


def test_observation_statistics():
    mean, std = observation_statistics(
        [make_episode()]
    )

    assert mean.shape == (29,)
    assert std.shape == (29,)
    assert mean[0] == pytest.approx(4.0)
    assert np.all(std > 0)


def test_reject_missing_boundaries():
    ep = make_episode()
    ep.low_segments = ()

    with pytest.raises(ValueError, match="boundaries"):
        make_dataset([ep])


def test_reject_overlapping_segments():
    ep = make_episode()
    ep.low_segments = ((0, 4), (3, 6), (6, 9))

    with pytest.raises(ValueError, match="boundaries"):
        make_dataset([ep])


from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episode,
    load_diffusion_episodes,
)

from scripts.learning.demonstration_dataset import (
    load_episode,
)

from scripts.learning.test_demonstration_dataset import (
    make_episode as make_demo_episode,
)


def test_real_format_matches_bc(tmp_path):
    folder = make_demo_episode(tmp_path)

    bc = load_episode(folder)
    diffusion = load_diffusion_episode(folder)

    np.testing.assert_array_equal(
        diffusion.low_observations,
        bc.low_observations,
    )

    np.testing.assert_array_equal(
        diffusion.low_actions,
        bc.low_actions,
    )

    assert diffusion.low_segments == (
        (0, 2),
        (2, 4),
    )

    assert diffusion.mode == bc.mode


def test_release_actions_preserved(tmp_path):
    folder = make_demo_episode(tmp_path)

    episode = load_diffusion_episode(folder)

    assert episode.low_actions[1, 7] == 1.0
    assert episode.low_actions[3, 7] == 1.0

    assert episode.low_segments == (
        (0, 2),
        (2, 4),
    )


def test_real_format_correction_segments(tmp_path):
    import json

    folder = make_demo_episode(tmp_path)

    path = folder / "high_level.jsonl"

    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    correction = dict(records[0])
    correction["pair_index"] = 0
    correction["low_level_start"] = 6
    correction["low_level_end"] = 9

    records.append(correction)

    path.write_text(
        "\n".join(map(json.dumps, records))
    )

    with np.load(folder / "low_level.npz") as data:
        log = {
            key: data[key].copy()
            for key in data.files
        }

    for key in log:
        extra = log[key][:3].copy()

        if key == "time_s":
            extra += 6

        log[key] = np.concatenate(
            [log[key], extra],
            axis=0,
        )

    np.savez(folder / "low_level.npz", **log)

    episode = load_diffusion_episode(folder)
    bc = load_episode(folder)

    assert episode.low_segments == (
        (0, 2),
        (2, 4),
        (4, 6),
    )

    np.testing.assert_array_equal(
        episode.low_observations,
        bc.low_observations,
    )

    np.testing.assert_array_equal(
        episode.low_actions,
        bc.low_actions,
    )

    np.testing.assert_array_equal(
        episode.low_observations[4, 23:25],
        [1, 0],
    )


def test_invalid_phase_breaks_sequence(tmp_path):
    import json

    folder = make_demo_episode(tmp_path)

    path = folder / "high_level.jsonl"

    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    records[0]["low_level_end"] = 6
    records[1]["low_level_start"] = 6
    records[1]["low_level_end"] = 9

    path.write_text(
        "\n".join(map(json.dumps, records))
    )

    with np.load(folder / "low_level.npz") as data:
        log = {
            key: data[key].copy()
            for key in data.files
        }

    for key in log:
        extra = log[key][:3].copy()

        if key == "time_s":
            extra += 6

        log[key] = np.concatenate(
            [log[key], extra],
            axis=0,
        )

    log["phase"] = np.array([
        "carry",
        "carry",
        "settle",
        "carry",
        "carry",
        "physical_release",
        "carry",
        "carry",
        "physical_release",
    ])

    np.savez(folder / "low_level.npz", **log)

    episode = load_diffusion_episode(folder)
    bc = load_episode(folder)

    assert episode.low_segments == (
        (0, 1),
        (1, 3),
        (3, 5),
    )

    np.testing.assert_array_equal(
        episode.low_actions,
        bc.low_actions,
    )


def test_reject_invalid_demo(tmp_path):
    folder = make_demo_episode(
        tmp_path,
        overlap=True,
    )

    with pytest.raises(ValueError, match="overlapping"):
        load_diffusion_episode(folder)


def test_load_multiple_demos(tmp_path):
    make_demo_episode(tmp_path, "valid")

    make_demo_episode(
        tmp_path,
        "invalid",
        overlap=True,
    )

    episodes, rejected = load_diffusion_episodes(
        [tmp_path]
    )

    assert len(episodes) == 1
    assert len(rejected) == 1
    assert "overlapping" in rejected[0]["reason"]


def test_scripted_lift_filter_matches_bc(tmp_path):

    folder = make_demo_episode(tmp_path)

    original = load_episode(folder)

    with np.load(folder / "low_level.npz") as log:
        assert len(log["phase"]) == 6

    details = np.array([
        "1_grasp_check",
        "1_grasp_check",
        "1_release",
        "2_grasp_check",
        "2_fold_arc_1",
        "2_release",
    ])

    np.save(
        folder / "low_level_phase_detail.npy",
        details,
    )

    bc = load_episode(folder)
    diffusion = load_diffusion_episode(folder)

    assert len(original.low_actions) == 4
    assert len(bc.low_actions) == 3

    np.testing.assert_array_equal(
        bc.low_actions,
        original.low_actions[[1, 2, 3]],
    )

    np.testing.assert_array_equal(
        bc.low_observations,
        original.low_observations[[1, 2, 3]],
    )

    np.testing.assert_array_equal(
        bc.high_observations,
        original.high_observations,
    )

    np.testing.assert_array_equal(
        diffusion.low_observations,
        bc.low_observations,
    )

    np.testing.assert_array_equal(
        diffusion.low_actions,
        bc.low_actions,
    )

    assert diffusion.low_segments == (
        (0, 1),
        (1, 3),
    )
