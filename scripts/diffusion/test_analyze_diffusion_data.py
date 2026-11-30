import pytest

from scripts.diffusion.analyze_diffusion_data import analyze

from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episode,
)

from scripts.learning.test_demonstration_dataset import (
    make_episode,
)


def test_demo_statistics(tmp_path):
    folder = make_episode(tmp_path)
    episode = load_diffusion_episode(folder)

    result = analyze([episode], pred_horizon=2)

    assert result["episodes"] == 1
    assert result["initial_picks"] == 2
    assert result["correction_picks"] == 0
    assert result["segments"] == 2
    assert result["total_actions"] == 4
    assert result["open_actions"] == 2

    assert result["open_action_ratio"] == pytest.approx(0.5)

    assert result["segment_length"]["mean"] == pytest.approx(2)

    assert result["estimated_frequency_hz"] == pytest.approx(1.0)


def test_release_window_ratio(tmp_path):
    folder = make_episode(tmp_path)
    episode = load_diffusion_episode(folder)

    short = analyze([episode], pred_horizon=1)
    long = analyze([episode], pred_horizon=2)

    assert short["release_window_ratio"] == pytest.approx(0.5)
    assert long["release_window_ratio"] == pytest.approx(1.0)


def test_invalid_horizon(tmp_path):
    folder = make_episode(tmp_path)
    episode = load_diffusion_episode(folder)

    with pytest.raises(ValueError, match="horizon"):
        analyze([episode], pred_horizon=0)


def test_empty_episodes():
    with pytest.raises(ValueError, match="episodes"):
        analyze([])
