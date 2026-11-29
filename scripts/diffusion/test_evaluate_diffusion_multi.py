import json
from types import SimpleNamespace

import pytest

from scripts.learning import evaluate_multi as baseline

from scripts.diffusion.evaluate_diffusion_multi import (
    build_diffusion_command,
    check_matched_initial_conditions,
    evaluate_diffusion,
)


def make_args(tmp_path):

    return SimpleNamespace(
        isaaclab=tmp_path / "isaaclab.sh",
        bc_dir=tmp_path / "bc",
        diffusion_checkpoint=tmp_path / "diffusion_best.pt",
        pos_jitter=0.03,
        yaw_jitter=30.0,
        max_low_steps=5000,
        max_iterations=20000,
        max_corrections=2,
        final_settle_seconds=3.0,
        terminal_settle_seconds=3.0,
    )


def test_environment_arguments_match_baseline(
    tmp_path,
    monkeypatch,
):

    args = make_args(tmp_path)
    captured = {}

    def fake_run(cmd, **kwargs):

        captured["cmd"] = cmd

        kwargs["stdout"].write(
            '[INIT] {"seed": 1000}\n'
        )

        kwargs["stdout"].write(
            'BC_EVAL {"completed": true, "transitions": []}\n'
        )

    monkeypatch.setattr(
        baseline.subprocess,
        "run",
        fake_run,
    )

    baseline.evaluate(
        args,
        args.bc_dir,
        1000,
        tmp_path / "baseline.log",
    )

    original = captured["cmd"]

    diffusion = build_diffusion_command(
        args,
        1000,
        tmp_path / "result.json",
    )

    assert original[:2] == diffusion[:2]

    assert diffusion[2] == (
        "scripts/diffusion/run_diffusion_policy.py"
    )

    filtered = diffusion.copy()

    filtered[2] = original[2]

    for flag in (
        "--diffusion_checkpoint",
        "--result_output",
    ):
        index = filtered.index(flag)
        del filtered[index:index + 2]

    assert filtered == original


def test_matching_initial_conditions():

    initial = {
        "seed": 1000,
        "x": 0.5,
        "y": -0.05,
        "yaw_deg": 10.0,
    }

    results = [
        {"initial": initial.copy()}
        for _ in range(3)
    ]

    check_matched_initial_conditions(results)


def test_reject_unmatched_conditions():

    results = [
        {"initial": {"seed": 1000, "x": 0.5}},
        {"initial": {"seed": 1000, "x": 0.6}},
    ]

    with pytest.raises(
        RuntimeError,
        match="Unmatched",
    ):
        check_matched_initial_conditions(results)


def test_diffusion_result_parsing(
    tmp_path,
    monkeypatch,
):

    args = make_args(tmp_path)

    def fake_run(cmd, **kwargs):

        output = cmd[
            cmd.index("--result_output") + 1
        ]

        from pathlib import Path

        Path(output).write_text(json.dumps({
            "completed": True,
            "seed": 1000,
            "success": False,
            "transitions": [
                {
                    "event": "pick",
                    "initialized": True,
                },
                {
                    "event": "low_transition",
                    "slipped": True,
                    "dropped": False,
                    "timeout": False,
                    "lift_verified": True,
                },
            ],
        }))

        kwargs["stdout"].write(
            '[INIT] {"seed": 1000}\n'
        )

    monkeypatch.setattr(
        baseline.subprocess,
        "run",
        fake_run,
    )

    result = evaluate_diffusion(
        args,
        1000,
        tmp_path / "episode.log",
    )

    assert result["completed"]
    assert result["slipped"]
    assert result["lift_verified"]
    assert not result["dropped"]
    assert not result["pick_failed"]
