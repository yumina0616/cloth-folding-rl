"""Analyze demonstrations before choosing diffusion hyperparameters."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episodes,
)

from scripts.learning.demonstration_dataset import (
    CARRY_PHASE,
    RELEASE_PHASES,
)


def summarize(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None

    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def analyze(episodes, pred_horizon=16):

    if pred_horizon < 1:
        raise ValueError("Invalid prediction horizon")

    if not episodes:
        raise ValueError("No valid episodes")

    intervals = []
    segment_lengths = []
    segment_durations = []

    total_actions = 0
    open_actions = 0
    release_windows = 0
    total_windows = 0

    initial_picks = 0
    correction_picks = 0

    allowed = {CARRY_PHASE, *RELEASE_PHASES}

    for ep in episodes:
        folder = Path(ep.path)

        records = [
            json.loads(line)
            for line in (folder / "high_level.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        initial_picks += min(2, len(records))
        correction_picks += max(0, len(records) - 2)

        with np.load(
            folder / "low_level.npz",
            allow_pickle=False,
        ) as log:

            times = log["time_s"]
            phases = log["phase"]

            for record in records:
                start = record["low_level_start"]
                end = record["low_level_end"]

                duration = 0.0

                for t in range(start + 1, end):
                    previous = str(phases[t - 1]).strip()
                    current = str(phases[t]).strip()

                    valid = (
                        previous in allowed
                        and current in allowed
                        and not (
                            previous in RELEASE_PHASES
                            and current == CARRY_PHASE
                        )
                    )

                    if valid:
                        dt = float(times[t] - times[t - 1])
                        intervals.append(dt)
                        duration += dt

                segment_durations.append(duration)

        actions = ep.low_actions

        total_actions += len(actions)

        opened = actions[:, 7] >= 0
        open_actions += int(opened.sum())

        for start, end in ep.low_segments:
            segment_lengths.append(end - start)

            # Count windows containing at least one open action.
            segment_open = opened[start:end].astype(np.int64)

            prefix = np.concatenate([
                [0],
                np.cumsum(segment_open),
            ])

            starts = np.arange(end - start)

            ends = np.minimum(
                starts + pred_horizon,
                end - start,
            )

            release_windows += int(
                ((prefix[ends] - prefix[starts]) > 0).sum()
            )

            total_windows += end - start

    dt = float(np.median(intervals)) if intervals else None

    report = {
        "episodes": len(episodes),
        "initial_picks": initial_picks,
        "correction_picks": correction_picks,
        "segments": len(segment_lengths),
        "total_actions": total_actions,
        "open_actions": open_actions,
        "open_action_ratio": open_actions / total_actions,
        "release_window_ratio": release_windows / total_windows,
        "segment_length": summarize(segment_lengths),
        "record_duration_s": summarize(segment_durations),
        "record_interval_s": summarize(intervals),
        "estimated_frequency_hz": (
            1 / dt if dt and dt > 0 else None
        ),
        "horizon_analysis": [],
    }

    for horizon in (8, 16, 32, 64, 128):
        report["horizon_analysis"].append({
            "horizon": horizon,
            "estimated_duration_s": (
                horizon * dt if dt else None
            ),
            "segments_long_enough_ratio": float(
                np.mean(
                    np.asarray(segment_lengths) >= horizon
                )
            ),
        })

    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--pred_horizon",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--output",
        default="runs/diffusion/data_analysis.json",
    )

    args = parser.parse_args()

    episodes, rejected = load_diffusion_episodes(
        args.data
    )

    episodes = [
        ep for ep in episodes
        if ep.mode == "physical"
    ]

    if not episodes:
        parser.error("No valid physical demonstrations")

    report = analyze(
        episodes,
        args.pred_horizon,
    )

    report["prediction_horizon"] = args.pred_horizon
    report["rejected_episodes"] = rejected

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
