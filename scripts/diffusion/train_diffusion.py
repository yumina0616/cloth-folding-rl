"""Train the independent low-level Diffusion Policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.learning.demonstration_dataset import split_episodes
from scripts.learning.policy_contract import VERSION
from scripts.learning.training_progress import progress

from scripts.diffusion.diffusion_dataset import (
    load_diffusion_episodes,
    observation_statistics,
    DiffusionSequenceDataset,
)

from scripts.diffusion.diffusion_policy import DiffusionPolicy


def training_action_bounds(episodes, margin=0.05):
    """Use the same bounds convention as the existing BC trainer."""

    actions = np.concatenate([
        ep.low_actions for ep in episodes
    ], axis=0)

    if (
        actions.ndim != 2
        or actions.shape[1] != 8
        or len(actions) == 0
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Invalid training actions")

    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("Invalid position margin")

    if np.any(np.abs(actions[:, 3:]) > 1.0001):
        raise ValueError("Invalid quaternion or gripper bounds")

    if np.any(
        np.linalg.norm(actions[:, 3:7], axis=1) < 1e-6
    ):
        raise ValueError("Zero action quaternion")

    lower = np.full(4, -1.0, dtype=np.float32)
    upper = np.full(4, 1.0, dtype=np.float32)

    lower[:3] = actions[:, :3].min(axis=0) - margin
    upper[:3] = actions[:, :3].max(axis=0) + margin

    return lower, upper


def dataset_hash(episodes):
    digest = hashlib.sha256()

    for ep in episodes:
        for value in (
            ep.low_observations,
            ep.low_actions,
            np.asarray(ep.low_segments, dtype=np.int64),
        ):
            array = np.ascontiguousarray(value)

            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())

    return digest.hexdigest()


def save_checkpoint(path, state):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_json(path, data):
    temporary = path.with_name(path.name + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def run_epoch(
    model,
    dataset,
    batch_size,
    device,
    seed,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    total_loss = 0.0
    total_actions = 0.0

    with torch.set_grad_enabled(training):

        for batch in progress(
            loader,
            len(loader),
            "Diffusion training" if training else "Diffusion validation",
        ):
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            mask = batch["mask"].to(device)

            timestep = torch.randint(
                0,
                model.diffusion_steps,
                (len(obs),),
                generator=generator,
                device=device,
            )

            noise = torch.randn(
                actions.shape,
                generator=generator,
                device=device,
                dtype=actions.dtype,
            )

            loss = model.training_loss(
                obs,
                actions,
                mask,
                timestep=timestep,
                noise=noise,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite diffusion loss")

            if training:
                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                    error_if_nonfinite=True,
                )

                optimizer.step()

            valid_actions = float(mask.sum().item())

            total_loss += (
                float(loss.detach().item())
                * valid_actions
            )

            total_actions += valid_actions

    if total_actions <= 0:
        raise RuntimeError("No valid training actions")

    return total_loss / total_actions


def train(
    episodes,
    output,
    *,
    epochs=100,
    batch_size=64,
    seed=0,
    device="cpu",
    validation_fraction=0.2,
    position_margin_m=0.05,
    learning_rate=3e-4,
    obs_horizon=2,
    pred_horizon=16,
    action_horizon=8,
    hidden_dim=128,
    num_blocks=4,
    diffusion_steps=100,
    resume=False,
):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Invalid epochs or batch size")

    if seed < 0:
        raise ValueError("Seed must be non-negative")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid learning rate")

    if not episodes:
        raise ValueError("No demonstrations")

    if any(ep.mode != "physical" for ep in episodes):
        raise ValueError(
            "Use physical demonstrations only for this experiment"
        )

    device = torch.device(device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    latest_path = output / "diffusion_latest.pt"
    best_path = output / "diffusion_best.pt"
    report_path = output / "diffusion_training_report.json"
    settings_path = output / "diffusion_training_config.json"

    if resume:
        if not latest_path.is_file():
            raise ValueError("No checkpoint available for resume")
    elif any(p.exists() for p in (
        latest_path, best_path, report_path, settings_path
    )):
        raise ValueError(
            "Existing training run. Use --resume or a new output"
        )

    train_set, val_set = split_episodes(
        episodes,
        validation_fraction,
        seed,
    )

    lower, upper = training_action_bounds(
        train_set,
        position_margin_m,
    )

    obs_mean, obs_std = observation_statistics(
        train_set
    )

    dataset_kwargs = {
        "action_low": lower,
        "action_high": upper,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "obs_horizon": obs_horizon,
        "pred_horizon": pred_horizon,
        "action_horizon": action_horizon,
    }

    train_dataset = DiffusionSequenceDataset(
        train_set,
        **dataset_kwargs,
        training=True,
    )

    val_dataset = DiffusionSequenceDataset(
        val_set,
        **dataset_kwargs,
        training=False,
    )

    torch.manual_seed(seed)

    model = DiffusionPolicy(
        obs_dim=29,
        action_dim=4,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        diffusion_steps=diffusion_steps,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    normalization = {
        "obs_mean": obs_mean.tolist(),
        "obs_std": obs_std.tolist(),
        "action_low": lower.tolist(),
        "action_high": upper.tolist(),
    }

    settings = {
        "contract": VERSION,
        "method": "state-conditioned low-level DDPM",
        "config": model.config,
        "action_horizon": action_horizon,
        "seed": seed,
        "device": str(device),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "validation_fraction": validation_fraction,
        "position_margin_m": position_margin_m,
        "train_episodes": [ep.path for ep in train_set],
        "validation_episodes": [ep.path for ep in val_set],
        "dataset_hash": dataset_hash(train_set + val_set),
        "normalization": normalization,
        "training_modes": ["physical"],
    }

    history = []
    best_loss = float("inf")
    best_state = None
    start_epoch = 0

    if resume:
        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["settings"] != settings:
            raise ValueError(
                "Dataset or training settings have changed"
            )

        start_epoch = checkpoint["completed_epochs"]
        history = checkpoint["history"]
        best_loss = checkpoint["best_loss"]
        best_state = checkpoint["best_state"]

        if not (
            1 <= start_epoch <= epochs
            and len(history) == start_epoch
        ):
            raise ValueError("Invalid checkpoint epoch")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        save_checkpoint(best_path, best_state)

        print(
            f"[RESUME] completed={start_epoch}/{epochs}",
            flush=True,
        )

    save_json(settings_path, settings)

    print(
        f"train_episodes={len(train_set)} "
        f"validation_episodes={len(val_set)} "
        f"train_samples={len(train_dataset)} "
        f"validation_samples={len(val_dataset)}",
        flush=True,
    )

    for epoch in progress(
        range(start_epoch, epochs),
        epochs - start_epoch,
        "Diffusion remaining epochs",
    ):
        print(
            f"[DIFFUSION] Starting epoch {epoch + 1}/{epochs}",
            flush=True,
        )

        train_loss = run_epoch(
            model,
            train_dataset,
            batch_size,
            device,
            seed + epoch + 1,
            optimizer,
        )

        # Fixed validation noise allows comparison across epochs.
        validation_loss = run_epoch(
            model,
            val_dataset,
            batch_size,
            device,
            seed + 1000000,
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        })

        improved = validation_loss < best_loss

        if improved:
            best_loss = validation_loss

            best_state = {
                "contract": VERSION,
                "config": model.config,
                "model": {
                    key: value.detach().cpu().clone()
                    for key, value
                    in model.state_dict().items()
                },
                "normalization": normalization,
                "action_horizon": action_horizon,
                "training_modes": ["physical"],
                "seed": seed,
                "epoch": epoch + 1,
                "validation_loss": validation_loss,
            }

        save_checkpoint(latest_path, {
            "settings": settings,
            "completed_epochs": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_loss": best_loss,
            "best_state": best_state,
        })

        if improved:
            save_checkpoint(best_path, best_state)

        print(
            f"[DIFFUSION] epoch={epoch + 1}/{epochs} "
            f"train={train_loss:.6f} "
            f"val={validation_loss:.6f}",
            flush=True,
        )

        save_json(report_path, {
            "settings": settings,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset),
            "best_validation_loss": best_loss,
            "best_epoch": best_state["epoch"],
            "history": history,
        })

    report = {
        "settings": settings,
        "train_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "best_validation_loss": best_loss,
        "best_epoch": best_state["epoch"],
        "history": history,
    }

    save_json(report_path, report)

    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data", nargs="+", required=True
    )

    parser.add_argument(
        "--output",
        default="runs/diffusion/training",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")

    parser.add_argument(
        "--validation_fraction", type=float, default=0.2
    )

    parser.add_argument(
        "--position_margin_m", type=float, default=0.05
    )

    parser.add_argument(
        "--learning_rate", type=float, default=3e-4
    )

    parser.add_argument("--obs_horizon", type=int, default=2)
    parser.add_argument("--pred_horizon", type=int, default=16)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_blocks", type=int, default=4)

    parser.add_argument(
        "--diffusion_steps", type=int, default=100
    )

    parser.add_argument(
        "--resume", action="store_true"
    )

    args = parser.parse_args()

    options = vars(args).copy()

    roots = options.pop("data")
    output = options.pop("output")

    episodes, rejected = load_diffusion_episodes(
        roots
    )

    print(
        f"accepted={len(episodes)} "
        f"rejected={len(rejected)}",
        flush=True,
    )

    if rejected:
        print(
            json.dumps(rejected[:10], indent=2),
            flush=True,
        )

    if not episodes:
        parser.error("No valid demonstrations found")

    try:
        train(
            episodes,
            output,
            **options,
        )
    except ValueError as exc:
        parser.error(str(exc))

    save_json(
        Path(output) / "rejected_episodes.json",
        rejected,
    )


if __name__ == "__main__":
    main()
