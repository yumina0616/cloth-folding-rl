"""State-conditioned DDPM for low-level cloth folding."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()

        if dim < 4 or dim % 2 != 0:
            raise ValueError("Embedding dimension must be even and >= 4")

        self.dim = dim

    def forward(self, timestep):
        half = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half,
                device=timestep.device,
                dtype=torch.float32,
            )
            / (half - 1)
        )

        angles = timestep.float()[:, None] * frequencies[None, :]

        return torch.cat(
            [angles.sin(), angles.cos()],
            dim=-1,
        )


class ConditionalResidualBlock(nn.Module):

    def __init__(self, channels, cond_dim):
        super().__init__()

        self.conv1 = nn.Conv1d(
            channels, channels, 3, padding=1
        )

        self.conv2 = nn.Conv1d(
            channels, channels, 3, padding=1
        )

        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)

        self.condition = nn.Linear(
            cond_dim, channels * 2
        )

    def forward(self, x, condition):
        h = self.norm1(self.conv1(x))

        scale, shift = self.condition(
            condition
        ).chunk(2, dim=-1)

        h = h * (1 + scale.unsqueeze(-1))
        h = h + shift.unsqueeze(-1)

        h = F.silu(h)
        h = F.silu(self.norm2(self.conv2(h)))

        return x + h


class ConditionalNoisePredictor(nn.Module):

    def __init__(
        self,
        obs_dim=29,
        action_dim=8,
        obs_horizon=2,
        pred_horizon=16,
        hidden_dim=128,
        num_blocks=4,
    ):
        super().__init__()

        if hidden_dim < 8 or hidden_dim % 8:
            raise ValueError("hidden_dim must be divisible by 8")

        if min(
            obs_dim,
            action_dim,
            obs_horizon,
            pred_horizon,
            num_blocks,
        ) < 1:
            raise ValueError("Invalid model dimensions")

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        self.time_encoder = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.obs_encoder = nn.Sequential(
            nn.Linear(
                obs_dim * obs_horizon,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.input_projection = nn.Conv1d(
            action_dim, hidden_dim, 1
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1, hidden_dim, pred_horizon
            )
        )

        self.blocks = nn.ModuleList([
            ConditionalResidualBlock(
                hidden_dim,
                hidden_dim * 2,
            )
            for _ in range(num_blocks)
        ])

        self.output_projection = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, action_dim, 1),
        )

    def forward(self, noisy_actions, timestep, obs):
        batch = noisy_actions.shape[0]

        if noisy_actions.shape != (
            batch,
            self.pred_horizon,
            self.action_dim,
        ):
            raise ValueError("Invalid noisy action shape")

        if obs.shape != (
            batch,
            self.obs_horizon,
            self.obs_dim,
        ):
            raise ValueError("Invalid observation shape")

        if timestep.shape != (batch,):
            raise ValueError("Invalid timestep shape")

        time_embedding = self.time_encoder(timestep)

        obs_embedding = self.obs_encoder(
            obs.reshape(batch, -1)
        )

        condition = torch.cat(
            [time_embedding, obs_embedding],
            dim=-1,
        )

        x = self.input_projection(
            noisy_actions.transpose(1, 2)
        )

        x = x + self.position_embedding

        for block in self.blocks:
            x = block(x, condition)

        return self.output_projection(x).transpose(1, 2)


def cosine_beta_schedule(steps, offset=0.008):
    if steps < 2:
        raise ValueError("Diffusion steps must be >= 2")

    x = torch.linspace(
        0, steps, steps + 1,
        dtype=torch.float64,
    )

    cumulative = torch.cos(
        ((x / steps) + offset)
        / (1 + offset)
        * math.pi / 2
    ).square()

    cumulative = cumulative / cumulative[0]

    betas = 1 - cumulative[1:] / cumulative[:-1]

    return betas.clamp(
        min=1e-6, max=0.999
    ).float()


class DiffusionPolicy(nn.Module):

    def __init__(
        self,
        obs_dim=29,
        action_dim=8,
        obs_horizon=2,
        pred_horizon=16,
        hidden_dim=128,
        num_blocks=4,
        diffusion_steps=100,
    ):
        super().__init__()

        self.config = {
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "obs_horizon": obs_horizon,
            "pred_horizon": pred_horizon,
            "hidden_dim": hidden_dim,
            "num_blocks": num_blocks,
            "diffusion_steps": diffusion_steps,
        }

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.diffusion_steps = diffusion_steps

        self.predictor = ConditionalNoisePredictor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )

        betas = cosine_beta_schedule(diffusion_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        alpha_bars_prev = torch.cat([
            torch.ones(1),
            alpha_bars[:-1],
        ])

        posterior_variance = (
            betas
            * (1 - alpha_bars_prev)
            / (1 - alpha_bars)
        )

        posterior_mean_coef1 = (
            betas
            * alpha_bars_prev.sqrt()
            / (1 - alpha_bars)
        )

        posterior_mean_coef2 = (
            alphas.sqrt()
            * (1 - alpha_bars_prev)
            / (1 - alpha_bars)
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

        self.register_buffer(
            "posterior_variance",
            posterior_variance,
        )

        self.register_buffer(
            "posterior_mean_coef1",
            posterior_mean_coef1,
        )

        self.register_buffer(
            "posterior_mean_coef2",
            posterior_mean_coef2,
        )

    @staticmethod
    def _extract(values, timestep):
        return values[timestep].reshape(-1, 1, 1)

    def add_noise(self, actions, timestep, noise=None):
        if noise is None:
            noise = torch.randn_like(actions)

        alpha_bar = self._extract(
            self.alpha_bars, timestep
        )

        return (
            alpha_bar.sqrt() * actions
            + (1 - alpha_bar).sqrt() * noise
        )

    @staticmethod
    def masked_mse(predicted, target, mask):
        if predicted.shape != target.shape:
            raise ValueError("Prediction and target shape mismatch")

        if mask.shape != predicted.shape[:2]:
            raise ValueError("Invalid mask shape")

        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Mask must be binary")

        if not bool((mask.sum(dim=1) > 0).all()):
            raise ValueError("Every sequence needs valid actions")

        mask = mask.to(
            device=predicted.device,
            dtype=predicted.dtype,
        ).unsqueeze(-1)

        squared_error = (predicted - target).square()

        return (
            (squared_error * mask).sum()
            / (mask.sum() * predicted.shape[-1])
        )

    def training_loss(
        self,
        obs,
        actions,
        mask,
        *,
        timestep=None,
        noise=None,
    ):
        batch = actions.shape[0]

        if timestep is None:
            timestep = torch.randint(
                0,
                self.diffusion_steps,
                (batch,),
                device=actions.device,
            )

        if noise is None:
            noise = torch.randn_like(actions)

        noisy_actions = self.add_noise(
            actions,
            timestep,
            noise,
        )

        predicted_noise = self.predictor(
            noisy_actions,
            timestep,
            obs,
        )

        return self.masked_mse(
            predicted_noise,
            noise,
            mask,
        )

    @torch.no_grad()
    def sample(self, obs, *, generator=None):
        if obs.ndim != 3:
            raise ValueError("Expected batched observations")

        batch = obs.shape[0]

        actions = torch.randn(
            (
                batch,
                self.pred_horizon,
                self.action_dim,
            ),
            device=obs.device,
            dtype=obs.dtype,
            generator=generator,
        )

        for step in reversed(range(self.diffusion_steps)):
            timestep = torch.full(
                (batch,),
                step,
                device=obs.device,
                dtype=torch.long,
            )

            predicted_noise = self.predictor(
                actions,
                timestep,
                obs,
            )

            alpha_bar = self._extract(
                self.alpha_bars,
                timestep,
            )

            predicted_clean = (
                actions
                - (1 - alpha_bar).sqrt() * predicted_noise
            ) / alpha_bar.sqrt()

            predicted_clean = predicted_clean.clamp(-1, 1)

            mean = (
                self.posterior_mean_coef1[step]
                * predicted_clean
                + self.posterior_mean_coef2[step]
                * actions
            )

            if step > 0:
                noise = torch.randn(
                    actions.shape,
                    device=actions.device,
                    dtype=actions.dtype,
                    generator=generator,
                )

                actions = (
                    mean
                    + self.posterior_variance[step].sqrt()
                    * noise
                )
            else:
                actions = mean

        return actions.clamp(-1, 1)
