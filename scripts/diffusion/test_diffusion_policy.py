import torch
import pytest

from scripts.diffusion.diffusion_policy import (
    DiffusionPolicy,
    cosine_beta_schedule,
)


def make_policy():
    return DiffusionPolicy(
        obs_dim=28,
        action_dim=8,
        obs_horizon=2,
        pred_horizon=16,
        hidden_dim=32,
        num_blocks=2,
        diffusion_steps=8,
    )


def make_batch():
    obs = torch.randn(4, 2, 28)
    actions = torch.rand(4, 16, 8) * 2 - 1
    mask = torch.ones(4, 16)

    return obs, actions, mask


def test_cosine_schedule():
    betas = cosine_beta_schedule(100)

    assert betas.shape == (100,)
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)

    alpha_bars = torch.cumprod(1 - betas, dim=0)

    assert torch.all(
        alpha_bars[1:] < alpha_bars[:-1]
    )


def test_forward_noise_formula():
    policy = make_policy()

    actions = torch.ones(2, 16, 8)
    noise = torch.zeros_like(actions)
    timestep = torch.tensor([0, 7])

    result = policy.add_noise(
        actions,
        timestep,
        noise,
    )

    expected = (
        policy.alpha_bars[timestep]
        .sqrt()
        .reshape(2, 1, 1)
        * actions
    )

    torch.testing.assert_close(result, expected)


def test_noise_prediction_shape():
    policy = make_policy()
    obs, actions, _ = make_batch()

    timestep = torch.tensor([0, 1, 2, 3])

    prediction = policy.predictor(
        actions,
        timestep,
        obs,
    )

    assert prediction.shape == (4, 16, 8)
    assert torch.isfinite(prediction).all()


def test_mask_excludes_padded_loss():
    target = torch.zeros(1, 4, 8)
    prediction = torch.zeros_like(target)

    prediction[:, 0] = 2.0
    prediction[:, 1:] = 100.0

    mask = torch.tensor([
        [1.0, 0.0, 0.0, 0.0]
    ])

    loss = DiffusionPolicy.masked_mse(
        prediction,
        target,
        mask,
    )

    assert loss.item() == pytest.approx(4.0)


def test_training_loss_backward():
    policy = make_policy()
    obs, actions, mask = make_batch()

    loss = policy.training_loss(
        obs,
        actions,
        mask,
    )

    assert torch.isfinite(loss)
    assert loss.item() > 0

    loss.backward()

    gradients = [
        p.grad
        for p in policy.parameters()
        if p.grad is not None
    ]

    assert gradients
    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    assert any(
        g.abs().sum() > 0
        for g in gradients
    )


def test_optimizer_updates_weights():
    policy = make_policy()
    obs, actions, mask = make_batch()

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=1e-3,
    )

    before = [
        p.detach().clone()
        for p in policy.parameters()
    ]

    optimizer.zero_grad()

    loss = policy.training_loss(
        obs,
        actions,
        mask,
    )

    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(
            before,
            policy.parameters(),
        )
    )


def test_sample_shape_and_bounds():
    policy = make_policy()
    policy.eval()

    obs = torch.randn(2, 2, 28)

    actions = policy.sample(obs)

    assert actions.shape == (2, 16, 8)
    assert torch.isfinite(actions).all()
    assert torch.all(actions >= -1)
    assert torch.all(actions <= 1)


def test_seeded_sampling():
    policy = make_policy()
    policy.eval()

    obs = torch.randn(1, 2, 28)

    first = policy.sample(
        obs,
        generator=torch.Generator().manual_seed(42),
    )

    second = policy.sample(
        obs,
        generator=torch.Generator().manual_seed(42),
    )

    torch.testing.assert_close(first, second)


def test_checkpoint_round_trip(tmp_path):
    policy = make_policy()
    policy.eval()

    path = tmp_path / "diffusion.pt"

    torch.save({
        "config": policy.config,
        "model": policy.state_dict(),
    }, path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    restored = DiffusionPolicy(
        **checkpoint["config"]
    )

    restored.load_state_dict(
        checkpoint["model"]
    )

    restored.eval()

    obs = torch.randn(1, 2, 28)

    first = policy.sample(
        obs,
        generator=torch.Generator().manual_seed(10),
    )

    second = restored.sample(
        obs,
        generator=torch.Generator().manual_seed(10),
    )

    torch.testing.assert_close(first, second)
