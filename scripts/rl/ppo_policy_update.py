"""PPO policy update for two separate BC-pretrained SB3 PPO actor-critics.

This module only *updates* collected on-policy episodes; it does not launch Isaac,
reset its cloth, or collect trajectories. Call `sample_action` at each policy
*decision*, append PPOTransition after the outcome, and `update_two_policies`
only after complete trajectories have been collected. Do not reuse old rollouts.

High-policy reward should credit an entire scripted-pick + low-level option,
while low-policy reward is the bridge's per-active-action reward. Never add
SETTLE frames as low-policy decisions. Each `PPOTransition` sequence must end
with done=True (no terminal bootstrap). Truncation bootstrapping is NOT handled.
"""
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scripts.learning.training_progress import progress


@dataclass
class PPOTransition:
    observation: np.ndarray
    action: np.ndarray  # RAW policy sample; not decoded/clipped IK action
    log_prob: float
    value: float
    reward: float
    done: bool
    # Privileged simulator state for an asymmetric critic (training only).
    critic_obs: Optional[np.ndarray] = None


class PrivilegedCritic(torch.nn.Module):
    """Value network on PPOTransition.critic_obs (asymmetric actor-critic).

    Lives next to the SB3 checkpoint (`<level>_critic.pt`); the actor never
    sees its inputs. Inputs are standardized with statistics frozen at the
    first update, so a saved critic keeps meaning the same thing.
    """

    def __init__(self, input_dim, hidden=256, learning_rate=3e-4):
        super().__init__()
        self.input_dim = int(input_dim)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1))
        self.register_buffer("obs_mean", torch.zeros(self.input_dim))
        self.register_buffer("obs_std", torch.ones(self.input_dim))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

    def fit_normalizer(self, observations):
        if not bool(self.fitted):
            self.obs_mean.copy_(observations.mean(0))
            self.obs_std.copy_(observations.std(0, unbiased=False).clamp_min(1e-3))
            self.fitted.fill_(True)

    def forward(self, observations):
        return self.net((observations - self.obs_mean) / self.obs_std).squeeze(-1)

    def save(self, path):
        torch.save({"input_dim": self.input_dim, "state": self.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)

    @classmethod
    def load_or_create(cls, path, input_dim, learning_rate=3e-4):
        critic = cls(input_dim, learning_rate=learning_rate)
        if path is not None and Path(path).exists():
            data = torch.load(path, map_location="cpu")
            if data["input_dim"] != input_dim:
                raise ValueError(f"Critic input {data['input_dim']} != {input_dim}")
            critic.load_state_dict(data["state"])
            critic.optimizer.load_state_dict(data["optimizer"])
        for group in critic.optimizer.param_groups:
            group["lr"] = float(learning_rate)
        return critic


def sample_action(model, observation):
    """Sample a PPO action and save its original log-probability/value."""
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != model.observation_space.shape or not np.isfinite(obs).all():
        raise ValueError(f"Expected finite observation {model.observation_space.shape}")
    with torch.no_grad():
        tensor = torch.as_tensor(obs[None], device=model.device)
        actions, values, log_probs = model.policy(tensor, deterministic=False)
    return (actions[0].detach().cpu().numpy().astype(np.float32),
            float(values[0].item()), float(log_probs[0].item()))


def advantages_from_complete_episodes(episodes, *, gamma=0.99, gae_lambda=0.95):
    """GAE for COMPLETE trajectories only; concatenated episodes don't leak returns."""
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0,1]")
    if not episodes or any(not ep or ep[-1].done is not True for ep in episodes):
        raise ValueError("Only nonempty, fully terminated trajectories are supported")
    flat, advantages, returns = [], [], []
    for episode in episodes:
        ep_adv = np.zeros(len(episode), dtype=np.float32)
        next_value, next_advantage = 0.0, 0.0
        for i in range(len(episode) - 1, -1, -1):
            t = episode[i]
            if not all(np.isfinite([t.reward, t.value, t.log_prob])):
                raise ValueError("Nonfinite rollout data")
            if t.done and i != len(episode) - 1:
                raise ValueError("Split trajectories at episode boundaries")
            nonterminal = 0.0 if t.done else 1.0
            delta = t.reward + gamma * next_value * nonterminal - t.value
            next_advantage = delta + gamma * gae_lambda * nonterminal * next_advantage
            ep_adv[i] = next_advantage
            next_value = t.value
        flat.extend(episode)
        advantages.extend(ep_adv.tolist())
        returns.extend((ep_adv + np.asarray([t.value for t in episode])).tolist())
    return flat, np.asarray(advantages, dtype=np.float32), np.asarray(returns, dtype=np.float32)


@torch.enable_grad()
def ppo_update(model, episodes, *, epochs=4, minibatch_size=64,
               gamma=0.99, gae_lambda=0.95, clip_range=0.2,
               value_coef=0.5, entropy_coef=0.0, max_grad_norm=0.5,
               update_actor=True, learning_rate=None, target_kl=None,
               anchor_model=None, anchor_coef=0.0, critic=None):
    """One clipped-PPO update on fresh complete episodes for one SB3 PPO model.

    update_actor=False trains only the value head (critic warm-up): the loss
    has no actor term, so actor weights and log_std get no gradient.
    learning_rate overrides the optimizer rate saved with the model (BC used 3e-4).
    target_kl stops the actor update before any minibatch step whose approximate
    KL to the collecting policy passes 1.5 * target_kl (as in SB3), keeping
    fine-tuning close to the BC policy.
    anchor_model/anchor_coef add anchor_coef * KL(policy || anchor) per sample,
    so the actor cannot drift far from the frozen BC policy across rounds
    (target_kl only limits the step away from the previous round's policy).
    critic: a PrivilegedCritic. Its values on critic_obs replace the SB3 value
    head for GAE and the value loss; after an actor early stop the remaining
    epochs keep training the critic only.
    """
    if epochs < 1 or minibatch_size < 1 or clip_range <= 0 or max_grad_norm <= 0:
        raise ValueError("Invalid PPO hyperparameters")
    if learning_rate is not None:
        if not learning_rate > 0:
            raise ValueError("learning_rate must be positive")
        for group in model.policy.optimizer.param_groups:
            group["lr"] = float(learning_rate)
    if target_kl is not None and not target_kl > 0:
        raise ValueError("target_kl must be positive")
    if anchor_coef < 0 or (anchor_coef > 0 and anchor_model is None):
        raise ValueError("anchor_coef > 0 needs an anchor_model")
    use_anchor = update_actor and anchor_coef > 0
    if use_anchor:
        anchor_model.policy.set_training_mode(False)
    critic_obs = None
    if critic is not None:
        if any(t.critic_obs is None for ep in episodes for t in ep):
            raise ValueError("critic needs critic_obs on every transition")
        critic_obs = torch.as_tensor(np.stack([
            np.asarray(t.critic_obs, dtype=np.float32) for ep in episodes for t in ep]))
        if critic_obs.shape[1] != critic.input_dim or not torch.isfinite(critic_obs).all():
            raise ValueError("critic_obs shape/finiteness mismatch")
        critic.fit_normalizer(critic_obs)
        with torch.no_grad():
            critic_values = critic(critic_obs).numpy()
        flat_values = iter(critic_values.tolist())
        episodes = [[replace(t, value=float(next(flat_values))) for t in ep] for ep in episodes]
    flat, advantages, returns = advantages_from_complete_episodes(
        episodes, gamma=gamma, gae_lambda=gae_lambda)
    obs = np.stack([np.asarray(t.observation, dtype=np.float32) for t in flat])
    act = np.stack([np.asarray(t.action, dtype=np.float32) for t in flat])
    if obs.shape[1:] != model.observation_space.shape or act.shape[1:] != model.action_space.shape:
        raise ValueError("Rollout observation/action shapes differ from policy spaces")
    if not np.isfinite(obs).all() or not np.isfinite(act).all():
        raise ValueError("Nonfinite observations/actions")
    device = model.device
    observations = torch.as_tensor(obs, device=device)
    actions = torch.as_tensor(act, device=device)
    old_log_probs = torch.as_tensor([t.log_prob for t in flat], dtype=torch.float32, device=device)
    advantages = torch.as_tensor(advantages, device=device)
    returns = torch.as_tensor(returns, device=device)
    if len(flat) > 1 and float(advantages.std(unbiased=False)) > 1e-8:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    model.policy.set_training_mode(True)
    losses = []
    kls, clip_fractions, anchor_kls, critic_losses = [], [], [], []
    # Without a privileged critic, critic warm-up still trains the SB3 value head.
    actor_active = critic is None or update_actor
    stopped_early = False
    epochs_done = 0
    for epoch in progress(
        range(epochs),
        epochs,
        "PPO update epochs",
    ):
        batches = torch.randperm(
            len(flat), device=device
        ).split(minibatch_size)

        epoch_kls = []
        for indices in progress(
            batches,
            len(batches),
            f"PPO update epoch {epoch + 1}/{epochs}",
        ):
            if critic is not None:
                critic_loss = torch.nn.functional.mse_loss(
                    critic(critic_obs[indices.cpu()]), returns[indices].cpu())
                critic.optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic.optimizer.step()
                critic_losses.append(float(critic_loss.detach()))
                if not actor_active:
                    continue
            values, log_probs, entropy = model.policy.evaluate_actions(
                observations[indices], actions[indices])
            values = values.flatten()
            log_ratio = log_probs - old_log_probs[indices]
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                approx_kl = float(((ratio - 1) - log_ratio).mean())
                epoch_kls.append(approx_kl)
                clip_fractions.append(float(((ratio - 1).abs() > clip_range).float().mean()))
            if (update_actor and target_kl is not None
                    and approx_kl > 1.5 * target_kl):
                stopped_early = True
                actor_active = False
                if critic is None:
                    break
                continue
            surrogate = ratio * advantages[indices]
            clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * advantages[indices]
            policy_loss = -torch.minimum(surrogate, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, returns[indices])
            entropy_loss = (-entropy.mean() if entropy is not None else log_probs.mean())
            if critic is not None:
                value_loss = value_loss.detach() * 0  # SB3 value head unused
            if update_actor:
                loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss
                if use_anchor:
                    obs_batch = observations[indices]
                    dist = model.policy.get_distribution(obs_batch).distribution
                    with torch.no_grad():
                        ref = anchor_model.policy.get_distribution(obs_batch).distribution
                    anchor_kl = torch.distributions.kl_divergence(dist, ref).sum(-1).mean()
                    anchor_kls.append(float(anchor_kl.detach()))
                    loss = loss + anchor_coef * anchor_kl
            else:
                loss = value_coef * value_loss
            model.policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_grad_norm)
            model.policy.optimizer.step()
            losses.append(float(loss.detach().cpu()))
        kls.extend(epoch_kls)
        if actor_active or critic is None:
            epochs_done = epoch + 1
        if stopped_early and critic is None:
            break
    model.policy.set_training_mode(False)
    return {"samples": len(flat), "updates": len(losses),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "actor_updated": bool(update_actor), "epochs_done": epochs_done,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else None,
            "stopped_early": stopped_early,
            "anchor_kl": float(np.mean(anchor_kls)) if anchor_kls else None}


def update_two_policies(high_model, low_model, high_episodes, low_episodes, **kwargs):
    """Update high and low independently. Both must contain new complete rollouts."""
    if not high_episodes or not low_episodes:
        raise ValueError("Both high and low trajectories are required")
    return {"high": ppo_update(high_model, high_episodes, **kwargs),
            "low": ppo_update(low_model, low_episodes, **kwargs)}
