"""Modular Skill Architecture: Frozen Base PPO Policy + Low-Rank Residual Adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class LoRABlock(nn.Module):
    """Low-rank residual weight perturbation delta_W = (alpha / rank) * (A @ B)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 16.0,
        with_bias_delta: bool = False,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.08)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.bias_delta = (
            nn.Parameter(torch.zeros(out_features)) if with_bias_delta else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x @ self.lora_A) @ self.lora_B * self.scale
        if self.bias_delta is not None:
            out = out + self.bias_delta
        return out


class AdapterModule(nn.Module):
    """Lightweight low-rank + residual adapter (<25 KB) injected into BaseSkillPolicy."""

    def __init__(
        self,
        obs_dim: int = 60,
        hidden_dim: int = 128,
        act_dim: int = 10,
        rank: int = 1,
        alpha: float = 8.0,
        res_dim: int = 18,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.act_dim = act_dim
        self.rank = rank
        self.alpha = alpha
        self.res_dim = res_dim

        # Low-rank weight perturbations on frozen base layers
        self.fc1_lora = LoRABlock(obs_dim, hidden_dim, rank=rank, alpha=alpha)
        self.fc2_lora = LoRABlock(hidden_dim, hidden_dim, rank=rank, alpha=alpha)
        self.head_lora = LoRABlock(
            hidden_dim, act_dim, rank=rank, alpha=alpha, with_bias_delta=False
        )
        # Direct bottleneck residual pathway reading normalized obs (unblocked by frozen tanh)
        self.res_in = nn.Linear(obs_dim, res_dim)
        self.res_out = nn.Linear(res_dim, act_dim)
        nn.init.orthogonal_(self.res_in.weight, gain=np.sqrt(2.0))
        nn.init.constant_(self.res_in.bias, 0.0)
        nn.init.constant_(self.res_out.weight, 0.0)
        nn.init.constant_(self.res_out.bias, 0.0)

        self.logstd_delta = nn.Parameter(torch.zeros(act_dim))

    def residual_action(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self.res_out(torch.tanh(self.res_in(norm_obs)))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def payload_kb(self) -> float:
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return total_bytes / 1024.0


class CriticAdapter(nn.Module):
    """Temporary low-rank + residual critic adapter used during on-site PPO adaptation."""

    def __init__(
        self,
        obs_dim: int = 60,
        hidden_dim: int = 128,
        rank: int = 1,
        alpha: float = 8.0,
        res_dim: int = 18,
    ) -> None:
        super().__init__()
        self.fc1_lora = LoRABlock(obs_dim, hidden_dim, rank=rank, alpha=alpha)
        self.fc2_lora = LoRABlock(hidden_dim, hidden_dim, rank=rank, alpha=alpha)
        self.head_lora = LoRABlock(hidden_dim, 1, rank=rank, alpha=alpha, with_bias_delta=True)
        self.res_in = nn.Linear(obs_dim, res_dim)
        self.res_out = nn.Linear(res_dim, 1)
        nn.init.constant_(self.res_out.weight, 0.0)
        nn.init.constant_(self.res_out.bias, 0.0)

    def residual_value(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self.res_out(torch.tanh(self.res_in(norm_obs)))


class BaseSkillPolicy(nn.Module):
    """Actor-Critic MLP trained via PPO on nominal physics, then frozen for fleet deployment."""

    def __init__(
        self,
        obs_dim: int = 60,
        act_dim: int = 10,
        hidden_dim: int = 128,
        init_logstd: float = -0.6,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        # Running observation normalization buffers (frozen alongside base weights)
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_var", torch.ones(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_count", torch.tensor(1e-4, dtype=torch.float32))
        # Nominal anchor states for functional regularization against catastrophic forgetting
        self.register_buffer("anchor_obs", torch.zeros(256, obs_dim, dtype=torch.float32))
        self.register_buffer("has_anchor", torch.tensor(False, dtype=torch.bool))

        self.actor_fc1 = nn.Linear(obs_dim, hidden_dim)
        self.actor_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor_head = nn.Linear(hidden_dim, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), init_logstd))

        self.critic_fc1 = nn.Linear(obs_dim, hidden_dim)
        self.critic_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

        _ortho_init(self.actor_fc1, np.sqrt(2.0))
        _ortho_init(self.actor_fc2, np.sqrt(2.0))
        _ortho_init(self.actor_head, 0.01)
        _ortho_init(self.critic_fc1, np.sqrt(2.0))
        _ortho_init(self.critic_fc2, np.sqrt(2.0))
        _ortho_init(self.critic_head, 1.0)

    def update_obs_norm(self, obs_batch: torch.Tensor) -> None:
        """Update running mean and variance from an unnormalized observation batch."""
        if obs_batch.ndim == 1:
            obs_batch = obs_batch.unsqueeze(0)
        batch_mean = obs_batch.mean(dim=0)
        batch_var = obs_batch.var(dim=0, unbiased=False)
        batch_count = float(obs_batch.shape[0])

        delta = batch_mean - self.obs_mean
        tot_count = self.obs_count + batch_count
        new_mean = self.obs_mean + delta * (batch_count / tot_count)
        m_a = self.obs_var * self.obs_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.obs_count * batch_count / tot_count
        self.obs_mean.copy_(new_mean)
        self.obs_var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.obs_count.copy_(tot_count)

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        # Floor variance at 0.0025 (std >= 0.05) so 4cm height shifts and obstacle offsets
        # have O(1) normalized magnitude without saturating to +/-10.
        return torch.clamp((obs - self.obs_mean) / torch.sqrt(torch.clamp(self.obs_var, min=0.0025)), -10.0, 10.0)

    def freeze(self) -> None:
        """Strictly freeze all BaseSkillPolicy parameters."""
        for p in self.parameters():
            p.requires_grad = False

    def forward_actor(
        self, obs: torch.Tensor, adapter: AdapterModule | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.normalize_obs(obs)

        h1 = self.actor_fc1(x)
        if adapter is not None:
            h1 = h1 + adapter.fc1_lora(x)
        h1 = torch.tanh(h1)

        h2 = self.actor_fc2(h1)
        if adapter is not None:
            h2 = h2 + adapter.fc2_lora(h1)
        h2 = torch.tanh(h2)

        raw_mean = self.actor_head(h2)
        base_mean = torch.tanh(raw_mean)
        if adapter is not None:
            mean = torch.clamp(
                base_mean + adapter.head_lora(h2) + adapter.residual_action(x),
                -1.0,
                1.0,
            )
        else:
            mean = base_mean

        logstd = self.actor_logstd
        if adapter is not None:
            logstd = logstd + adapter.logstd_delta
        std = torch.exp(torch.clamp(logstd, -2.5, 0.5))
        return mean, std

    def forward_critic(
        self, obs: torch.Tensor, critic_adapter: CriticAdapter | None = None
    ) -> torch.Tensor:
        x = self.normalize_obs(obs)

        h1 = self.critic_fc1(x)
        if critic_adapter is not None:
            h1 = h1 + critic_adapter.fc1_lora(x)
        h1 = torch.tanh(h1)

        h2 = self.critic_fc2(h1)
        if critic_adapter is not None:
            h2 = h2 + critic_adapter.fc2_lora(h1)
        h2 = torch.tanh(h2)

        val = self.critic_head(h2)
        if critic_adapter is not None:
            val = val + critic_adapter.head_lora(h2) + critic_adapter.residual_value(x)
        return val.squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        adapter: AdapterModule | None = None,
        deterministic: bool = True,
        device: torch.device | None = None,
    ) -> np.ndarray:
        dev = device or self.actor_fc1.weight.device
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
        mean, std = self.forward_actor(obs_t, adapter=adapter)
        if deterministic:
            action = mean
        else:
            action = Normal(mean, std).sample()
        return torch.clamp(action, -1.0, 1.0).squeeze(0).cpu().numpy()

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        adapter: AdapterModule | None = None,
        critic_adapter: CriticAdapter | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.forward_actor(obs, adapter=adapter)
        dist = Normal(mean, std)
        logprob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.forward_critic(obs, critic_adapter=critic_adapter)
        return logprob, entropy, value


def save_adapter(
    path: str | Path,
    adapters: AdapterModule | dict[str, AdapterModule],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize only AdapterModule weights and physics metadata (<25 KB)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(adapters, AdapterModule):
        payload: dict[str, Any] = {
            "format": "skillos_adapter_v1",
            "adapters": {"default": adapters.state_dict()},
            "config": {
                "obs_dim": adapters.obs_dim,
                "hidden_dim": adapters.hidden_dim,
                "act_dim": adapters.act_dim,
                "rank": adapters.rank,
                "alpha": adapters.alpha,
                "res_dim": adapters.res_dim,
            },
            "metadata": metadata or {},
        }
    else:
        first = next(iter(adapters.values()))
        payload = {
            "format": "skillos_adapter_v1",
            "adapters": {k: v.state_dict() for k, v in adapters.items()},
            "config": {
                "obs_dim": first.obs_dim,
                "hidden_dim": first.hidden_dim,
                "act_dim": first.act_dim,
                "rank": first.rank,
                "alpha": first.alpha,
                "res_dim": first.res_dim,
            },
            "metadata": metadata or {},
        }
    torch.save(payload, out_path)
    return out_path


def load_adapter(
    path: str | Path,
    skill_name: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[AdapterModule, dict[str, Any]]:
    """Load an AdapterModule state dict and its physics metadata from disk."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    adapter = AdapterModule(
        obs_dim=cfg["obs_dim"],
        hidden_dim=cfg["hidden_dim"],
        act_dim=cfg["act_dim"],
        rank=cfg["rank"],
        alpha=cfg["alpha"],
        res_dim=cfg.get("res_dim", 18),
    ).to(device)
    adapters_dict = ckpt["adapters"]
    key = skill_name if (skill_name and skill_name in adapters_dict) else next(iter(adapters_dict))
    adapter.load_state_dict(adapters_dict[key])
    return adapter, ckpt.get("metadata", {})


@dataclass
class PPOConfig:
    total_steps: int = 150_000
    rollout_steps: int = 2048
    minibatch_size: int = 256
    update_epochs: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    eval_every_updates: int = 5
    target_success_rate: float = 0.85
    anchor_coef: float = 0.02


class PPOTrainer:
    """PPO trainer supporting both full BaseSkillPolicy pretraining and frozen-base AdapterModule tuning."""

    def __init__(
        self,
        policy: BaseSkillPolicy,
        config: PPOConfig,
        device: torch.device,
        adapter: AdapterModule | None = None,
        critic_adapter: CriticAdapter | None = None,
    ) -> None:
        self.policy = policy.to(device)
        self.adapter = adapter.to(device) if adapter is not None else None
        self.critic_adapter = critic_adapter.to(device) if critic_adapter is not None else None
        self.config = config
        self.device = device

        if self.adapter is not None:
            # Strict freeze enforcement on BaseSkillPolicy
            self.policy.freeze()
            assert not any(p.requires_grad for p in self.policy.parameters()), (
                "BaseSkillPolicy parameters must have requires_grad=False during adaptation!"
            )
            params = list(self.adapter.parameters())
            if self.critic_adapter is not None:
                params += list(self.critic_adapter.parameters())
            self.update_obs_norm = False
        else:
            params = list(self.policy.parameters())
            self.update_obs_norm = True

        self.optimizer = torch.optim.Adam(params, lr=config.lr, eps=1e-5)

    def train(
        self,
        env: Any,
        seed: int = 0,
        eval_env: Any | None = None,
        eval_episodes: int = 20,
        verbose: bool = True,
    ) -> dict[str, Any]:
        cfg = self.config
        num_updates = max(1, cfg.total_steps // cfg.rollout_steps)
        obs, _ = env.reset(seed=seed)

        history: list[dict[str, float]] = []
        episode_rewards: list[float] = []
        episode_successes: list[float] = []
        best_eval_score = (-1.0, -1e9)
        best_eval_sr = -1.0
        best_state: dict[str, Any] | None = None
        convergence_step: int | None = None
        consecutive_above_target = 0
        total_env_steps = 0
        nominal_obs_pool: list[np.ndarray] = []

        anchor_obs_t = None
        anchor_base_mean = None
        if self.adapter is not None and bool(self.policy.has_anchor.item()):
            anchor_obs_t = self.policy.anchor_obs.to(self.device)
            with torch.no_grad():
                anchor_base_mean, _ = self.policy.forward_actor(anchor_obs_t, adapter=None)

        for update in range(1, num_updates + 1):
            frac = 1.0 - 0.75 * ((update - 1) / max(1, num_updates - 1))
            for pg in self.optimizer.param_groups:
                pg["lr"] = cfg.lr * frac
            obs_buf = np.zeros((cfg.rollout_steps, self.policy.obs_dim), dtype=np.float32)
            act_buf = np.zeros((cfg.rollout_steps, self.policy.act_dim), dtype=np.float32)
            logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
            rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
            done_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
            val_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)

            ep_rew = 0.0
            for t in range(cfg.rollout_steps):
                obs_buf[t] = obs
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                if self.update_obs_norm:
                    self.policy.update_obs_norm(obs_t)

                with torch.no_grad():
                    mean, std = self.policy.forward_actor(obs_t, adapter=self.adapter)
                    dist = Normal(mean, std)
                    action_t = dist.sample()
                    logp_t = dist.log_prob(action_t).sum(dim=-1)
                    val_t = self.policy.forward_critic(obs_t, critic_adapter=self.critic_adapter)

                action_np = torch.clamp(action_t, -1.0, 1.0).squeeze(0).cpu().numpy()
                act_buf[t] = action_t.squeeze(0).cpu().numpy()
                logp_buf[t] = float(logp_t.item())
                val_buf[t] = float(val_t.item())

                next_obs, reward, terminated, truncated, info = env.step(action_np)
                done = bool(terminated or truncated)
                rew_buf[t] = float(reward)
                done_buf[t] = 1.0 if done else 0.0
                ep_rew += float(reward)
                total_env_steps += 1

                if done:
                    episode_rewards.append(ep_rew)
                    episode_successes.append(1.0 if info.get("success", False) else 0.0)
                    ep_rew = 0.0
                    obs, _ = env.reset()
                else:
                    obs = next_obs

            with torch.no_grad():
                last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                last_val = float(
                    self.policy.forward_critic(last_obs_t, critic_adapter=self.critic_adapter).item()
                )

            # Generalized Advantage Estimation (GAE)
            adv_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(cfg.rollout_steps)):
                next_nonterminal = 1.0 - done_buf[t]
                next_val = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * next_val * next_nonterminal - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

            b_obs = torch.as_tensor(obs_buf, dtype=torch.float32, device=self.device)
            b_act = torch.as_tensor(act_buf, dtype=torch.float32, device=self.device)
            b_logp = torch.as_tensor(logp_buf, dtype=torch.float32, device=self.device)
            b_adv = torch.as_tensor(adv_buf, dtype=torch.float32, device=self.device)
            b_ret = torch.as_tensor(ret_buf, dtype=torch.float32, device=self.device)

            indices = np.arange(cfg.rollout_steps)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(indices)
                for start in range(0, cfg.rollout_steps, cfg.minibatch_size):
                    mb_idx = indices[start : start + cfg.minibatch_size]
                    mb_obs = b_obs[mb_idx]
                    mb_act = b_act[mb_idx]
                    mb_old_logp = b_logp[mb_idx]
                    mb_adv = b_adv[mb_idx]
                    mb_ret = b_ret[mb_idx]

                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    new_logp, entropy, new_val = self.policy.evaluate_actions(
                        mb_obs,
                        mb_act,
                        adapter=self.adapter,
                        critic_adapter=self.critic_adapter,
                    )
                    ratio = torch.exp(new_logp - mb_old_logp)
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    vf_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                    if anchor_obs_t is not None and anchor_base_mean is not None and cfg.anchor_coef > 0.0:
                        adapted_anchor_mean, _ = self.policy.forward_actor(anchor_obs_t, adapter=self.adapter)
                        anchor_loss = ((adapted_anchor_mean - anchor_base_mean) ** 2).mean()
                        loss = loss + cfg.anchor_coef * anchor_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    params_to_clip = (
                        list(self.adapter.parameters())
                        + (list(self.critic_adapter.parameters()) if self.critic_adapter else [])
                        if self.adapter is not None
                        else list(self.policy.parameters())
                    )
                    nn.utils.clip_grad_norm_(params_to_clip, cfg.max_grad_norm)
                    self.optimizer.step()

            recent_rew = float(np.mean(episode_rewards[-20:])) if episode_rewards else 0.0
            recent_sr = float(np.mean(episode_successes[-20:])) if episode_successes else 0.0
            if self.adapter is None:
                nominal_obs_pool.append(obs_buf[::8].copy())
            entry = {
                "update": float(update),
                "steps": float(total_env_steps),
                "train_reward": recent_rew,
                "train_success": recent_sr,
            }

            if eval_env is not None and (update % cfg.eval_every_updates == 0 or update == num_updates):
                eval_metrics = evaluate_policy(
                    env=eval_env,
                    policy=self.policy,
                    adapter=self.adapter,
                    n_episodes=eval_episodes,
                    seed=seed + 10_000,
                    device=self.device,
                )
                entry["eval_success"] = eval_metrics["success_rate"]
                entry["eval_reward"] = eval_metrics["mean_reward"]

                score = (eval_metrics["success_rate"], eval_metrics["mean_reward"])
                if score >= best_eval_score:
                    best_eval_score = score
                    best_eval_sr = eval_metrics["success_rate"]
                    target_mod = self.adapter if self.adapter is not None else self.policy
                    best_state = {k: v.detach().cpu().clone() for k, v in target_mod.state_dict().items()}

                if convergence_step is None and eval_metrics["success_rate"] >= cfg.target_success_rate:
                    convergence_step = total_env_steps

                if eval_metrics["success_rate"] >= max(cfg.target_success_rate, 0.90):
                    consecutive_above_target += 1
                else:
                    consecutive_above_target = 0

                if verbose:
                    print(
                        f"  [PPO upd {update:3d}/{num_updates} | steps={total_env_steps:6d}] "
                        f"train_rew={recent_rew:6.2f} train_sr={recent_sr*100:5.1f}% | "
                        f"eval_sr={eval_metrics['success_rate']*100:5.1f}% eval_rew={eval_metrics['mean_reward']:6.2f}"
                    )

                if (
                    self.adapter is None
                    and consecutive_above_target >= 2
                    and total_env_steps >= min(cfg.total_steps, 60_000)
                ):
                    history.append(entry)
                    break
            elif verbose and update % 5 == 0:
                print(
                    f"  [PPO upd {update:3d}/{num_updates} | steps={total_env_steps:6d}] "
                    f"train_rew={recent_rew:6.2f} train_sr={recent_sr*100:5.1f}%"
                )

            history.append(entry)

        if best_state is not None:
            target_mod = self.adapter if self.adapter is not None else self.policy
            target_mod.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        if self.adapter is None and nominal_obs_pool:
            all_nom = np.concatenate(nominal_obs_pool, axis=0)
            if len(all_nom) >= 256:
                idx = np.linspace(len(all_nom) // 2, len(all_nom) - 1, 256, dtype=int)
                anchor_np = all_nom[idx]
            else:
                rep = int(np.ceil(256 / len(all_nom)))
                anchor_np = np.tile(all_nom, (rep, 1))[:256]
            self.policy.anchor_obs.copy_(torch.as_tensor(anchor_np, dtype=torch.float32, device=self.device))
            self.policy.has_anchor.fill_(True)

        return {
            "total_steps": total_env_steps,
            "best_eval_success_rate": best_eval_sr,
            "convergence_steps": convergence_step or total_env_steps,
            "history": history,
            "episode_rewards": episode_rewards,
            "episode_successes": episode_successes,
        }


def evaluate_policy(
    env: Any,
    policy: BaseSkillPolicy,
    adapter: AdapterModule | None = None,
    n_episodes: int = 100,
    seed: int = 1000,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run deterministic policy evaluation over n_episodes randomized trials."""
    dev = device or policy.actor_fc1.weight.device
    policy.eval()
    if adapter is not None:
        adapter.eval()

    successes: list[float] = []
    pos_errors: list[float] = []
    rewards: list[float] = []
    spills: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_rew = 0.0
        last_info: dict[str, Any] = {}
        while True:
            action = policy.act(obs, adapter=adapter, deterministic=True, device=dev)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_rew += float(reward)
            last_info = info
            if terminated or truncated:
                break

        successes.append(1.0 if last_info.get("success", False) else 0.0)
        pos_errors.append(float(last_info.get("pos_error_m", 0.0)))
        rewards.append(ep_rew)
        spills.append(1.0 if last_info.get("tipped_or_spilled", False) else 0.0)

    return {
        "episodes": int(n_episodes),
        "success_rate": float(np.mean(successes)),
        "mean_pos_error_m": float(np.mean(pos_errors)),
        "std_pos_error_m": float(np.std(pos_errors)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "tip_spill_rate": float(np.mean(spills)),
    }
