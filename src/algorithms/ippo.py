"""Independent PPO baseline with optional parameter sharing per-kind.

Each agent has its own actor and critic; gradients do not flow between
agents. Optionally we share parameters across agents of the same type
(retailer, warehouse, factory) which is a common trick to stabilize learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn, optim

from .buffer import RolloutBuffer
from .networks import CategoricalActor, Critic


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    epochs: int = 4
    minibatch_size: int = 64
    entropy_coef: float = 0.01
    entropy_decay: float = 1.0  # multiplier per update
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_len: int = 256
    share_per_kind: bool = True
    target_kl: float = 0.05  # early-stop threshold per agent
    seed: int = 0


class IPPO:
    """Independent PPO across all agents."""

    def __init__(
        self,
        env,
        config: Optional[PPOConfig] = None,
        device: str = "cpu",
    ) -> None:
        self.env = env
        self.cfg = config or PPOConfig()
        self.device = device
        torch.manual_seed(self.cfg.seed)

        # Build per-agent (or per-kind) actors and critics.
        self.actors: Dict[str, CategoricalActor] = {}
        self.critics: Dict[str, Critic] = {}
        self.optimizers: Dict[str, optim.Optimizer] = {}

        # if share_per_kind we instantiate one network per kind
        kinds_seen: Dict[str, str] = {}  # kind -> representative agent name
        for agent in env.possible_agents:
            kind = env.nodes[agent].kind
            obs_dim = env.observation_space(agent).shape[0]
            n_actions = env.action_space(agent).n
            if self.cfg.share_per_kind and kind in kinds_seen:
                rep = kinds_seen[kind]
                self.actors[agent] = self.actors[rep]
                self.critics[agent] = self.critics[rep]
                self.optimizers[agent] = self.optimizers[rep]
            else:
                actor = CategoricalActor(obs_dim, n_actions).to(device)
                critic = Critic(obs_dim).to(device)
                opt = optim.Adam(
                    list(actor.parameters()) + list(critic.parameters()),
                    lr=self.cfg.lr,
                )
                self.actors[agent] = actor
                self.critics[agent] = critic
                self.optimizers[agent] = opt
                kinds_seen[kind] = agent

        # Per-agent rollout buffers.
        self.buffers: Dict[str, RolloutBuffer] = {a: RolloutBuffer() for a in env.possible_agents}

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        self._last_logp: Dict[str, float] = {}
        self._last_value: Dict[str, float] = {}
        for a, o in obs.items():
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            dist = self.actors[a](ot)
            value = self.critics[a](ot)
            action = dist.sample()
            self._last_logp[a] = float(dist.log_prob(action).item())
            self._last_value[a] = float(value.item())
            actions[a] = int(action.item())
        return actions

    def store(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, int],
        rewards: Dict[str, float],
        dones: Dict[str, bool],
    ) -> None:
        for a in obs:
            self.buffers[a].add(
                obs[a],
                actions[a],
                self._last_logp[a],
                rewards[a],
                self._last_value[a],
                dones.get(a, False),
            )

    @torch.no_grad()
    def finish_rollout(self, last_obs: Dict[str, np.ndarray]) -> None:
        for a, o in last_obs.items():
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_v = float(self.critics[a](ot).item())
            self.buffers[a].compute_gae(last_v, self.cfg.gamma, self.cfg.gae_lambda)

    def update(self) -> Dict[str, float]:
        """One PPO update across all agents (or all unique kinds when shared)."""
        stats: Dict[str, float] = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        n_updated = 0
        seen_modules = set()
        for a in self.env.possible_agents:
            actor = self.actors[a]
            if id(actor) in seen_modules:
                continue
            seen_modules.add(id(actor))
            buf = self.buffers[a]
            if len(buf) == 0:
                continue
            data = buf.as_tensors(self.device)
            adv = data["advantages"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(self.cfg.epochs):
                idx = torch.randperm(len(buf))
                stop_epoch = False
                for s in range(0, len(buf), self.cfg.minibatch_size):
                    b = idx[s : s + self.cfg.minibatch_size]
                    obs_b = data["obs"][b]
                    act_b = data["actions"][b]
                    old_logp_b = data["logp"][b]
                    adv_b = adv[b]
                    ret_b = data["returns"][b]

                    dist = actor(obs_b)
                    new_logp = dist.log_prob(act_b)
                    ratio = torch.exp(new_logp - old_logp_b)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(
                        ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps
                    ) * adv_b
                    pi_loss = -torch.min(surr1, surr2).mean()
                    value = self.critics[a](obs_b)
                    v_loss = 0.5 * (ret_b - value).pow(2).mean()
                    ent = dist.entropy().mean()

                    loss = (
                        pi_loss
                        + self.cfg.value_coef * v_loss
                        - self.cfg.entropy_coef * ent
                    )

                    self.optimizers[a].zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(actor.parameters()) + list(self.critics[a].parameters()),
                        self.cfg.max_grad_norm,
                    )
                    self.optimizers[a].step()

                    stats["pi_loss"] += float(pi_loss.item())
                    stats["v_loss"] += float(v_loss.item())
                    stats["entropy"] += float(ent.item())
                    with torch.no_grad():
                        kl = (old_logp_b - new_logp).mean().item()
                    stats["kl"] += float(kl)
                    n_updated += 1
                    if kl > 1.5 * self.cfg.target_kl:
                        stop_epoch = True
                        break
                if stop_epoch:
                    break
            self.cfg.entropy_coef *= self.cfg.entropy_decay
            buf.clear()
        if n_updated > 0:
            for k in stats:
                stats[k] /= n_updated
        return stats

    def state_dict(self) -> Dict[str, Any]:
        seen = set()
        out: Dict[str, Any] = {"actors": {}, "critics": {}}
        for a in self.env.possible_agents:
            if id(self.actors[a]) in seen:
                continue
            seen.add(id(self.actors[a]))
            out["actors"][a] = self.actors[a].state_dict()
            out["critics"][a] = self.critics[a].state_dict()
        return out

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        for a, w in sd.get("actors", {}).items():
            self.actors[a].load_state_dict(w)
        for a, w in sd.get("critics", {}).items():
            self.critics[a].load_state_dict(w)
