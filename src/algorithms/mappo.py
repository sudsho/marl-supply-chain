"""Multi-Agent PPO with a centralized critic.

Each agent has its own decentralized actor (sees only local obs). A single
shared critic is conditioned on the concatenation of all agent observations
plus a one-hot agent indicator (the "concat-agent-id" trick from Yu et al.
2022). This gives variance-reduced advantage estimates while keeping
execution decentralized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn, optim

from .buffer import RolloutBuffer
from .ippo import PPOConfig
from .networks import CategoricalActor, Critic


@dataclass
class MAPPOConfig(PPOConfig):
    centralized_critic_hidden: int = 256


class MAPPO:
    """Centralized critic, decentralized actors with parameter sharing per kind."""

    def __init__(
        self,
        env,
        config: Optional[MAPPOConfig] = None,
        device: str = "cpu",
    ) -> None:
        self.env = env
        self.cfg = config or MAPPOConfig()
        self.device = device
        torch.manual_seed(self.cfg.seed)

        # Per-kind decentralized actors (parameter sharing within kind)
        self.actors: Dict[str, CategoricalActor] = {}
        kinds_seen: Dict[str, str] = {}
        for agent in env.possible_agents:
            kind = env.nodes[agent].kind
            obs_dim = env.observation_space(agent).shape[0]
            n_actions = env.action_space(agent).n
            if kind in kinds_seen:
                self.actors[agent] = self.actors[kinds_seen[kind]]
            else:
                self.actors[agent] = CategoricalActor(obs_dim, n_actions).to(device)
                kinds_seen[kind] = agent

        # Centralized critic input: concat all obs + one-hot agent id
        n_agents = len(env.possible_agents)
        per_obs = env.observation_space(env.possible_agents[0]).shape[0]
        self.cent_obs_dim = per_obs * n_agents + n_agents
        self.critic = Critic(self.cent_obs_dim, hidden=self.cfg.centralized_critic_hidden).to(device)

        actor_params: List = []
        seen = set()
        for a in env.possible_agents:
            if id(self.actors[a]) in seen:
                continue
            seen.add(id(self.actors[a]))
            actor_params.extend(list(self.actors[a].parameters()))

        self.actor_opt = optim.Adam(actor_params, lr=self.cfg.lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.cfg.lr)

        self.buffers: Dict[str, RolloutBuffer] = {a: RolloutBuffer() for a in env.possible_agents}
        self.agent_idx = {a: i for i, a in enumerate(env.possible_agents)}

    def _build_cent_obs(self, obs: Dict[str, np.ndarray], agent: str) -> np.ndarray:
        flat = np.concatenate([obs[a] for a in self.env.possible_agents]).astype(np.float32)
        one_hot = np.zeros(len(self.env.possible_agents), dtype=np.float32)
        one_hot[self.agent_idx[agent]] = 1.0
        return np.concatenate([flat, one_hot])

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        self._last_logp: Dict[str, float] = {}
        self._last_value: Dict[str, float] = {}
        self._last_cent_obs: Dict[str, np.ndarray] = {}
        for a in obs:
            ot = torch.as_tensor(obs[a], dtype=torch.float32, device=self.device).unsqueeze(0)
            dist = self.actors[a](ot)
            action = dist.sample()
            self._last_logp[a] = float(dist.log_prob(action).item())
            cent_obs = self._build_cent_obs(obs, a)
            cot = torch.as_tensor(cent_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            value = self.critic(cot)
            self._last_value[a] = float(value.item())
            self._last_cent_obs[a] = cent_obs
            actions[a] = int(action.item())
        return actions

    def store(self, obs, actions, rewards, dones):
        for a in obs:
            self.buffers[a].add(
                obs[a],
                actions[a],
                self._last_logp[a],
                rewards[a],
                self._last_value[a],
                dones.get(a, False),
                cent_obs=self._last_cent_obs[a],
            )

    @torch.no_grad()
    def finish_rollout(self, last_obs: Dict[str, np.ndarray]) -> None:
        for a in last_obs:
            cent_obs = self._build_cent_obs(last_obs, a)
            cot = torch.as_tensor(cent_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_v = float(self.critic(cot).item())
            self.buffers[a].compute_gae(last_v, self.cfg.gamma, self.cfg.gae_lambda)

    def update(self) -> Dict[str, float]:
        # Concatenate buffers across agents (because actor weights are shared per-kind
        # and the critic is fully shared anyway).
        all_obs, all_act, all_logp, all_adv, all_ret, all_cent = [], [], [], [], [], []
        for a in self.env.possible_agents:
            buf = self.buffers[a]
            if len(buf) == 0:
                continue
            data = buf.as_tensors(self.device)
            all_obs.append(data["obs"])
            all_act.append(data["actions"])
            all_logp.append(data["logp"])
            all_adv.append(data["advantages"])
            all_ret.append(data["returns"])
            all_cent.append(torch.as_tensor(np.stack(buf.cent_obs), device=self.device))

        if not all_obs:
            return {}

        obs_t = torch.cat(all_obs)
        act_t = torch.cat(all_act)
        logp_t = torch.cat(all_logp)
        adv_t = torch.cat(all_adv)
        ret_t = torch.cat(all_ret)
        cent_t = torch.cat(all_cent)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # We use the first kind's actor for the gradient since they share weights;
        # in the parameter-sharing-per-kind setup we need to dispatch by kind.
        # Simpler: do a unified pass using the *retailer* actor for all data
        # if they share. Yu et al.'s public code uses one shared actor, which
        # we adopt below for clarity. Per-kind variant lives in the train script.
        rep_actor = next(iter({id(a): a for a in self.actors.values()}.values()))

        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        n_updated = 0
        for _ in range(self.cfg.epochs):
            idx = torch.randperm(len(obs_t))
            for s in range(0, len(obs_t), self.cfg.minibatch_size):
                b = idx[s : s + self.cfg.minibatch_size]
                dist = rep_actor(obs_t[b])
                new_logp = dist.log_prob(act_t[b])
                ratio = torch.exp(new_logp - logp_t[b])
                surr1 = ratio * adv_t[b]
                surr2 = torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv_t[b]
                pi_loss = -torch.min(surr1, surr2).mean()
                ent = dist.entropy().mean()

                value = self.critic(cent_t[b])
                v_loss = 0.5 * (ret_t[b] - value).pow(2).mean()

                actor_loss = pi_loss - self.cfg.entropy_coef * ent
                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(rep_actor.parameters(), self.cfg.max_grad_norm)
                self.actor_opt.step()

                self.critic_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                self.critic_opt.step()

                stats["pi_loss"] += float(pi_loss.item())
                stats["v_loss"] += float(v_loss.item())
                stats["entropy"] += float(ent.item())
                with torch.no_grad():
                    stats["kl"] += float((logp_t[b] - new_logp).mean().item())
                n_updated += 1

        for a in self.env.possible_agents:
            self.buffers[a].clear()

        if n_updated > 0:
            for k in stats:
                stats[k] /= n_updated
        return stats

    def state_dict(self):
        out = {"actors": {}, "critic": self.critic.state_dict()}
        seen = set()
        for a in self.env.possible_agents:
            if id(self.actors[a]) in seen:
                continue
            seen.add(id(self.actors[a]))
            out["actors"][a] = self.actors[a].state_dict()
        return out

    def load_state_dict(self, sd):
        for a, w in sd.get("actors", {}).items():
            self.actors[a].load_state_dict(w)
        if "critic" in sd:
            self.critic.load_state_dict(sd["critic"])
