"""Simple on-policy rollout buffer for PPO-style algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch


@dataclass
class RolloutBuffer:
    obs: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    advantages: np.ndarray = field(default_factory=lambda: np.zeros(0))
    returns: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # MAPPO uses centralized critic; we also store the joint observation when relevant.
    cent_obs: List[np.ndarray] = field(default_factory=list)

    def add(self, obs, action, logp, reward, value, done, cent_obs=None):
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(int(action))
        self.logp.append(float(logp))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))
        if cent_obs is not None:
            self.cent_obs.append(np.asarray(cent_obs, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.obs)

    def compute_gae(self, last_value: float, gamma: float = 0.99, lam: float = 0.95) -> None:
        T = len(self.rewards)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        # NB: at t == T-1 we use the bootstrapped last_value. If dones[t] is True
        # the (1-done) mask zeroes the contribution which is correct for terminal
        # transitions. Truncation is treated as non-terminal (done=False) so we
        # bootstrap, matching standard PPO.
        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * (1.0 - self.dones[t]) - self.values[t]
            gae = delta + gamma * lam * (1.0 - self.dones[t]) * gae
            adv[t] = gae
        self.advantages = adv
        self.returns = adv + np.asarray(self.values, dtype=np.float32)

    def as_tensors(self, device: str = "cpu") -> Dict[str, torch.Tensor]:
        return {
            "obs": torch.as_tensor(np.stack(self.obs), device=device),
            "actions": torch.as_tensor(np.asarray(self.actions), device=device),
            "logp": torch.as_tensor(np.asarray(self.logp, dtype=np.float32), device=device),
            "advantages": torch.as_tensor(self.advantages, device=device),
            "returns": torch.as_tensor(self.returns, device=device),
        }

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.logp.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.cent_obs.clear()
        self.advantages = np.zeros(0)
        self.returns = np.zeros(0)
