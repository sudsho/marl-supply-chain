"""Shared network blocks used across IPPO / MAPPO / QMIX."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def mlp(
    sizes: Sequence[int],
    activation: type = nn.Tanh,
    output_activation: type = nn.Identity,
) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(act())
    return nn.Sequential(*layers)


class CategoricalActor(nn.Module):
    """Discrete action policy."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, n_actions])

    def forward(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.net(obs)
        return torch.distributions.Categorical(logits=logits)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, 1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)
