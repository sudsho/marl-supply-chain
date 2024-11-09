"""Baseline (non-learned) ordering policies for benchmark.

Each policy maps an env observation dict back to a discrete action per agent.
Useful as a sanity floor when the MARL run barely learns and as a comparison
target in evaluation.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _qty_to_action(qty: float, max_order: float, n_bins: int) -> int:
    """Map a desired continuous quantity to the nearest discrete action bin."""
    qty = float(np.clip(qty, 0.0, max_order))
    return int(round(qty / max(max_order, 1e-9) * (n_bins - 1)))


class BasePolicy:
    """Hold a reference to the env so we can read NodeSpec metadata."""

    def __init__(self, env) -> None:
        self.env = env

    def reset(self) -> None:
        pass

    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        raise NotImplementedError


class FixedOrderPolicy(BasePolicy):
    """Order a constant fraction of `max_order` every step."""

    def __init__(self, env, fraction: float = 0.5) -> None:
        super().__init__(env)
        self.fraction = float(fraction)

    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for agent in self.env.agents:
            n = self.env.nodes[agent]
            qty = self.fraction * n.max_order
            actions[agent] = _qty_to_action(qty, n.max_order, n.n_action_bins)
        return actions


class SSPolicy(BasePolicy):
    """Classical (s, S) re-order policy.

    When inventory + pipeline drops below `s`, place an order to bring the
    expected position up to `S`. Per-agent thresholds default to a heuristic
    based on demand rate and lead time.
    """

    def __init__(
        self,
        env,
        s: Optional[Dict[str, float]] = None,
        S: Optional[Dict[str, float]] = None,
        demand_rate: float = 10.0,
    ) -> None:
        super().__init__(env)
        self.demand_rate = float(demand_rate)
        self._s = s or {}
        self._S = S or {}
        for a, node in env.nodes.items():
            if a not in self._s:
                self._s[a] = self.demand_rate * (node.lead_time + 1)
            if a not in self._S:
                self._S[a] = self.demand_rate * (node.lead_time + 2)

    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for agent in self.env.agents:
            n = self.env.nodes[agent]
            on_hand = float(obs[agent][0])
            pipeline = float(obs[agent][1])
            position = on_hand + pipeline
            if position < self._s[agent]:
                qty = self._S[agent] - position
            else:
                qty = 0.0
            actions[agent] = _qty_to_action(qty, n.max_order, n.n_action_bins)
        return actions


class NewsvendorPolicy(BasePolicy):
    """Single-period newsvendor heuristic per agent.

    Sets order quantity from the critical fractile of demand: q* = F^{-1}(p / (p + h)).
    Uses the forecast-mean field as the demand estimate.
    """

    def __init__(self, env, std_buffer: float = 1.5) -> None:
        super().__init__(env)
        self.std_buffer = float(std_buffer)

    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for agent in self.env.agents:
            n = self.env.nodes[agent]
            forecast = float(obs[agent][3])
            on_hand = float(obs[agent][0])
            pipeline = float(obs[agent][1])
            critical = n.stockout_cost / (n.stockout_cost + n.holding_cost)
            target = forecast * (n.lead_time + 1) * (1.0 + self.std_buffer * (critical - 0.5))
            qty = max(0.0, target - on_hand - pipeline)
            actions[agent] = _qty_to_action(qty, n.max_order, n.n_action_bins)
        return actions
