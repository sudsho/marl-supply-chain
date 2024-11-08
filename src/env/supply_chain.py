"""Multi-echelon supply chain as a PettingZoo ParallelEnv.

Network is a directed acyclic graph: factory -> warehouses -> retailers.
Demand hits the retailers from outside; each agent observes only local state
and chooses an integer order quantity (discretized into bins).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv


@dataclass
class NodeSpec:
    name: str
    kind: str
    upstream: Optional[str] = None
    holding_cost: float = 1.0
    stockout_cost: float = 5.0
    transport_cost: float = 0.5
    capacity: float = 200.0
    initial_inventory: float = 50.0
    lead_time: int = 2
    max_order: int = 30
    n_action_bins: int = 11


@dataclass
class ChainConfig:
    nodes: List[NodeSpec]
    horizon: int = 60
    forecast_window: int = 4
    seed: Optional[int] = None
    demand_kwargs: Dict[str, Any] = field(default_factory=dict)


def make_small_chain() -> ChainConfig:
    nodes = [
        NodeSpec("factory", "factory", upstream=None, capacity=400, max_order=80,
                 holding_cost=0.5, stockout_cost=4.0, transport_cost=0.3,
                 initial_inventory=100, lead_time=3),
        NodeSpec("wh_a", "warehouse", upstream="factory", capacity=200, max_order=50,
                 holding_cost=1.0, stockout_cost=5.0, transport_cost=0.5,
                 initial_inventory=50, lead_time=2),
        NodeSpec("wh_b", "warehouse", upstream="factory", capacity=200, max_order=50,
                 holding_cost=1.0, stockout_cost=5.0, transport_cost=0.5,
                 initial_inventory=50, lead_time=2),
        NodeSpec("ret_a1", "retailer", upstream="wh_a", capacity=80, max_order=25,
                 holding_cost=1.5, stockout_cost=8.0, transport_cost=0.8,
                 initial_inventory=20, lead_time=1),
        NodeSpec("ret_a2", "retailer", upstream="wh_a", capacity=80, max_order=25,
                 holding_cost=1.5, stockout_cost=8.0, transport_cost=0.8,
                 initial_inventory=20, lead_time=1),
        NodeSpec("ret_b1", "retailer", upstream="wh_b", capacity=80, max_order=25,
                 holding_cost=1.5, stockout_cost=8.0, transport_cost=0.8,
                 initial_inventory=20, lead_time=1),
        NodeSpec("ret_b2", "retailer", upstream="wh_b", capacity=80, max_order=25,
                 holding_cost=1.5, stockout_cost=8.0, transport_cost=0.8,
                 initial_inventory=20, lead_time=1),
    ]
    return ChainConfig(nodes=nodes, horizon=60, forecast_window=4)


class SupplyChainEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "supply_chain_v1"}

    def __init__(
        self,
        config: Optional[ChainConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = make_small_chain()
        self.config = config
        self.nodes = {n.name: n for n in config.nodes}
        self.node_order = [n.name for n in config.nodes]
        self.retailers = [n.name for n in config.nodes if n.kind == "retailer"]
        self.possible_agents = list(self.node_order)
        self.agents: List[str] = []
        self._rng = np.random.default_rng(seed)
        self.t = 0
        self._inventory: Dict[str, float] = {}
        self._backlog: Dict[str, float] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        # 9-dim observation
        low = np.array([0, 0, 0, 0, 0, -1e4, -1e4, -1e4, 0.0], dtype=np.float32)
        high = np.array([1e4, 1e4, 1e4, 1e4, 1e4, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(self.nodes[agent].n_action_bins)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.agents = list(self.possible_agents)
        self.t = 0
        self._inventory = {n: self.nodes[n].initial_inventory for n in self.node_order}
        self._backlog = {n: 0.0 for n in self.node_order}
        obs = {a: np.zeros(9, dtype=np.float32) for a in self.agents}
        infos = {a: {} for a in self.agents}
        return obs, infos

    def step(self, actions):
        # placeholder skeleton; will be filled in next commit
        rewards = {a: 0.0 for a in self.agents}
        terms = {a: False for a in self.agents}
        truncs = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}
        obs = {a: np.zeros(9, dtype=np.float32) for a in self.agents}
        self.t += 1
        return obs, rewards, terms, truncs, infos
