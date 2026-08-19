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

try:
    from pettingzoo.utils.env import ParallelEnv
except ImportError:
    # Self-contained fallback so the env runs without pettingzoo installed
    # (offline smoke / CPU-only use). This env is the repo's own code and only
    # relies on the ParallelEnv constructor plus the agent and space attributes
    # it defines itself, so a lightweight base class is a faithful stand-in. If
    # pettingzoo is present it is used unchanged.
    class ParallelEnv:  # type: ignore[no-redef]
        metadata: dict = {}

        def __init__(self, *args, **kwargs) -> None:
            pass

        @property
        def num_agents(self) -> int:
            return len(self.agents)

        @property
        def max_num_agents(self) -> int:
            return len(self.possible_agents)

from .demand import DemandProcess, PoissonDemand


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


def make_medium_chain() -> ChainConfig:
    """1 factory, 3 warehouses, 9 retailers (3 per warehouse)."""
    nodes = [
        NodeSpec("factory", "factory", upstream=None, capacity=800, max_order=160,
                 holding_cost=0.5, stockout_cost=4.0, transport_cost=0.3,
                 initial_inventory=200, lead_time=3, n_action_bins=11),
    ]
    for w in ("wh_a", "wh_b", "wh_c"):
        nodes.append(NodeSpec(w, "warehouse", upstream="factory",
                              capacity=300, max_order=80,
                              holding_cost=1.0, stockout_cost=5.0, transport_cost=0.5,
                              initial_inventory=80, lead_time=2, n_action_bins=11))
        for j in range(3):
            nodes.append(NodeSpec(f"{w}_r{j}", "retailer", upstream=w,
                                  capacity=100, max_order=30,
                                  holding_cost=1.5, stockout_cost=8.0, transport_cost=0.8,
                                  initial_inventory=25, lead_time=1, n_action_bins=11))
    return ChainConfig(nodes=nodes, horizon=80, forecast_window=4)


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
        demand: Optional[DemandProcess] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = make_small_chain()
        self.config = config
        self.nodes = {n.name: n for n in config.nodes}
        self.node_order = [n.name for n in config.nodes]
        self.retailers = [n.name for n in config.nodes if n.kind == "retailer"]
        self.warehouses = [n.name for n in config.nodes if n.kind == "warehouse"]
        self.factories = [n.name for n in config.nodes if n.kind == "factory"]
        self.children = {n.name: [] for n in config.nodes}
        for n in config.nodes:
            if n.upstream is not None:
                self.children[n.upstream].append(n.name)
        # cache topo order: factories first so warehouses see fresh inventory
        # before retailers pull from them
        self._topo_order = self.factories + self.warehouses + self.retailers

        self.possible_agents = list(self.node_order)
        self.agents: List[str] = []
        self._rng = np.random.default_rng(seed)
        if demand is None:
            demand = PoissonDemand(retailers=self.retailers, rate=10.0, seed=seed)
        self.demand = demand
        self.t = 0
        self._inventory: Dict[str, float] = {}
        self._backlog: Dict[str, float] = {}
        self._pipeline: Dict[str, List[float]] = {}
        self._last_components: Dict[str, Tuple[float, float, float]] = {}
        self._future_demand_buffer: Dict[str, List[float]] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        low = np.array([0, 0, 0, 0, 0, -1e4, -1e4, -1e4, 0.0], dtype=np.float32)
        high = np.array([1e4, 1e4, 1e4, 1e4, 1e4, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(self.nodes[agent].n_action_bins)

    def _action_to_qty(self, agent: str, action: int) -> float:
        n = self.nodes[agent]
        bins = n.n_action_bins
        return float(action) / max(bins - 1, 1) * n.max_order

    def _obs(self, agent: str) -> np.ndarray:
        n = self.nodes[agent]
        on_hand = self._inventory[agent]
        pipeline_total = float(sum(self._pipeline[agent]))
        backlog = self._backlog[agent]
        if n.kind == "retailer":
            window = self._future_demand_buffer[agent][: self.config.forecast_window]
            if not window:
                forecast_mean = 0.0
                forecast_la = 0.0
            else:
                forecast_mean = float(np.mean(window))
                noise = float(self._rng.normal(0.0, 1.0))
                forecast_la = max(0.0, window[0] + noise)
        else:
            forecast_mean = 0.0
            forecast_la = 0.0
        h, s, t_cost = self._last_components.get(agent, (0.0, 0.0, 0.0))
        t_norm = float(self.t) / max(self.config.horizon, 1)
        return np.array(
            [on_hand, pipeline_total, backlog, forecast_mean, forecast_la,
             -h, -s, -t_cost, t_norm],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.demand.seed(seed)
        self.agents = list(self.possible_agents)
        self.t = 0
        self._inventory = {n: self.nodes[n].initial_inventory for n in self.node_order}
        self._backlog = {n: 0.0 for n in self.node_order}
        self._pipeline = {n: [0.0] * self.nodes[n].lead_time for n in self.node_order}
        self._last_components = {n: (0.0, 0.0, 0.0) for n in self.node_order}
        sampled = self.demand.sample(self.config.horizon)
        self._future_demand_buffer = {r: list(sampled[r]) for r in self.retailers}
        for n in self.node_order:
            if n not in self.retailers:
                self._future_demand_buffer[n] = []

        obs = {a: self._obs(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        return obs, infos

    def step(self, actions):
        order_qty = {a: self._action_to_qty(a, int(actions[a])) for a in self.agents}

        # Pipeline tick: deliveries arrive
        for a in self.agents:
            pipe = self._pipeline[a]
            arrived = pipe.pop(0) if pipe else 0.0
            pipe.append(0.0)
            self._pipeline[a] = pipe
            self._inventory[a] += arrived

        # Exogenous demand at retailers
        retail_demand = {r: self._future_demand_buffer[r].pop(0) for r in self.retailers}
        new_samples = self.demand.sample(1)
        for r in self.retailers:
            self._future_demand_buffer[r].append(new_samples[r][0])

        new_backlog = dict(self._backlog)
        for r in self.retailers:
            need = retail_demand[r] + new_backlog[r]
            served = min(need, self._inventory[r])
            self._inventory[r] -= served
            new_backlog[r] = max(0.0, need - served)

        # Propagate orders upstream. Resolve in topological order so warehouse
        # ships before factory's outgoing capacity is "double counted".
        for a in self._topo_order:
            if a not in self.agents:
                continue
            up = self.nodes[a].upstream
            if up is None:
                qty = max(0.0, min(order_qty[a], self.nodes[a].capacity - self._inventory[a]))
                self._pipeline[a][-1] += qty
            else:
                qty = max(0.0, order_qty[a])
                shipped = min(qty, max(0.0, self._inventory[up]))
                self._inventory[up] -= shipped
                new_backlog[up] = new_backlog.get(up, 0.0) + max(0.0, qty - shipped)
                self._pipeline[a][-1] += shipped

        self._backlog = new_backlog

        rewards = {}
        infos = {}
        global_components = {"holding": 0.0, "stockout": 0.0, "transport": 0.0}
        for a in self.agents:
            n = self.nodes[a]
            holding = n.holding_cost * self._inventory[a]
            stockout = n.stockout_cost * self._backlog[a]
            transport = n.transport_cost * order_qty[a]
            rewards[a] = -(holding + stockout + transport)
            self._last_components[a] = (holding, stockout, transport)
            global_components["holding"] += holding
            global_components["stockout"] += stockout
            global_components["transport"] += transport
            infos[a] = {
                "inventory": self._inventory[a],
                "backlog": self._backlog[a],
                "order_qty": order_qty[a],
                "holding": holding,
                "stockout": stockout,
                "transport": transport,
                "stockout_event": 1 if self._backlog[a] > 1e-6 else 0,
            }

        global_reward = -sum(global_components.values())
        for a in self.agents:
            infos[a]["global_reward"] = global_reward
            infos[a]["global_components"] = dict(global_components)

        self.t += 1
        terms = {a: False for a in self.agents}
        truncs = {a: self.t >= self.config.horizon for a in self.agents}
        obs = {a: self._obs(a) for a in self.agents}
        # NOTE: don't clear self.agents here. The rollout loop checks the
        # returned dict and resets the env explicitly. Clearing eagerly was
        # breaking subsequent .agents accesses when the caller still wanted
        # to read them for logging.
        return obs, rewards, terms, truncs, infos

    def render(self) -> None:
        print(f"t={self.t}")
        for a in self.node_order:
            print(f"  {a}: inv={self._inventory.get(a, 0.0):.1f} "
                  f"backlog={self._backlog.get(a, 0.0):.1f}")
