"""Multi-echelon supply chain environment (skeleton)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class NodeSpec:
    """Static description of one supply-chain node."""

    name: str
    kind: str  # "factory" | "warehouse" | "retailer"
    upstream: Optional[str] = None
    holding_cost: float = 1.0
    stockout_cost: float = 5.0
    transport_cost: float = 0.5
    capacity: float = 200.0
    initial_inventory: float = 50.0
    lead_time: int = 2
    max_order: int = 30


@dataclass
class ChainConfig:
    nodes: List[NodeSpec]
    horizon: int = 60
    forecast_window: int = 4
    seed: Optional[int] = None
    demand_kwargs: Dict[str, Any] = field(default_factory=dict)


def make_small_chain() -> ChainConfig:
    """1 factory, 2 warehouses, 4 retailers."""
    nodes = [
        NodeSpec("factory", "factory", upstream=None, capacity=400, max_order=80),
        NodeSpec("wh_a", "warehouse", upstream="factory", capacity=200, max_order=50),
        NodeSpec("wh_b", "warehouse", upstream="factory", capacity=200, max_order=50),
        NodeSpec("ret_a1", "retailer", upstream="wh_a", capacity=80, max_order=25),
        NodeSpec("ret_a2", "retailer", upstream="wh_a", capacity=80, max_order=25),
        NodeSpec("ret_b1", "retailer", upstream="wh_b", capacity=80, max_order=25),
        NodeSpec("ret_b2", "retailer", upstream="wh_b", capacity=80, max_order=25),
    ]
    return ChainConfig(nodes=nodes, horizon=60, forecast_window=4)
