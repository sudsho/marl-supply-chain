"""Demand processes for the supply chain env.

Each process samples per-retailer demand series. Used to populate the
forecast buffer and to drive customer arrivals at retailer nodes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class DemandProcess:
    """Base class. Subclasses implement `sample(steps) -> dict[r] -> list[float]`."""

    def __init__(self, retailers: Sequence[str], seed: Optional[int] = None) -> None:
        self.retailers = list(retailers)
        self._rng = np.random.default_rng(seed)

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self, steps: int) -> Dict[str, List[float]]:
        raise NotImplementedError


class PoissonDemand(DemandProcess):
    """Stationary Poisson(rate) demand at each retailer."""

    def __init__(
        self,
        retailers: Sequence[str],
        rate: float = 10.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(retailers, seed)
        self.rate = float(rate)

    def sample(self, steps: int) -> Dict[str, List[float]]:
        return {
            r: list(self._rng.poisson(self.rate, size=steps).astype(float))
            for r in self.retailers
        }
