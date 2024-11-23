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
        self._t = 0

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._t = 0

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
        out = {
            r: list(self._rng.poisson(self.rate, size=steps).astype(float))
            for r in self.retailers
        }
        self._t += steps
        return out


class NonStationaryDemand(DemandProcess):
    """Sinusoidal / piecewise-linear non-stationary demand.

    Represents seasonality + slow drift. Per-retailer phase is randomized so
    spikes do not align across the chain.
    """

    def __init__(
        self,
        retailers: Sequence[str],
        base: float = 10.0,
        amplitude: float = 5.0,
        period: int = 30,
        drift: float = 0.05,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(retailers, seed)
        self.base = float(base)
        self.amplitude = float(amplitude)
        self.period = int(period)
        self.drift = float(drift)
        self._phases = {r: float(self._rng.uniform(0, 2 * np.pi)) for r in retailers}

    def sample(self, steps: int) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {r: [] for r in self.retailers}
        for k in range(steps):
            t = self._t + k
            for r in self.retailers:
                mu = (
                    self.base
                    + self.amplitude * np.sin(2 * np.pi * t / self.period + self._phases[r])
                    + self.drift * t
                )
                # clip to a sane range so drift doesn't blow up over long episodes
                mu = float(np.clip(mu, 0.0, 5.0 * self.base))
                out[r].append(float(self._rng.poisson(mu)))
        self._t += steps
        return out


class SpikeDemand(DemandProcess):
    """Mostly-stationary demand with occasional spikes (promotions)."""

    def __init__(
        self,
        retailers: Sequence[str],
        rate: float = 10.0,
        spike_prob: float = 0.05,
        spike_multiplier: float = 4.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(retailers, seed)
        self.rate = float(rate)
        self.spike_prob = float(spike_prob)
        self.spike_multiplier = float(spike_multiplier)

    def sample(self, steps: int) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for r in self.retailers:
            base = self._rng.poisson(self.rate, size=steps).astype(float)
            mask = self._rng.uniform(0, 1, size=steps) < self.spike_prob
            base[mask] *= self.spike_multiplier
            out[r] = list(base)
        self._t += steps
        return out


class DisruptionDemand(DemandProcess):
    """Stationary base demand with occasional supply-side disruptions
    encoded as zero-demand windows (used to test recovery)."""

    def __init__(
        self,
        retailers: Sequence[str],
        rate: float = 10.0,
        disruption_start: int = 30,
        disruption_length: int = 5,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(retailers, seed)
        self.rate = float(rate)
        self.disruption_start = int(disruption_start)
        self.disruption_length = int(disruption_length)

    def sample(self, steps: int) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {r: [] for r in self.retailers}
        for k in range(steps):
            t = self._t + k
            in_disruption = (
                self.disruption_start <= t < self.disruption_start + self.disruption_length
            )
            mu = 0.0 if in_disruption else self.rate
            for r in self.retailers:
                out[r].append(float(self._rng.poisson(mu)))
        self._t += steps
        return out
