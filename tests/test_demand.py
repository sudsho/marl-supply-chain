"""Tests for demand processes."""

from __future__ import annotations

import numpy as np

from src.env.demand import (
    PoissonDemand,
    NonStationaryDemand,
    SpikeDemand,
    DisruptionDemand,
)


def test_poisson_shape_and_seed():
    a = PoissonDemand(["r1", "r2"], rate=10.0, seed=7)
    s = a.sample(50)
    assert set(s.keys()) == {"r1", "r2"}
    assert len(s["r1"]) == 50
    # determinism check
    b = PoissonDemand(["r1", "r2"], rate=10.0, seed=7)
    s2 = b.sample(50)
    np.testing.assert_array_equal(s["r1"], s2["r1"])


def test_non_stationary_no_negative():
    d = NonStationaryDemand(
        ["r1"], base=10.0, amplitude=20.0, period=20, drift=0.5, seed=0
    )
    s = d.sample(200)
    assert min(s["r1"]) >= 0.0


def test_spike_demand_can_spike():
    # use spike_prob=1.0 so every step is multiplied; expectation is rate * multiplier
    d = SpikeDemand(["r1"], rate=5.0, spike_prob=1.0, spike_multiplier=10.0, seed=0)
    s = d.sample(200)
    # average should be close to rate * multiplier (50), well above 5.
    assert np.mean(s["r1"]) > 20.0


def test_disruption_zero_window():
    d = DisruptionDemand(
        ["r1"], rate=10.0, disruption_start=5, disruption_length=3, seed=0
    )
    s = d.sample(20)
    # at indices 5..7 demand should be drawn from Poisson(0) so be 0
    assert s["r1"][5] == 0.0
    assert s["r1"][6] == 0.0
    assert s["r1"][7] == 0.0
