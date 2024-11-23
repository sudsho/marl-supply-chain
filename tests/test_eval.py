"""Tests for eval helpers and baseline policies."""

from __future__ import annotations

import numpy as np

from src.env import (
    SupplyChainEnv,
    FixedOrderPolicy,
    SSPolicy,
    NewsvendorPolicy,
)
from src.eval import episode_rollout, service_level, avg_inventory


def test_fixed_order_runs_full_episode():
    env = SupplyChainEnv(seed=0)
    pol = FixedOrderPolicy(env, fraction=0.4)
    out = episode_rollout(env, pol, seed=0)
    assert "total_reward" in out
    assert isinstance(out["total_reward"], float)
    assert len(out["history"]["inventory"]) == env.config.horizon


def test_ss_policy_runs_full_episode():
    env = SupplyChainEnv(seed=0)
    pol = SSPolicy(env)
    out = episode_rollout(env, pol, seed=0)
    assert len(out["history"]["inventory"]) == env.config.horizon


def test_newsvendor_runs():
    env = SupplyChainEnv(seed=0)
    pol = NewsvendorPolicy(env)
    out = episode_rollout(env, pol, seed=0)
    assert isinstance(out["total_reward"], float)


def test_service_level_in_unit_range():
    env = SupplyChainEnv(seed=0)
    pol = SSPolicy(env)
    out = episode_rollout(env, pol, seed=0)
    sl = service_level(out["history"])
    assert 0.0 <= sl <= 1.0


def test_avg_inventory_nonneg():
    env = SupplyChainEnv(seed=0)
    pol = FixedOrderPolicy(env, fraction=0.5)
    out = episode_rollout(env, pol, seed=0)
    assert avg_inventory(out["history"]) >= 0.0
