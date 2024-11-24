"""Tests for the baseline (heuristic) policies."""

from __future__ import annotations

import numpy as np

from src.env import (
    SupplyChainEnv,
    FixedOrderPolicy,
    SSPolicy,
    NewsvendorPolicy,
)


def test_fixed_order_returns_action_per_agent():
    env = SupplyChainEnv(seed=0)
    obs, _ = env.reset(seed=0)
    pol = FixedOrderPolicy(env, fraction=0.5)
    actions = pol.act(obs)
    assert set(actions.keys()) == set(env.agents)
    for a, ac in actions.items():
        assert env.action_space(a).contains(int(ac))


def test_ss_policy_orders_when_low():
    env = SupplyChainEnv(seed=0)
    obs, _ = env.reset(seed=0)
    pol = SSPolicy(env, demand_rate=10.0)
    # force inventory to zero so the s,S threshold triggers
    for a in env.node_order:
        env._inventory[a] = 0.0
        env._pipeline[a] = [0.0] * env.nodes[a].lead_time
    obs2 = {a: env._obs(a) for a in env.agents}
    actions = pol.act(obs2)
    # should order something (action > 0) for at least one agent
    assert any(actions[a] > 0 for a in actions)


def test_newsvendor_action_within_bounds():
    env = SupplyChainEnv(seed=1)
    obs, _ = env.reset(seed=1)
    pol = NewsvendorPolicy(env)
    actions = pol.act(obs)
    for a, ac in actions.items():
        assert 0 <= int(ac) < env.nodes[a].n_action_bins
