"""Smoke tests for the supply chain ParallelEnv."""

from __future__ import annotations

import numpy as np

from src.env import (
    SupplyChainEnv,
    PoissonDemand,
    make_small_chain,
)


def test_reset_returns_obs_for_each_agent():
    env = SupplyChainEnv(seed=0)
    obs, infos = env.reset(seed=0)
    assert set(obs.keys()) == set(env.possible_agents)
    for a in env.possible_agents:
        assert obs[a].shape == env.observation_space(a).shape


def test_step_returns_per_agent_outputs():
    env = SupplyChainEnv(seed=1)
    obs, _ = env.reset(seed=1)
    actions = {a: env.action_space(a).sample() for a in env.possible_agents}
    obs2, rewards, terms, truncs, infos = env.step(actions)
    for a in env.possible_agents:
        assert a in obs2
        assert a in rewards
        assert isinstance(rewards[a], float)
        assert "global_reward" in infos[a]


def test_full_episode_runs():
    env = SupplyChainEnv(seed=2)
    obs, _ = env.reset(seed=2)
    horizon = env.config.horizon
    for _ in range(horizon):
        actions = {a: 0 for a in env.possible_agents}
        obs, rewards, terms, truncs, _ = env.step(actions)
    # after horizon steps, env should be terminal (all truncated)
    assert all(truncs.values())
