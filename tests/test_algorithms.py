"""Tests that each algorithm can do at least one update step."""

from __future__ import annotations

import torch

from src.algorithms.ippo import IPPO, PPOConfig
from src.algorithms.mappo import MAPPO, MAPPOConfig
from src.algorithms.qmix import QMIX, QMIXConfig
from src.env import SupplyChainEnv


def _collect_rollout(env, algo, length: int = 32):
    obs, _ = env.reset(seed=0)
    for _ in range(length):
        actions = algo.act(obs)
        next_obs, rewards, terms, truncs, _ = env.step(actions)
        dones = {a: bool(terms[a] or truncs[a]) for a in env.possible_agents}
        if hasattr(algo, "store") and "next_obs" in algo.store.__code__.co_varnames:
            algo.store(obs, actions, rewards, next_obs, dones)
        else:
            algo.store(obs, actions, rewards, dones)
        obs = next_obs
        if all(dones.values()):
            obs, _ = env.reset(seed=1)
    return obs


def test_ippo_one_update():
    env = SupplyChainEnv(seed=0)
    algo = IPPO(env, PPOConfig(rollout_len=32, minibatch_size=8))
    last_obs = _collect_rollout(env, algo, length=32)
    algo.finish_rollout(last_obs)
    stats = algo.update()
    assert "pi_loss" in stats


def test_mappo_one_update():
    env = SupplyChainEnv(seed=0)
    algo = MAPPO(env, MAPPOConfig(rollout_len=32, minibatch_size=8))
    last_obs = _collect_rollout(env, algo, length=32)
    algo.finish_rollout(last_obs)
    stats = algo.update()
    assert "pi_loss" in stats


def test_qmix_one_update():
    env = SupplyChainEnv(seed=0)
    algo = QMIX(env, QMIXConfig(batch_size=8, target_update=10000))
    obs, _ = env.reset(seed=0)
    for _ in range(40):
        actions = algo.act(obs)
        next_obs, rewards, terms, truncs, _ = env.step(actions)
        dones = {a: bool(terms[a] or truncs[a]) for a in env.possible_agents}
        algo.store(obs, actions, rewards, next_obs, dones)
        obs = next_obs
        if all(dones.values()):
            obs, _ = env.reset(seed=1)
    stats = algo.update()
    assert "q_loss" in stats
