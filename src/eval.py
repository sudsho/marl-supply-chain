"""Evaluation: trained agents vs baselines, on multiple demand scenarios."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from .algorithms.ippo import IPPO, PPOConfig
from .algorithms.mappo import MAPPO, MAPPOConfig
from .algorithms.qmix import QMIX, QMIXConfig
from .env import (
    SupplyChainEnv,
    FixedOrderPolicy,
    SSPolicy,
    NewsvendorPolicy,
)
from .train import make_env, make_demand
from .utils import load_yaml, set_seed


def episode_rollout(env, policy, seed: int = 0) -> Dict[str, Any]:
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    total_r = 0.0
    per_agent_r = defaultdict(float)
    history = {"inventory": [], "backlog": [], "order_qty": [], "stockout": []}
    done_episode = False
    while not done_episode:
        actions = policy.act(obs) if hasattr(policy, "act") else policy(obs)
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in rewards:
            total_r += float(rewards[a])
            per_agent_r[a] += float(rewards[a])
        for kind, key in (("inventory", "inventory"), ("backlog", "backlog"),
                          ("order_qty", "order_qty"), ("stockout", "stockout")):
            history[kind].append({a: infos[a][key] for a in infos if key in infos[a]})
        done_episode = bool(truncs and all(truncs.values())) or bool(
            terms and all(terms.values())
        )
    return {
        "total_reward": total_r,
        "per_agent_reward": dict(per_agent_r),
        "history": history,
    }


def service_level(history: Dict[str, Any], retailer_only: bool = True) -> float:
    """Fraction of timesteps with zero backlog, averaged.

    If `retailer_only` is True (default), restrict to retailer agents whose
    name starts with `ret_`. This matches the supply-chain convention of
    measuring service level at the customer-facing nodes only.
    """
    if not history["backlog"]:
        return 1.0
    counts = []
    for snap in history["backlog"]:
        for a, b in snap.items():
            if retailer_only and not a.startswith("ret_"):
                continue
            counts.append(1.0 if b <= 1e-6 else 0.0)
    return float(np.mean(counts)) if counts else 1.0


def avg_inventory(history: Dict[str, Any]) -> float:
    if not history["inventory"]:
        return 0.0
    vals = []
    for snap in history["inventory"]:
        for a, v in snap.items():
            vals.append(v)
    return float(np.mean(vals))


class _AlgoActWrapper:
    """Wrap a learned algo so eval can call .act consistently."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def act(self, obs):
        return self.algo.act(obs)


def evaluate(
    config_path: str,
    run_dir: str = None,
    n_episodes: int = 30,
) -> Dict[str, Any]:
    cfg = load_yaml(config_path)
    set_seed(int(cfg.get("seed", 0)))
    base_seed = int(cfg.get("seed", 0))
    env = make_env(cfg, seed=base_seed)

    algo_name = cfg["algo"]["name"].lower()
    if algo_name == "ippo":
        algo = IPPO(env, PPOConfig(), device=cfg.get("device", "cpu"))
    elif algo_name == "mappo":
        algo = MAPPO(env, MAPPOConfig(), device=cfg.get("device", "cpu"))
    else:
        algo = QMIX(env, QMIXConfig(), device=cfg.get("device", "cpu"))

    if run_dir:
        ckpt = Path(run_dir) / "model.pt"
        if ckpt.exists():
            sd = torch.load(ckpt, weights_only=False, map_location=cfg.get("device", "cpu"))
            algo.load_state_dict(sd)

    policies: Dict[str, Any] = {
        "marl": _AlgoActWrapper(algo),
        "fixed_order": FixedOrderPolicy(env, fraction=0.5),
        "ss": SSPolicy(env, demand_rate=10.0),
        "newsvendor": NewsvendorPolicy(env),
    }

    scenarios = ["id"] + list(cfg.get("eval", {}).get("ood_demand", []))
    results: Dict[str, Dict[str, Any]] = {}
    for scen in scenarios:
        if scen != "id":
            # rebuild env with the OOD demand process
            cfg_scen = dict(cfg)
            cfg_scen["demand"] = {"type": scen}
            env_scen = make_env(cfg_scen, seed=base_seed)
        else:
            env_scen = env

        scen_out = {}
        for pname, pol in policies.items():
            if isinstance(pol, _AlgoActWrapper) and pname == "marl":
                pass  # uses learned algo, env-specific bindings already set
            else:
                pol.env = env_scen
            ep_returns = []
            ep_service = []
            ep_inv = []
            for k in range(n_episodes):
                out = episode_rollout(env_scen, pol, seed=base_seed + k * 11)
                ep_returns.append(out["total_reward"])
                ep_service.append(service_level(out["history"]))
                ep_inv.append(avg_inventory(out["history"]))
            scen_out[pname] = {
                "mean_return": float(np.mean(ep_returns)),
                "std_return": float(np.std(ep_returns)),
                "service_level": float(np.mean(ep_service)),
                "avg_inventory": float(np.mean(ep_inv)),
            }
        results[scen] = scen_out

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = evaluate(args.config, run_dir=args.run_dir, n_episodes=args.episodes)
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
