"""Config-driven training entrypoint for IPPO / MAPPO / QMIX."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

try:
    import mlflow

    _HAS_MLFLOW = True
except ImportError:
    _HAS_MLFLOW = False

from .algorithms.ippo import IPPO, PPOConfig
from .algorithms.mappo import MAPPO, MAPPOConfig
from .algorithms.qmix import QMIX, QMIXConfig
from .env import (
    SupplyChainEnv,
    PoissonDemand,
    NonStationaryDemand,
    SpikeDemand,
    DisruptionDemand,
    make_small_chain,
    make_medium_chain,
)
from .utils import load_yaml, set_seed, make_run_dir, update_dataclass


def make_demand(name: str, retailers, seed, **kwargs):
    if name == "poisson":
        return PoissonDemand(retailers, seed=seed, **kwargs)
    if name == "non_stationary":
        return NonStationaryDemand(retailers, seed=seed, **kwargs)
    if name == "spike":
        return SpikeDemand(retailers, seed=seed, **kwargs)
    if name == "disruption":
        return DisruptionDemand(retailers, seed=seed, **kwargs)
    raise ValueError(f"unknown demand: {name}")


def make_env(cfg: Dict[str, Any], seed: int) -> SupplyChainEnv:
    topo = cfg["env"]["topology"]
    if topo == "small_chain":
        chain = make_small_chain()
    elif topo == "medium_chain":
        chain = make_medium_chain()
    else:
        raise ValueError(f"unknown topology: {topo}")
    chain.horizon = int(cfg["env"].get("horizon", chain.horizon))
    chain.forecast_window = int(cfg["env"].get("forecast_window", chain.forecast_window))
    retailers = [n.name for n in chain.nodes if n.kind == "retailer"]
    demand_cfg = dict(cfg["demand"])
    demand_name = demand_cfg.pop("type")
    demand = make_demand(demand_name, retailers, seed=seed, **demand_cfg)
    return SupplyChainEnv(config=chain, demand=demand, seed=seed)


def _rollout_step(env, algo, obs, ep_ret):
    """One environment step for on-policy algos. Returns next obs + flags."""
    actions = algo.act(obs)
    next_obs, rewards, terms, truncs, infos = env.step(actions)
    dones = {a: bool(terms[a]) for a in env.possible_agents}
    end_of_episode = {a: bool(terms[a] or truncs[a]) for a in env.possible_agents}
    algo.store(obs, actions, rewards, dones)
    for a in rewards:
        ep_ret[a] += float(rewards[a])
    return next_obs, end_of_episode


def train(config_path: str, algo_override: str = None, seed_override: int = None) -> str:
    cfg = load_yaml(config_path)
    if seed_override is not None:
        cfg["seed"] = seed_override
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    run_name = cfg["name"] + "_" + (algo_override or cfg["algo"]["name"])
    run_dir = make_run_dir("runs", run_name, seed)
    print(f"[train] run dir: {run_dir}")

    env = make_env(cfg, seed=seed)
    algo_name = (algo_override or cfg["algo"]["name"]).lower()

    use_mlflow = (
        _HAS_MLFLOW
        and "logging" in cfg
        and os.environ.get("MARL_SC_DISABLE_MLFLOW") != "1"
    )
    if use_mlflow:
        mlflow.set_tracking_uri(cfg["logging"].get("mlflow_uri", "file:./mlruns"))
        mlflow.set_experiment(cfg["logging"].get("experiment", run_name))
        mlflow.start_run(run_name=os.path.basename(run_dir))
        mlflow.log_params({"algo": algo_name, "seed": seed,
                            "topology": cfg["env"]["topology"],
                            "demand": cfg["demand"]["type"]})

    log_lines = []
    if algo_name in ("ippo", "mappo"):
        if algo_name == "ippo":
            algo_cfg = PPOConfig()
            update_dataclass(algo_cfg, cfg["algo"])
            algo = IPPO(env, algo_cfg, device=cfg.get("device", "cpu"))
        else:
            algo_cfg = MAPPOConfig()
            update_dataclass(algo_cfg, cfg["algo"])
            algo = MAPPO(env, algo_cfg, device=cfg.get("device", "cpu"))

        total = int(cfg["algo"]["total_timesteps"])
        steps_done = 0
        episode_returns = []
        while steps_done < total:
            obs, _ = env.reset(seed=seed + steps_done)
            ep_ret = {a: 0.0 for a in env.possible_agents}
            done_env = False
            for _ in range(algo_cfg.rollout_len):
                obs, end_of_episode = _rollout_step(env, algo, obs, ep_ret)
                steps_done += 1
                if all(end_of_episode.values()):
                    obs, _ = env.reset(seed=seed + steps_done)
                    episode_returns.append(sum(ep_ret.values()))
                    ep_ret = {a: 0.0 for a in env.possible_agents}
                if steps_done >= total:
                    break

            algo.finish_rollout(obs)
            stats = algo.update()
            mean_ret = float(np.mean(episode_returns[-20:])) if episode_returns else 0.0
            line = f"step={steps_done} mean_ret={mean_ret:.2f} stats={stats}"
            print(line)
            log_lines.append(line)
            if use_mlflow:
                mlflow.log_metric("mean_return", mean_ret, step=steps_done)
                for k, v in stats.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, v, step=steps_done)
    else:
        # QMIX
        algo_cfg = QMIXConfig()
        update_dataclass(algo_cfg, cfg["algo"])
        algo = QMIX(env, algo_cfg, device=cfg.get("device", "cpu"))
        total = int(cfg["algo"]["total_timesteps"])
        steps_done = 0
        episode_returns = []
        while steps_done < total:
            obs, _ = env.reset(seed=seed + steps_done)
            ep_ret = {a: 0.0 for a in env.possible_agents}
            done_env = False
            while not done_env:
                actions = algo.act(obs)
                next_obs, rewards, terms, truncs, infos = env.step(actions)
                terminal = {a: bool(terms[a]) for a in env.possible_agents}
                end_of_episode = {a: bool(terms[a] or truncs[a]) for a in env.possible_agents}
                algo.store(obs, actions, rewards, next_obs, terminal)
                for a in rewards:
                    ep_ret[a] += float(rewards[a])
                obs = next_obs
                steps_done += 1
                stats = algo.update()
                done_env = all(end_of_episode.values())
                if steps_done >= total:
                    break
            episode_returns.append(sum(ep_ret.values()))
            mean_ret = float(np.mean(episode_returns[-20:]))
            line = f"step={steps_done} mean_ret={mean_ret:.2f} stats={stats}"
            print(line)
            log_lines.append(line)
            if use_mlflow:
                mlflow.log_metric("mean_return", mean_ret, step=steps_done)
                for k, v in stats.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, v, step=steps_done)

    if use_mlflow:
        mlflow.end_run()

    # save checkpoint if the algo supports it
    try:
        import torch as _torch
        if hasattr(algo, "state_dict"):
            _torch.save(algo.state_dict(), os.path.join(run_dir, "model.pt"))
    except Exception as e:  # pragma: no cover
        print(f"[train] warn: could not save checkpoint: {e}")

    with open(os.path.join(run_dir, "log.txt"), "w") as f:
        f.write("\n".join(log_lines))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--algo", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    if args.no_mlflow:
        os.environ["MARL_SC_DISABLE_MLFLOW"] = "1"
    run_dir = train(args.config, algo_override=args.algo, seed_override=args.seed)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
