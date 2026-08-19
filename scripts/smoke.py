"""Offline CPU smoke for marl-supply-chain.

Runs with no keys, no downloads, no GPU, and no pettingzoo install (the custom
ParallelEnv falls back to a self-contained base class). Two things happen:

1. Baseline policies (s,S / fixed-order / newsvendor) each play one full episode
   on the small chain so their episode reward and service level are computed.
2. IPPO (the lightest learner) runs a handful of training updates on the same
   small CPU env so the on-policy rollout + PPO update loop is exercised.

This is a tiny smoke, not a full training run. The headline numbers in the
README come from 50k-step, multi-seed runs; here we only prove the code runs
end to end offline.
"""

from __future__ import annotations

import os
import sys

# Keep the smoke fully offline and side-effect free.
os.environ.setdefault("MARL_SC_DISABLE_MLFLOW", "1")

import numpy as np
import torch

# Make `src` importable when run as `python scripts/smoke.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.algorithms.ippo import IPPO, PPOConfig
from src.env import (
    SupplyChainEnv,
    PoissonDemand,
    make_small_chain,
    FixedOrderPolicy,
    SSPolicy,
    NewsvendorPolicy,
)
from src.eval import episode_rollout, service_level, avg_inventory
from src.utils import set_seed


def build_env(seed: int = 0) -> SupplyChainEnv:
    chain = make_small_chain()
    retailers = [n.name for n in chain.nodes if n.kind == "retailer"]
    demand = PoissonDemand(retailers, rate=10.0, seed=seed)
    return SupplyChainEnv(config=chain, demand=demand, seed=seed)


def run_baselines(seed: int = 0) -> None:
    print("== Baseline policies (1 episode, small chain, CPU) ==")
    env = build_env(seed)
    print(f"agents={len(env.possible_agents)} horizon={env.config.horizon}")
    policies = {
        "s,S": SSPolicy(env, demand_rate=10.0),
        "fixed_order": FixedOrderPolicy(env, fraction=0.5),
        "newsvendor": NewsvendorPolicy(env),
    }
    for name, pol in policies.items():
        out = episode_rollout(env, pol, seed=seed)
        sl = service_level(out["history"])
        inv = avg_inventory(out["history"])
        print(
            f"  {name:12s} episode_reward={out['total_reward']:10.1f}  "
            f"service_level={sl:.3f}  avg_inventory={inv:6.1f}"
        )


def run_ippo(seed: int = 0, n_updates: int = 3, rollout_len: int = 128) -> None:
    print("\n== IPPO training loop (a few updates, CPU) ==")
    set_seed(seed)
    env = build_env(seed)
    cfg = PPOConfig(
        rollout_len=rollout_len,
        minibatch_size=32,
        epochs=2,
        share_per_kind=True,
        seed=seed,
    )
    algo = IPPO(env, cfg, device="cpu")

    for update in range(n_updates):
        obs, _ = env.reset(seed=seed + update)
        ep_ret = {a: 0.0 for a in env.possible_agents}
        episode_returns = []
        for _ in range(rollout_len):
            actions = algo.act(obs)
            next_obs, rewards, terms, truncs, _ = env.step(actions)
            dones = {a: bool(terms[a]) for a in env.possible_agents}
            end = {a: bool(terms[a] or truncs[a]) for a in env.possible_agents}
            algo.store(obs, actions, rewards, dones)
            for a in rewards:
                ep_ret[a] += float(rewards[a])
            obs = next_obs
            if all(end.values()):
                episode_returns.append(sum(ep_ret.values()))
                obs, _ = env.reset(seed=seed + update + 1000)
                ep_ret = {a: 0.0 for a in env.possible_agents}
        algo.finish_rollout(obs)
        stats = algo.update()
        mean_ret = float(np.mean(episode_returns)) if episode_returns else float("nan")
        print(
            f"  update={update + 1}/{n_updates}  mean_ep_return={mean_ret:10.1f}  "
            f"pi_loss={stats['pi_loss']:.4f}  v_loss={stats['v_loss']:.2f}  "
            f"entropy={stats['entropy']:.3f}"
        )
    print("IPPO update loop ran; parameters were updated.")


def main() -> int:
    torch.manual_seed(0)
    print(f"torch={torch.__version__} device=cpu")
    try:
        import pettingzoo  # noqa: F401

        print("pettingzoo: installed (using it)")
    except ImportError:
        print("pettingzoo: not installed (using self-contained fallback)")
    print()
    run_baselines(seed=0)
    run_ippo(seed=0)
    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
