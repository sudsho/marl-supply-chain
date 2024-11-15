"""Plotting utilities: inventory trajectories, agent decisions, reward decomposition."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eval import episode_rollout
from .env import (
    SupplyChainEnv,
    SSPolicy,
)
from .train import make_env
from .utils import load_yaml


def plot_inventory(history, run_dir: str) -> str:
    inv = history["inventory"]
    if not inv:
        return ""
    agents = list(inv[0].keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for a in agents:
        series = [snap.get(a, 0.0) for snap in inv]
        ax.plot(series, label=a)
    ax.set_xlabel("step")
    ax.set_ylabel("inventory")
    ax.set_title("Inventory trajectories")
    ax.legend(loc="best", fontsize=7)
    out = os.path.join(run_dir, "inventory.png")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_orders(history, run_dir: str) -> str:
    orders = history["order_qty"]
    if not orders:
        return ""
    agents = list(orders[0].keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for a in agents:
        series = [snap.get(a, 0.0) for snap in orders]
        ax.plot(series, label=a)
    ax.set_xlabel("step")
    ax.set_ylabel("order qty")
    ax.set_title("Agent ordering decisions")
    ax.legend(loc="best", fontsize=7)
    out = os.path.join(run_dir, "orders.png")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_reward_decomposition(history, run_dir: str) -> str:
    if not history["inventory"]:
        return ""
    holding = []
    backlog = []
    orders = []
    for snap_inv, snap_back, snap_ord in zip(
        history["inventory"], history["backlog"], history["order_qty"]
    ):
        holding.append(sum(snap_inv.values()))
        backlog.append(sum(snap_back.values()))
        orders.append(sum(snap_ord.values()))
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(holding))
    ax.stackplot(x, holding, backlog, orders,
                 labels=["holding (inv)", "stockout (backlog)", "transport (orders)"])
    ax.legend(loc="upper left")
    ax.set_xlabel("step")
    ax.set_ylabel("magnitude (cost proxy)")
    ax.set_title("Cost component decomposition")
    out = os.path.join(run_dir, "reward_decomposition.png")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--policy", default="ss",
                    help="ss | newsvendor | fixed (visualize a baseline)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    env = make_env(cfg, seed=int(cfg.get("seed", 0)))
    if args.policy == "ss":
        pol = SSPolicy(env)
    else:
        from .env import FixedOrderPolicy
        pol = FixedOrderPolicy(env, fraction=0.5)

    out = episode_rollout(env, pol, seed=int(cfg.get("seed", 0)))
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    p1 = plot_inventory(out["history"], args.run_dir)
    p2 = plot_orders(out["history"], args.run_dir)
    p3 = plot_reward_decomposition(out["history"], args.run_dir)
    summary = {
        "total_reward": out["total_reward"],
        "plots": [p for p in (p1, p2, p3) if p],
    }
    with open(os.path.join(args.run_dir, "viz_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
