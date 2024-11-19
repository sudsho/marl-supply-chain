"""Run a small ablation: param sharing on/off across {ippo, mappo}.

Useful for the results notebook table. Not exhaustive (single seed each).
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy

from src.train import train
from src.eval import evaluate
from src.utils import load_yaml


def run_ablation(config_path: str, seeds=(0, 1, 2)) -> dict:
    base = load_yaml(config_path)
    out: dict = {}
    for algo_name in ("ippo", "mappo"):
        for share in (True, False):
            for seed in seeds:
                cfg = deepcopy(base)
                cfg["algo"]["name"] = algo_name
                cfg["algo"]["share_per_kind"] = share
                cfg["seed"] = seed
                run_dir = train(config_path, algo_override=algo_name, seed_override=seed)
                ev = evaluate(config_path, run_dir=run_dir, n_episodes=10)
                key = f"{algo_name}_share{int(share)}_seed{seed}"
                out[key] = ev
                print(key, "->", json.dumps(ev)[:200])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="runs/ablation.json")
    args = ap.parse_args()
    out = run_ablation(args.config)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
