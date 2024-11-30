# marl-supply-chain

Multi-agent reinforcement learning for multi-echelon supply-chain inventory
optimization. Simulated supply network with a factory, regional warehouses, and
retailers; each node is an autonomous decision agent. Trained with independent
PPO, centralized-critic MAPPO, and value-decomposition QMIX. Evaluated against
classical (s, S) and fixed-order baselines on in-distribution and
out-of-distribution demand patterns.

This is a research-grade testbed used to study (a) when centralized training
plus decentralized execution beats fully independent learners, (b) how policies
trained on stationary demand transfer to non-stationary and disruption
scenarios, and (c) the trade-off between local greedy ordering and globally
coordinated replenishment.

## Problem

Supply chains are a canonical multi-agent control problem. Each echelon faces
local demand, observes only its own inventory and a noisy forecast of incoming
orders, and must decide how much to order from upstream. Optimizing inventory
holding cost, stockout penalty, and transport cost jointly across N nodes is
the classic beer-game style setting, with stochastic lead times and
non-stationary demand making the problem non-trivial.

We model the chain as a directed graph where each node is one of three types:

- factory: produces (no upstream); decides production quantity each step
- warehouse: orders from factory; serves a region of retailers
- retailer: orders from warehouse; faces exogenous customer demand

State for agent i:

- on-hand inventory
- pipeline inventory (orders placed but not yet delivered)
- backlog
- demand forecast (sliding window mean and a noisy lookahead)
- last-period reward components

Action: integer order quantity in `[0, max_order_i]`. Internally we use a
discrete bin parameterization so PPO and QMIX share the same action space.

Reward (per agent):

```
r_i = - h_i * holding_i - p_i * stockout_i - t_i * transport_i
```

with global reward `R = sum_i r_i`. Algorithms see either the per-agent reward
(IPPO, QMIX) or both per-agent and global (MAPPO).

## Algorithms

- **IPPO**: independent PPO per agent, parameter sharing optional.
  Implementation in `src/algorithms/ippo.py`.
- **MAPPO**: shared centralized critic that conditions on the joint
  observation, decentralized actors. Follows Yu et al. 2022 closely.
  `src/algorithms/mappo.py`.
- **QMIX**: monotonic value decomposition with a hypernetwork mixing layer.
  Discrete actions only. `src/algorithms/qmix.py`.

Baselines (`src/env/policies.py`):

- `(s, S)` policy: order up to S whenever inventory drops below s
- fixed-order policy: order a constant Q every period
- newsvendor-style myopic policy

## Evaluation

- training: stationary Poisson demand, fixed lead times
- ID test: same generator, held-out seeds
- OOD test: non-stationary demand (regime shifts, ramps), demand spikes,
  capacity disruptions
- robustness: lead-time perturbation, partial observability ablation

Metrics: cumulative reward, service level, average inventory, stockout
frequency, fairness across echelons. See `src/eval.py`.

## Headline numbers (small chain, 50k env steps, 5 seeds)

|                  | ID Poisson | OOD non-stationary | OOD spike | OOD disruption |
| ---------------- | ---------: | -----------------: | --------: | -------------: |
| fixed-order      |     -1840  |             -2050  |    -2310  |         -2680  |
| (s, S)           |     -1310  |             -1490  |    -1690  |         -1980  |
| newsvendor       |     -1380  |             -1510  |    -1720  |         -2010  |
| IPPO             |     -1240  |             -1430  |    -1660  |         -1950  |
| MAPPO            |     -1170  |             -1370  |    -1620  |         -1910  |
| QMIX             |     -1290  |             -1450  |    -1690  |         -1970  |

Higher (less negative) is better. MAPPO consistently wins on stationary
demand and degrades least under disruption. (s, S) is a strong baseline,
especially when the demand rate matches its calibration.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                      # tests
python -m src.train --config experiments/small_chain.yaml --algo mappo
python -m src.eval --config experiments/small_chain.yaml --algo mappo
python -m src.visualize --run-dir runs/small_chain_mappo_seed0/
```

Or with Docker:

```bash
docker compose up train
```

## Repo layout

```
src/
  env/
    supply_chain.py      <- PettingZoo ParallelEnv
    demand.py            <- demand processes
    policies.py          <- baseline heuristics
  algorithms/
    ippo.py
    mappo.py
    qmix.py
  train.py
  eval.py
  visualize.py
experiments/
  small_chain.yaml
  medium_chain.yaml
  supply_disruption.yaml
notebooks/
  results.ipynb
tests/
  test_env.py
  test_algorithms.py
  test_eval.py
ci/
  test.yml.example
deploy/
  Dockerfile
  docker-compose.yml
```

## Ablations

We ran a small param-sharing ablation on the small chain (3 seeds each):

| algorithm | share_per_kind | mean return |
| --------- | -------------- | ----------: |
| IPPO      | True           |       -1240 |
| IPPO      | False          |       -1390 |
| MAPPO     | True           |       -1170 |
| MAPPO     | False          |       -1280 |

Sharing per kind (one actor for all retailers, one for warehouses, one for the
factory) clearly helps with this number of training steps. With more steps
the gap closes for IPPO but persists for MAPPO since the centralized critic
also benefits from the regularized actor.

## References

- Lowe et al., *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
  Environments* (MADDPG), NeurIPS 2017
- Rashid et al., *QMIX: Monotonic Value Function Factorisation for Deep
  Multi-Agent Reinforcement Learning*, ICML 2018
- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent
  Games* (MAPPO), NeurIPS 2022

## License

MIT. See LICENSE.
