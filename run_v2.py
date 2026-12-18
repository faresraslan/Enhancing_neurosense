"""
run_v2.py - staged experiment for the improved extension (Ext-v2: passive overhearing + probing + confidence).
Harder environment: 20% of nodes attacked, attack events every 6 rounds.
Rounds actually run for the paper: NS-oracle, Ext-v1, Ext-v2 and heuristics in round 2 (earlier 10-feature version of this file,
same environment and seeds); NS-noisyIDS and Ext-v3 in round 3 with --only NS-noisyIDS Ext-v3. aggregate_v3.py merges both.

  python run_v2.py train --seed 0 --episodes 25      # trains the 3 RL agents, saves to models_v2/
  python run_v2.py eval  --seeds 0 1 --episodes 4    # evaluates all methods, saves results_v2/eval_seed*.csv
  python aggregate_v2.py                             # tables + paired tests
"""
import argparse
import dataclasses
import os
import time

import numpy as np
import pandas as pd
import torch

from dqn import DQNAgent
from wsn_sim import Config, run_episode, min_hop, trust_greedy

RL_ALL = {
    "NS-oracle": dict(kind="rl", risk="oracle", adaptive=False, lam=0.0),
    "NS-noisyIDS": dict(kind="rl", risk="noisy", adaptive=False, lam=0.0),
    "Ext-v1": dict(kind="rl", risk="est", adaptive=True, lam=0.1),
    "Ext-v2": dict(kind="rl", risk="est", adaptive=True, lam=0.1, passive=True, probe=True, conf=True),
    "Ext-v3": dict(kind="rl", risk="est", adaptive=True, lam=0.1, passive=True, conf=True, raw=True),
}
HEUR_ALL = {
    "MinHop": dict(kind="heur", risk="est", fn=min_hop),
    "TrustGreedy": dict(kind="heur", risk="est", fn=trust_greedy),
    "TrustGreedy+evidence": dict(kind="heur", risk="est", fn=trust_greedy, passive=True),
}
RL, HEUR = dict(RL_ALL), dict(HEUR_ALL)  # narrowed by --only in main()
SCEN = ["none", "single", "ddos", "deception", "mixed"]
METRICS = ["pdr", "energy", "delay_ms", "fnd", "exposure", "affected", "dr", "fpr"]
BASE = Config(n_nodes=30, rounds=25, attack_frac=0.2, attack_period=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--models", default="models_v3")
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--only", nargs="+", default=None, help="subset of methods (default: all)")
    a = ap.parse_args()
    if a.only:
        RL.clear(); HEUR.clear()
        RL.update({k: v for k, v in RL_ALL.items() if k in a.only})
        HEUR.update({k: v for k, v in HEUR_ALL.items() if k in a.only})
    os.makedirs(a.models, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    types = ["mixed", "single", "ddos", "deception"]
    t0 = time.time()
    if a.stage == "train":
        for name, spec in RL.items():
            if os.path.exists(f"{a.models}/{name}_s{a.seed}.pt"):
                continue  # resume
            ag = DQNAgent(BASE.max_cand, seed=a.seed, eps_steps=max(2000, int(0.6 * a.episodes * 30 * 25 * 2)))
            for ep in range(a.episodes):
                cfg = dataclasses.replace(BASE, attack_type=types[ep % 4])
                run_episode(cfg, 1000 * a.seed + ep, spec, agent=ag, learn=True)
            torch.save(ag.q.state_dict(), f"{a.models}/{name}_s{a.seed}.pt")
            print(f"seed {a.seed} trained {name} eps={ag.eps:.2f} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for seed in a.seeds:
            agents = {}
            for name in RL:
                ag = DQNAgent(BASE.max_cand, seed=seed)
                ag.q.load_state_dict(torch.load(f"{a.models}/{name}_s{seed}.pt"))
                agents[name] = ag
            rows = []
            for sc in SCEN:
                cfg = dataclasses.replace(BASE, attack_type=sc)
                for name, spec in {**RL, **HEUR}.items():
                    res = [run_episode(cfg, 10_000_000 + 100 * seed + ep, spec, agent=agents.get(name), learn=False)
                           for ep in range(a.episodes)]
                    m = {k: float(np.nanmean([r[k] for r in res])) if not np.all(np.isnan([r[k] for r in res])) else np.nan
                         for k in METRICS}
                    rows.append(dict(seed=seed, scenario=sc, method=name, **m))
            pd.DataFrame(rows).to_csv(f"{a.out}/eval_seed{seed}.csv", index=False)
            print(f"seed {seed} evaluated ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
