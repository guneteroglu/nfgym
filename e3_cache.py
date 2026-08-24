"""Resumable driver for the Proposition 3 sweep.

The sweep is a few minutes of exact backward induction and the shell this runs
in is killed at 40 s, so results are appended to a JSONL and reruns skip what is
already there.  Nothing here changes the computation; it only lets it finish.
"""
import json, os, sys, time
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, downstream_regret, evaluate_recovery
from nfgym.solvers import optimal

OUT = "e3_cache.jsonl"
SIZES = (50, 100, 200, 400, 800, 1600)
SEEDS = tuple(range(1, 42))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["n"], r["seed"], r["factored"]))

cfg = Config()
P = build_kernel(cfg)
_P, _pi, J_star = optimal(cfg, P)
test = collect_trajectories(cfg, n_episodes=200, seed=9999, P=P)

t0 = time.time()
with open(OUT, "a") as fh:
    for n in SIZES:
        for seed in SEEDS:
            if all((n, seed, f) in done for f in (True, False)):
                continue
            if time.time() - t0 > BUDGET:
                print(f"stopped at n={n} seed={seed}; {len(done)}/{2*len(SIZES)*len(SEEDS)} done")
                raise SystemExit(0)
            train = collect_trajectories(cfg, n_episodes=n, seed=seed, P=P)
            for factored in (True, False):
                if (n, seed, factored) in done:
                    continue
                m = ReturnDecomposer(cfg, factored=factored).fit(train, seed=seed)
                rec = {"n": n, "seed": seed, "factored": factored,
                       "regret": downstream_regret(cfg, m, P, J_star=J_star)["regret"],
                       "r2": evaluate_recovery(cfg, m, test, P)["r2"],
                       "n_params": m.n_params}
                fh.write(json.dumps(rec) + "\n")
                done.add((n, seed, factored))
            fh.flush()
print(f"COMPLETE {len(done)}/{2*len(SIZES)*len(SEEDS)}")
