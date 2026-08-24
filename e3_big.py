"""E3 repeated at a larger action space, to test whether the double-descent
reading of Section III-C is a property of the models or of one parametrisation.

Default NF-Gym:  |A| = 4*3*2*3 = 72,  sum|A_i| = 12  ->  FRD p = 60,  RRD p = 360
This sweep:      |A| = 6*4*2*3 = 144, sum|A_i| = 15  ->  FRD p = 75,  RRD p = 720

The parameter counts are d*sum|A_i| and d*prod|A_i| with d = 5 state features, so
FRD's interpolation threshold moves by a quarter while RRD's doubles.  If the
peaks track the parameter counts in the new configuration too, the claim is about
the models; if they do not, it was about the original numbers.

Resumable: appends one JSON record per (n, seed, model) so the run survives being
killed.  Pass a wall-clock budget in seconds as argv[1].
"""
import json, os, sys, time
from nfgym.config import Config, ActionSpec
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, downstream_regret
from nfgym.solvers import optimal

OUT = "e3_big.jsonl"
SIZES = (15, 25, 40, 60, 75, 100, 140, 200, 300, 400, 600, 720, 900, 1200, 1600)
SEEDS = tuple(range(1, 42))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["n"], r["seed"], r["factored"]))

cfg = Config(action=ActionSpec(n_region=6, n_band=4, n_direction=2, n_intensity=3))
P = build_kernel(cfg)
_, _, J_star = optimal(cfg, P)

t0 = time.time()
total = len(SIZES) * len(SEEDS) * 2
for n in SIZES:
    for seed in SEEDS:
        if all((n, seed, f) in done for f in (True, False)):
            continue
        if time.time() - t0 > BUDGET:
            print(f"PARTIAL {len(done)}/{total}")
            sys.exit(0)
        train = collect_trajectories(cfg, n_episodes=n, seed=seed, P=P)
        for factored in (True, False):
            if (n, seed, factored) in done:
                continue
            m = ReturnDecomposer(cfg, factored=factored).fit(train, seed=seed)
            rec = {"n": n, "seed": seed, "factored": factored,
                   "regret": downstream_regret(cfg, m, P, J_star=J_star)["regret"],
                   "n_params": m.n_params}
            with open(OUT, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            done.add((n, seed, factored))
print(f"COMPLETE {len(done)}/{total}  J_star={J_star:.4f}")
