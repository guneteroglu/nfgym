"""E6: the experiment the adaptivity premium forces us to run.

`solvers.best_constant_policy` measures J* - J(best fixed protocol) and finds it
small -- 0.6% of J* at eta = 0.8, at most 2.7% anywhere we swept.  Read straight,
that is an argument against the whole closed-loop premise: why run a sequential
learner when one well-chosen constant protocol recovers 99.4% of the optimum?

The answer is in the word *chosen*.  best_constant_policy is an oracle; it is
handed the subject's target (g*, b*, d*) and then picks the best action knowing
it.  A real system is not handed the target -- inferring it from the interaction
history is the whole clinical problem.  So the comparison that decides whether
any of this machinery earns its place is not

    adaptive learner   vs   oracle fixed protocol

but

    learner that must identify the subject   vs   oracle that is told.

This script runs it.  A fresh subject is drawn per seed, uniformly over the
4 x 3 x 2 = 24 (region, band, direction) targets, so nothing about the answer is
baked into the default configuration.  Offline data comes from the same uniform
random behaviour policy every learner sees.  Each learner then reads a *single
fixed protocol* off its fitted decomposition -- the argmax of the per-factor
credit -- and commits to it for the whole session.  Committing to a constant
protocol deliberately throws away the adaptivity premium, so the arms differ
only in how well they identify the subject, which is the quantity in question.

Arms:
  frd     ReturnDecomposer(factored=True).  Reads four per-factor credit vectors,
          12 numbers, and takes the argmax of each.
  rrd     ReturnDecomposer(factored=False).  One credit per joint action, 72
          numbers, argmax taken over actions.  Same estimator, same data, same
          ridge; the only difference is whether the action space is factored.
  fixed   the oracle of best_constant_policy, told the target.
  rand    the mean over all 72 constant protocols -- the floor a learner that
          has identified nothing would sit at.

Reported per n:
  hit3    fraction of seeds where (region, band, direction) are all recovered
  value   mean J of the committed protocol, as a fraction of J*
"""
import json, os, sys, time
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer
from nfgym.solvers import optimal, best_constant_policy, true_return

OUT = "e6_unknown_subject.jsonl"
SIZES = (25, 50, 100, 200, 400, 800, 1600)
SEEDS = tuple(range(1, 22))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add((r["n"], r["seed"]))

t0 = time.time()
total = len(SIZES) * len(SEEDS)

# Subject draw is a pure function of the seed, so a resumed run reconstructs the
# same 21 subjects without needing them cached.
def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))


_cache = {}


def solved(seed):
    if seed in _cache:
        return _cache[seed]
    g, b, d = subject(seed)
    cfg = Config(target_region=g, target_band=b, target_direction=d)
    P = build_kernel(cfg)
    _, _, J_star = optimal(cfg, P)
    _, J_fixed = best_constant_policy(cfg, P)
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    vals = np.array([true_return(cfg, P, np.full((T, nS), a, dtype=np.int64))
                     for a in range(nA)])
    _cache.clear()
    _cache[seed] = (cfg, P, J_star, J_fixed, vals, (g, b, d))
    return _cache[seed]


for n in SIZES:
    for seed in SEEDS:
        if (n, seed) in done:
            continue
        if time.time() - t0 > BUDGET:
            print("PARTIAL %d/%d" % (len(done), total))
            sys.exit(0)
        cfg, P, J_star, J_fixed, vals, tgt = solved(seed)
        tr = collect_trajectories(cfg, n_episodes=n, seed=1000 * seed + n, P=P)
        st = tr["states"].reshape(-1)

        m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=seed)
        pick = tuple(int(np.argmax(m.factor_credit(st, f)))
                     for f in cfg.action.factor_names)
        a_frd = cfg.action.encode(*pick)

        mm = ReturnDecomposer(cfg, factored=False).fit(tr, seed=seed)
        a_rrd = int(np.argmax(mm.factor_credit(st, "joint")))

        rec = {"n": n, "seed": seed, "target": list(tgt),
               "J_star": J_star, "J_fixed": J_fixed,
               "J_rand": float(vals.mean()),
               "frd_action": a_frd, "frd_value": float(vals[a_frd]),
               "frd_hit3": int(pick[:3] == tgt),
               "rrd_action": a_rrd, "rrd_value": float(vals[a_rrd]),
               "rrd_hit3": int(tuple(cfg.action.decode(a_rrd))[:3] == tgt)}
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done.add((n, seed))
print("COMPLETE %d/%d" % (len(done), total))
