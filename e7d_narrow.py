"""H4: FRD narrows, the unstructured model chooses.

H1, H2 and H3 all failed, and the gate probe ruled out the explanation the paper
had.  What is left is structural: intensity's value depends on the other action
factors, and the additive class cannot represent action-by-action dependence --
that restriction is exactly what buys FRD its sample efficiency.  So the repair
should not try to make the additive model answer a question additivity forbids.

FRD's demonstrated strength is identification: it recovers (region, band,
direction) from 25 episodes, cutting 72 candidate protocols to 3.  The
unstructured estimator's demonstrated weakness is sample efficiency over 72
actions.  Compose them: take the anatomical triple from FRD and pick intensity
by the unstructured per-action credit restricted to those 3 actions.  The
unstructured model is allowed to be action-by-action dependent, and it is being
asked to rank 3 things instead of 72.
"""
import json, os, sys, time, collections
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer
from nfgym.solvers import optimal, true_return

OUT = "e7d_narrow.jsonl"
SIZES = (25, 50, 100, 200, 400, 800, 1600)
SEEDS = tuple(range(1, 22))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0

def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r["n"], r["seed"]))
t0 = time.time(); _cache = {}

def solved(seed):
    if seed in _cache: return _cache[seed]
    g, b, d = subject(seed)
    cfg = Config(target_region=g, target_band=b, target_direction=d)
    P = build_kernel(cfg); _, _, J_star = optimal(cfg, P)
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    vals = np.array([true_return(cfg, P, np.full((T, nS), a, dtype=np.int64))
                     for a in range(nA)])
    _cache.clear(); _cache[seed] = (cfg, P, J_star, vals, (g, b, d))
    return _cache[seed]

for n in SIZES:
    for seed in SEEDS:
        if (n, seed) in done: continue
        if time.time() - t0 > BUDGET: print("PARTIAL %d" % len(done)); sys.exit(0)
        cfg, P, J_star, vals, tgt = solved(seed)
        tr = collect_trajectories(cfg, n_episodes=n, seed=1000 * seed + n, P=P)
        st = tr["states"].reshape(-1); nI = cfg.action.n_intensity
        m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=seed)
        anat = tuple(int(np.argmax(m.factor_credit(st, f)))
                     for f in ("region", "band", "direction"))
        p_frd = int(np.argmax(m.factor_credit(st, "intensity")))
        mm = ReturnDecomposer(cfg, factored=False).fit(tr, seed=seed)
        joint = mm.factor_credit(st, "joint")
        cand = [cfg.action.encode(*anat, p) for p in range(nI)]
        p_h4 = int(np.argmax([joint[a] for a in cand]))
        rec = {"n": n, "seed": seed, "hit3": int(anat == tgt), "J_star": J_star,
               "frd_value": float(vals[cfg.action.encode(*anat, p_frd)]),
               "h4_value": float(vals[cfg.action.encode(*anat, p_h4)]),
               "rrd_value": float(vals[int(np.argmax(joint))]),
               "h4_p": p_h4, "frd_p": p_frd,
               "best_p": int(cfg.action.decode(int(np.argmax(vals)))[3]),
               "J_best": float(vals.max())}
        with open(OUT, "a") as fh: fh.write(json.dumps(rec) + "\n")
        done.add((n, seed))
print("COMPLETE %d" % len(done))
