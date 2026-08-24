"""Paired FRD vs RRD diagnostic: same seed -> same training set for both models.

The question is whether the unstructured baseline genuinely beats FRD at n = 50
and n = 100, or whether eleven seeds were not enough to tell.  Paired sign test,
because the two models see identical data and the seed-to-seed variation is an
order of magnitude larger than the gap being measured.
"""
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, downstream_regret
from nfgym.solvers import optimal


def _iqm(xs):
    a = np.sort(np.asarray(xs, float))
    k = len(a) // 4
    core = a[k:len(a) - k] if len(a) >= 4 else a
    return float(core.mean())


cfg = Config()
P = build_kernel(cfg)
_P, _pi, J_star = optimal(cfg, P)
seeds = tuple(range(1, 42))          # 41 seeds
import sys
sizes = tuple(int(x) for x in sys.argv[1:])

print(f"J* = {J_star:.4f}   seeds = {len(seeds)}")
print(f"{'n':>6} {'FRD iqm':>9} {'RRD iqm':>9} {'FRD med':>9} {'RRD med':>9} "
      f"{'FRD p90':>9} {'RRD p90':>9} {'FRD<RRD':>9} {'p(sign)':>9}")

from math import comb
for n in sizes:
    f, r = [], []
    for seed in seeds:
        train = collect_trajectories(cfg, n_episodes=n, seed=seed, P=P)
        for factored, sink in ((True, f), (False, r)):
            m = ReturnDecomposer(cfg, factored=factored).fit(train, seed=seed)
            sink.append(downstream_regret(cfg, m, P, J_star=J_star)["regret"])
    f, r = np.array(f), np.array(r)
    wins = int(np.sum(f < r))
    N = len(seeds)
    # two-sided sign test
    k = min(wins, N - wins)
    p = 2 * sum(comb(N, i) for i in range(k + 1)) / 2 ** N
    print(f"{n:>6} {_iqm(f):>9.5f} {_iqm(r):>9.5f} {np.median(f):>9.5f} "
          f"{np.median(r):>9.5f} {np.percentile(f, 90):>9.5f} "
          f"{np.percentile(r, 90):>9.5f} {wins:>4}/{N:<4} {min(p,1.0):>9.4f}")
