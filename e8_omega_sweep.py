"""E8 -- how much misspecification can the additive constraint absorb?

This is the experiment the README listed as open: `omega_x` is the full-match
bonus `omega_x * 1[h == 3]`, a pure conjunction of region, band and direction,
and it is therefore *exactly* the part of the return that lies outside FRD's
additively factored class.  It is the dial that sets how badly FRD is
misspecified, so the FRD/RRD crossover sample size should be a function of it.

At the paper's default `omega_x = 0.15` the crossover was not found for
n <= 1600.  Two readings were left open: either it lies further out, or the
misspecification is too mild to produce one at all.  Sweeping `omega_x` settles
which, and turns "how much bias can this constraint absorb before it stops
paying?" from a caveat into a measurement.

Registered predictions, written before running:

  P1  The crossover sample size n_x(omega_x) is finite and decreasing in
      omega_x.  More conjunction outside the additive class means less bias the
      constraint can absorb, so the unstructured model should overtake sooner.
  P2  At omega_x = 0 the additive class contains the truth of the h-channel,
      FRD is unbiased there, and no crossover should exist at any n in range.
  P3  FRD's small-n advantage survives the sweep: whatever omega_x, the
      unstructured model's 360 parameters still cannot be fitted from tens of
      trajectories, so FRD should lead at n = 50 for every omega_x.

A contradicting number falsifies the corresponding prediction and is reported
as such rather than tuned away, which is the convention the rest of the
benchmark follows.

Output: results/e8_omega_sweep.csv     aggregate curve per (omega_x, n)
        results/e8_omega_perseed.csv   per-seed regrets, for the paired tests
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, downstream_regret, evaluate_recovery
from nfgym.solvers import best_constant_policy, optimal

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

OMEGAS = (0.0, 0.15, 0.30, 0.60, 1.00, 1.50)
SIZES = (50, 100, 200, 400, 800, 1600)
SEEDS = tuple(range(1, 22))


def iqm(xs):
    a = np.sort(np.asarray(xs, dtype=float))
    k = len(a) // 4
    core = a[k:len(a) - k] if len(a) >= 4 else a
    return float(core.mean())


def sign_test(a, b):
    """Two-sided exact binomial sign test on paired samples; ties dropped.

    Returns (wins_for_a, n_effective, p).  `a` and `b` are paired losses, so a
    'win for a' is a[i] < b[i].
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    nz = d[d != 0]
    n = len(nz)
    if n == 0:
        return 0, 0, 1.0
    w = int((nz > 0).sum())
    # exact two-sided binomial p at q = 0.5
    from math import comb
    tail = sum(comb(n, k) for k in range(0, min(w, n - w) + 1))
    p = min(1.0, 2.0 * tail / (2.0 ** n))
    return w, n, p


def main():
    quick = "--quick" in sys.argv
    omegas = (0.0, 0.60) if quick else OMEGAS
    sizes = (50, 200) if quick else SIZES
    seeds = tuple(range(1, 4)) if quick else SEEDS

    os.makedirs(OUT, exist_ok=True)
    rows, per_seed = [], []
    t0 = time.time()

    for wx in omegas:
        base = Config(omega_x=float(wx))
        P = build_kernel(base)
        _P, _pi, J_star = optimal(base, P)
        _pc, J_const = best_constant_policy(base, P)
        const_regret = J_star - J_const
        test = collect_trajectories(base, n_episodes=200, seed=9999, P=P)

        for n in sizes:
            got = {}
            for factored in (True, False):
                regs, r2s, npar = [], [], 0
                for seed in seeds:
                    train = collect_trajectories(base, n_episodes=n, seed=seed, P=P)
                    model = ReturnDecomposer(base, factored=factored).fit(train, seed=seed)
                    res = evaluate_recovery(base, model, test, P)
                    regs.append(downstream_regret(base, model, P, J_star=J_star)["regret"])
                    r2s.append(res["r2"])
                    npar = res["n_params"]
                got[factored] = (regs, r2s, npar)

            f_regs, f_r2, f_np = got[True]
            u_regs, u_r2, u_np = got[False]
            w, ne, p = sign_test(f_regs, u_regs)

            rows.append([wx, n, J_star, const_regret, const_regret / J_star,
                         iqm(f_regs), iqm(u_regs), iqm(f_r2), iqm(u_r2),
                         f_np, u_np, w, ne, p])
            for s, fr, ur in zip(seeds, f_regs, u_regs):
                per_seed.append([wx, n, s, fr, ur])

            print(f"  omega_x={wx:<5} n={n:<5} FRD {iqm(f_regs):.5f}  "
                  f"RRD {iqm(u_regs):.5f}  sign {w}/{ne} p={p:.3g}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    with open(os.path.join(OUT, "e8_omega_sweep.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["omega_x", "n_episodes", "J_star", "const_regret",
                      "const_regret_rel", "frd_regret_iqm", "rrd_regret_iqm",
                      "frd_r2_iqm", "rrd_r2_iqm", "frd_params", "rrd_params",
                      "frd_wins", "n_paired", "sign_p"])
        wtr.writerows(rows)
    with open(os.path.join(OUT, "e8_omega_perseed.csv"), "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["omega_x", "n_episodes", "seed", "frd_regret", "rrd_regret"])
        wtr.writerows(per_seed)

    # ---- the answer the experiment exists for -------------------------------
    print("\n=== E8  crossover as a function of misspecification ===")
    n_lo, n_hi = sizes[0], sizes[-1]
    print(f"{'omega_x':>8} {'n_x':>18} {f'FRD@{n_lo}':>9} {f'RRD@{n_lo}':>9} "
          f"{f'FRD@{n_hi}':>10} {f'RRD@{n_hi}':>10}")
    for wx in omegas:
        sub = [r for r in rows if r[0] == wx]
        # crossover: smallest n at which the unstructured model wins AND the
        # paired sign test is at least nominally significant.  Requiring the
        # test is what stopped two earlier drafts of E3 reporting noise.
        nx = next((r[1] for r in sub if r[6] < r[5] and r[13] < 0.05), None)
        nx_iqm = next((r[1] for r in sub if r[6] < r[5]), None)
        first = sub[0]
        last = sub[-1]
        label = (f"{nx}" if nx is not None else
                 (f"{nx_iqm} (IQM only)" if nx_iqm is not None else "none in range"))
        print(f"{wx:>8} {label:>18} {first[5]:>9.5f} {first[6]:>9.5f} "
              f"{last[5]:>10.5f} {last[6]:>10.5f}")
    print("\n  n_x = smallest n where the unstructured model has lower IQM regret")
    print("        *and* wins the paired sign test at p < 0.05")
    print(f"  seeds {len(seeds)}, sizes {sizes}")
    print(f"  total {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
