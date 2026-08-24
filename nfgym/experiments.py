"""The three experiments that carry the paper's claims.

E1  co-adaptive proxy drift      -> Proposition 4
E2  bandit-insufficiency threshold -> Proposition 5
E3  factored return decomposition  -> Proposition 3

Each one is a *falsifiable* prediction, not a demonstration: the propositions
say what the curves must look like, and the code either produces that shape or
the proposition is wrong.  Run them before writing the theory section, not after.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from .config import Config
from .dynamics import build_kernel, initial_distribution
from .env import collect_trajectories
from .frd import ReturnDecomposer, downstream_regret, evaluate_recovery
from .rewards import make_reward
from .solvers import (
    backward_induction,
    best_constant_policy,
    myopic_policy,
    optimal,
    true_return,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _ensure_out():
    os.makedirs(OUT, exist_ok=True)


def _write_csv(name, header, rows):
    _ensure_out()
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def mean_intensity(cfg: Config, P: np.ndarray, policy: np.ndarray) -> float:
    """Average stimulation intensity the policy actually applies.

    The diagnostic for Proposition 4: a policy corrupted by the measurement
    artifact does not fail randomly, it fails by driving harder and harder.
    """
    d = initial_distribution(cfg)
    nS = cfg.n_states
    intensities = np.array([cfg.action.decode(a)[3] for a in range(cfg.action.n_actions)])
    total = 0.0
    for t in range(cfg.horizon):
        a = policy[t]
        total += float(d.dot(intensities[a]))
        d = P[np.arange(nS), a, :].T.dot(d)
    return total / cfg.horizon


# --------------------------------------------------------------------- E1
def exp_proxy_drift(base: Config | None = None, sessions=range(0, 21, 2), verbose=True):
    """Policy bias vs session index, naive scalarised reward vs PBRS.

    Prediction (Proposition 4):
        regret(naive) is non-decreasing in k and strictly increases over some range;
        regret(pbrs)  is identically zero for every k.
    """
    base = base or Config()
    rows = []
    for k in sessions:
        cfg = base.replace(session=k)
        P = build_kernel(cfg)
        pi_star, _ = backward_induction(cfg, P, make_reward(cfg, "outcome"))
        J_star = true_return(cfg, P, pi_star)

        entry = [k, J_star]
        for scheme in ("naive", "pbrs"):
            pi, _ = backward_induction(cfg, P, make_reward(cfg, scheme))
            J = true_return(cfg, P, pi)
            entry += [J_star - J, float(np.mean(pi == pi_star)), mean_intensity(cfg, P, pi)]
        entry.append(mean_intensity(cfg, P, pi_star))
        rows.append(entry)

    header = ["session_k", "J_star",
              "regret_naive", "agree_naive", "intensity_naive",
              "regret_pbrs", "agree_pbrs", "intensity_pbrs",
              "intensity_star"]
    path = _write_csv("e1_proxy_drift.csv", header, rows)

    if verbose:
        print("\n=== E1  co-adaptive proxy drift (Proposition 4) ===")
        print(f"{'k':>3} {'J*':>8} {'regret(naive)':>14} {'regret(PBRS)':>13} "
              f"{'int(naive)':>11} {'int(*)':>7}")
        for r in rows:
            print(f"{r[0]:>3} {r[1]:>8.4f} {r[2]:>14.5f} {r[5]:>13.5f} "
                  f"{r[4]:>11.2f} {r[8]:>7.2f}")
        naive = [r[2] for r in rows]
        pbrs = [r[5] for r in rows]
        mono = all(b >= a - 1e-12 for a, b in zip(naive, naive[1:]))
        print(f"  naive regret non-decreasing in k : {mono}")
        print(f"  PBRS regret identically zero      : {max(abs(x) for x in pbrs) < 1e-12}")
    return header, rows, path


# --------------------------------------------------------------------- E2
def exp_bandit_gap(base: Config | None = None,
                   etas=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                   verbose=True):
    """Myopic (contextual-bandit) policy vs the best *fixed protocol*, as
    carryover grows.

    Prediction (Proposition 5, as restated after measuring it):
        regret(myopic) = 0 at eta = 0 and grows with eta.  The comparator that
        decides what that means is not a random policy but `best_constant_policy`
        -- one action applied in every state at every step, chosen knowing the
        subject's target.  The claim the sweep supports is the *inversion*: above
        some eta the contextual bandit is worse than using no context at all,
        because greedy optimisation overdrives intensity and pays for it in
        fatigue two steps later.

    The `regret_const` column is the adaptivity premium J* - J(fixed protocol),
    and it is the honest scale for everything else in this file: it is exactly
    zero for eta <= 0.5 and ~0.56% of J* at eta = 0.8.  Reporting the myopic
    column without it invites the reader to over-read how much sequential
    control buys in this environment -- which is the mistake this experiment
    originally made.
    """
    base = base or Config()
    rows = []
    for eta in etas:
        cfg = base.replace(eta=float(eta))
        P = build_kernel(cfg)
        R_true = make_reward(cfg, "outcome")
        pi_star, _ = backward_induction(cfg, P, R_true)
        pi_myopic = myopic_policy(cfg, P, R_true)
        J_star = true_return(cfg, P, pi_star)
        J_myopic = true_return(cfg, P, pi_myopic)
        _pi_const, J_const = best_constant_policy(cfg, P)
        regret = J_star - J_myopic
        regret_const = J_star - J_const
        rows.append([eta, J_star, J_myopic, regret,
                     regret / J_star if J_star else float("nan"),
                     J_const, regret_const,
                     regret_const / J_star if J_star else float("nan"),
                     float(np.mean(pi_myopic == pi_star))])

    header = ["eta", "J_star", "J_myopic", "regret_myopic", "relative_regret_myopic",
              "J_const", "regret_const", "relative_regret_const", "action_agreement"]
    path = _write_csv("e2_bandit_gap.csv", header, rows)

    if verbose:
        print("\n=== E2  greedy contextualisation vs none (Proposition 5) ===")
        print(f"{'eta':>5} {'J*':>8} {'J_myopic':>9} {'reg_myo':>9} {'rel':>7} "
              f"{'reg_const':>10} {'rel':>7} {'agree':>7}")
        for r in rows:
            print(f"{r[0]:>5.2f} {r[1]:>8.4f} {r[2]:>9.4f} {r[3]:>9.5f} "
                  f"{r[4]:>7.3f} {r[6]:>10.5f} {r[7]:>7.3f} {r[8]:>7.3f}")
        thr = [r for r in rows if r[4] > 0.05]
        print(f"  eta* (first eta with >5% relative myopic regret): "
              f"{thr[0][0] if thr else 'none in range'}")
        worse = [r[0] for r in rows if r[3] > r[6] + 1e-9]
        print(f"  greedy contextualisation is worse than the fixed protocol at "
              f"eta in {worse}")
        print("  adaptivity premium J* - J(fixed protocol) is the scale for all "
              "of the above")
    return header, rows, path


# --------------------------------------------------------------------- E3
def _iqm(xs):
    a = np.sort(np.asarray(xs, dtype=float))
    k = len(a) // 4
    core = a[k:len(a) - k] if len(a) >= 4 else a
    return float(core.mean())


def exp_frd(base: Config | None = None,
            sizes=(50, 100, 200, 400, 800, 1600), seeds=tuple(range(1, 12)),
            verbose=True):
    """FRD vs unstructured return decomposition.

    Predictions (Proposition 3 and its interpretability corollary):
        (a) FRD attains lower downstream regret than the unstructured baseline
            in the low-data regime, because 60 parameters can be estimated from
            a clinical number of sessions and 360 cannot;
        (b) that advantage does *not* persist indefinitely.  The full-match
            bonus omega_x is a conjunction of all three protocol factors and
            therefore lies outside the additive class, so the constraint is a
            genuine bias and the unstructured model should eventually overtake
            FRD.  The crossover sample size is the quantity of interest and is
            reported, not hidden -- including the fact that at omega_x = 0.15
            it was *not found* for n <= 1600, which is an unfulfilled
            prediction rather than a result;
        (c) FRD's region, band and direction credits peak at the true targets,
            with no post-hoc surrogate and therefore no fidelity gap.

    Aggregated by interquartile mean over seeds.  Downstream regret at small n
    varies by an order of magnitude across seeds, so a single-seed curve is a
    plot of the random number generator.  At n <= 100 the two models are not
    separable at 41 seeds under a paired sign test, so no winner is declared
    there; two earlier drafts declared one, in opposite directions.

    Everything here is measured against `best_constant_policy`, because "lower
    regret than the other decomposition" is not by itself a clinically
    meaningful statement.  The question that is meaningful -- and the one the
    printed n_beat lines answer -- is how many sessions each model needs before
    the policy it induces is worth more than committing to the best fixed
    protocol.
    """
    base = base or Config()
    P = build_kernel(base)
    _P, _pi_star, J_star = optimal(base, P)
    _pi_const, J_const = best_constant_policy(base, P)
    const_regret = J_star - J_const
    test = collect_trajectories(base, n_episodes=200, seed=9999, P=P)
    rows = []
    models = {}
    for n in sizes:
        entry = [n]
        for factored in (True, False):
            regs, r2s, npar = [], [], 0
            for seed in seeds:
                train = collect_trajectories(base, n_episodes=n, seed=seed, P=P)
                model = ReturnDecomposer(base, factored=factored).fit(train, seed=seed)
                res = evaluate_recovery(base, model, test, P)
                regs.append(downstream_regret(base, model, P, J_star=J_star)["regret"])
                r2s.append(res["r2"])
                npar = res["n_params"]
                if seed == seeds[0]:
                    models[(n, factored)] = model
            entry += [_iqm(regs), max(regs), _iqm(r2s), npar]
        rows.append(entry)

    header = ["n_episodes",
              "frd_regret", "frd_regret_worst", "frd_r2", "frd_params",
              "rrd_regret", "rrd_regret_worst", "rrd_r2", "rrd_params"]
    path = _write_csv("e3_frd_recovery.csv", header, rows)

    # Factor credit from the largest FRD model, evaluated on the behaviour
    # distribution.  Averaging psi uniformly over the whole state space weights
    # extrapolation regions as heavily as the data and can flip the argmax --
    # see ReturnDecomposer.factor_credit.
    big = models[(sizes[-1], True)]
    eval_states = test["states"].reshape(-1)
    credit_rows = []
    credits = {}
    for factor in base.action.factor_names:
        c = big.factor_credit(eval_states, factor)
        credits[factor] = c
        credit_rows.append([factor] + [f"{v:.6f}" for v in c])
    _write_csv("e3_factor_credit.csv", ["factor", "v0", "v1", "v2", "v3"], credit_rows)

    if verbose:
        print("\n=== E3  factored return decomposition (Proposition 3) ===")
        print("  primary metric is downstream regret; R2 is a secondary diagnostic")
        print(f"  IQM over {len(seeds)} seeds")
        print(f"{'n_traj':>7} {'FRD reg':>9} {'FRD max':>9} {'RRD reg':>9} "
              f"{'RRD max':>9} {'FRD R2':>8} {'RRD R2':>8}")
        for r in rows:
            print(f"{r[0]:>7} {r[1]:>9.5f} {r[2]:>9.5f} {r[5]:>9.5f} "
                  f"{r[6]:>9.5f} {r[3]:>8.3f} {r[7]:>8.3f}")
        # Only look for the crossover where the two models are actually
        # separable.  At n <= 100 a paired sign test over 41 seeds returns
        # p = 0.35 and p = 1.00, so whichever model "wins" there is a property
        # of the seed set; two earlier drafts reported a winner at n = 100, in
        # opposite directions, from eleven seeds.
        cross = next((r[0] for r in rows if r[0] >= 200 and r[5] < r[1]), None)
        print(f"  crossover (n >= 200 only): unstructured RRD first wins at n = "
              f"{cross if cross is not None else 'not found in range'}")
        print("    n <= 100 excluded: the models are not separable there under "
              "a paired test")
        print(f"  best fixed protocol (oracle): regret {const_regret:.5f} "
              f"= {100 * const_regret / J_star:.2f}% of J* = {J_star:.4f}")
        for label, col in (("FRD", 1), ("RRD", 5)):
            n_beat = next((r[0] for r in rows if r[col] < const_regret), None)
            print(f"  {label} first beats the fixed protocol at n = "
                  f"{n_beat if n_beat is not None else 'never in range'}")
        print("  centered factor credit (the explanation object):")
        for cr in credit_rows:
            print(f"    {cr[0]:>10}: " + "  ".join(cr[1:]))
        print(f"  argmax region credit = {int(np.argmax(credits['region']))}  "
              f"(true target region = {base.target_region})")
        print(f"  argmax band   credit = {int(np.argmax(credits['band']))}  "
              f"(true target band   = {base.target_band})")
        print(f"  argmax dir    credit = {int(np.argmax(credits['direction']))}  "
              f"(true target dir    = {base.target_direction})")
    return header, rows, path


def run_all(verbose=True):
    _ensure_out()
    exp_proxy_drift(verbose=verbose)
    exp_bandit_gap(verbose=verbose)
    exp_frd(verbose=verbose)
    if verbose:
        print(f"\nCSV output written to: {OUT}")
