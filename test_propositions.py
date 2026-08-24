"""Numerical checks of the claims the paper makes.

These are not unit tests of the code so much as tests of the *propositions*.
Each one states a claim from the methodology document and either confirms it in
the exact tabular setting or fails loudly.  Run them before drafting the theory
section: a proposition that does not survive its own simulator will not survive
a reviewer.

    python test_propositions.py
"""

from __future__ import annotations

import sys

import numpy as np

from nfgym.config import Config
from nfgym.dynamics import build_kernel, measured_proxy
from nfgym.env import NeurofeedbackEnv, collect_trajectories
from nfgym.frd import (
    ReturnDecomposer,
    downstream_regret,
    evaluate_recovery,
    return_r2,
)
from nfgym.rewards import NaiveReward, OutcomeReward, PBRSReward
from nfgym.solvers import (
    backward_induction,
    best_constant_policy,
    myopic_policy,
    optimal,
    true_return,
)

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  -- {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
def test_kernel():
    print("\n[0] environment sanity")
    cfg = Config()
    P = build_kernel(cfg)
    check("transition kernel normalised", np.allclose(P.sum(axis=2), 1.0))
    check("kernel shape", P.shape == (cfg.n_states, cfg.action.n_actions, cfg.n_states),
          str(P.shape))

    env = NeurofeedbackEnv(cfg, reward_mode="sparse", seed=0)
    obs, _ = env.reset(seed=0)
    check("observation dimension", obs.shape == (env.obs_dim,), str(obs.shape))
    total, steps = 0.0, 0
    done = False
    rng = np.random.default_rng(0)
    while not done:
        obs, r, done, _, info = env.step(int(rng.integers(cfg.action.n_actions)))
        total += r
        steps += 1
    check("episode length equals horizon", steps == cfg.horizon, f"{steps}")
    check("sparse reward paid once at the end", abs(total - info["outcome"]) < 1e-9)


# ---------------------------------------------------------------------------
def test_proposition_1():
    """Policy invariance of potential-based shaping (Ng, Harada & Russell 1999)."""
    print("\n[1] Proposition 1 -- PBRS is policy-invariant")
    for k in (0, 5, 10, 20):
        cfg = Config(session=k)
        P, pi_star, J_star = optimal(cfg)
        pi_pbrs, _ = backward_induction(cfg, P, PBRSReward(cfg))
        J_pbrs = true_return(cfg, P, pi_pbrs)
        check(f"k={k:>2}: J_true(pi_PBRS) == J_true(pi*)", abs(J_pbrs - J_star) < 1e-12,
              f"gap={J_star - J_pbrs:.3e}")

    # The convention matters: drop the zero terminal potential and invariance
    # should break for a non-trivial potential.
    cfg = Config(session=20)
    P, _pi_star, J_star = optimal(cfg)
    pi_bad, _ = backward_induction(cfg, P, PBRSReward(cfg, zero_terminal_potential=False))
    J_bad = true_return(cfg, P, pi_bad)
    # The effect is small by construction -- only the final action is distorted,
    # since the leaked term is gamma^T * Phi(s_T) -- so it is printed in
    # scientific notation.  Small and nonzero is the point: a bias that is
    # exactly zero in every other scheme here is not zero in this one.
    check("invariance breaks without Phi(absorbing)=0", J_bad < J_star - 1e-9,
          f"regret={J_star - J_bad:.3e}")


# ---------------------------------------------------------------------------
def test_proposition_4():
    """Co-adaptive proxy drift: naive bias grows with session, PBRS bias stays zero."""
    print("\n[4] Proposition 4 -- co-adaptive proxy drift")
    base = Config()
    naive_regret, pbrs_regret, naive_intensity = [], [], []
    from nfgym.experiments import mean_intensity

    for k in range(0, 21, 2):
        cfg = base.replace(session=k)
        P, pi_star, J_star = optimal(cfg)
        pi_n, _ = backward_induction(cfg, P, NaiveReward(cfg))
        pi_p, _ = backward_induction(cfg, P, PBRSReward(cfg))
        naive_regret.append(J_star - true_return(cfg, P, pi_n))
        pbrs_regret.append(J_star - true_return(cfg, P, pi_p))
        naive_intensity.append(mean_intensity(cfg, P, pi_n))

    mono = all(b >= a - 1e-12 for a, b in zip(naive_regret, naive_regret[1:]))
    check("naive regret is zero at k=0 (proxy uncontaminated)",
          abs(naive_regret[0]) < 1e-12, f"{naive_regret[0]:.3e}")
    check("naive regret non-decreasing in k", mono,
          " -> ".join(f"{r:.4f}" for r in naive_regret))
    check("naive regret strictly grows somewhere",
          naive_regret[-1] > naive_regret[0] + 1e-6,
          f"{naive_regret[0]:.5f} -> {naive_regret[-1]:.5f}")
    check("PBRS regret identically zero", max(abs(r) for r in pbrs_regret) < 1e-12)
    check("failure mode is escalating intensity",
          naive_intensity[-1] >= naive_intensity[0] - 1e-9,
          " -> ".join(f"{v:.2f}" for v in naive_intensity))


# ---------------------------------------------------------------------------
def test_proposition_5():
    """Bandit insufficiency -- restated, because the first version overclaimed.

    The myopic comparator is a *contextual* bandit: greedy, per state, on the
    immediate outcome.  Its regret is zero at eta = 0 by construction and grows
    with eta, and that much is what the proposition originally asserted.

    Adding the non-contextual comparator -- one fixed action everywhere, chosen
    by an oracle -- changes what the numbers mean.  At eta = 0.8 the contextual
    bandit loses 8.8% of J* while the fixed protocol loses 0.6%.  So this
    benchmark does not show that a bandit reduction is expensive; it shows
    something narrower and more interesting, that *acting greedily on the
    context is worse than ignoring the context*.  The reason is that greedy
    optimisation of the immediate outcome overdrives intensity and pays for it
    in fatigue two steps later, a trap a fixed protocol cannot fall into.

    Stating it the old way would have invited exactly the objection this
    baseline raises, from a reviewer rather than from us.
    """
    print("\n[5] Proposition 5 -- greedy contextualisation vs no contextualisation")
    base = Config()
    etas = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    regrets, const_regrets, rel = [], [], []
    for eta in etas:
        cfg = base.replace(eta=eta)
        P, pi_star, J_star = optimal(cfg)
        pi_m = myopic_policy(cfg, P, OutcomeReward(cfg))
        reg = J_star - true_return(cfg, P, pi_m)
        _pi_c, J_c = best_constant_policy(cfg, P)
        regrets.append(reg)
        const_regrets.append(J_star - J_c)
        rel.append(reg / J_star if J_star else float("nan"))

    print(f"    {'eta':>5} {'regret(contextual)':>19} {'regret(fixed)':>14}")
    for eta, r, c in zip(etas, regrets, const_regrets):
        print(f"    {eta:>5.2f} {r:>19.5f} {c:>14.5f}")

    check("myopic is optimal at eta=0", abs(regrets[0]) < 1e-12, f"{regrets[0]:.3e}")
    check("myopic regret grows with eta", regrets[-1] > regrets[0] + 1e-6,
          " -> ".join(f"{r:.4f}" for r in regrets))
    thresh = next((e for e, r in zip(etas, rel) if r > 0.05), None)
    check("a threshold eta* exists in [0, 0.95]", thresh is not None, f"eta* ~ {thresh}")
    worse = [e for e, r, c in zip(etas, regrets, const_regrets) if r > c + 1e-9]
    check("above the threshold, greedy contextualisation is worse than none",
          bool(worse), f"contextual loses to the fixed protocol at eta in {worse}")


# ---------------------------------------------------------------------------
def _iqm(xs):
    """Interquartile mean.  The paper's own protocol asks for it, and the FRD
    regret column is visibly seed-dominated, so a single-seed assertion here
    would be a coin flip dressed up as a result."""
    a = np.sort(np.asarray(xs, dtype=float))
    k = len(a) // 4
    core = a[k:len(a) - k] if len(a) >= 4 else a
    return float(core.mean())


def test_proposition_3(seeds=tuple(range(1, 42))):
    """FRD: the additive bias buys sample efficiency, and the credit localises.

    Two claims, each tested where it actually lives.

    (a) Sample efficiency, and specifically *reliability*.  FRD carries
        sum_j n_j * d = 60 parameters against the unstructured baseline's
        |A| * d = 360.  The regression is on trajectory sums -- one equation per
        episode -- so each model is underdetermined below n = p and passes
        through an interpolation threshold at n ~ p.  Both peaks are inside the
        swept range and each sits where its own parameter count predicts:
        measured over 41 seeds, the unstructured model's regret peaks at n = 400
        (0.154, against 0.031 at n = 200 and 0.022 at n = 800) and FRD's peaks
        at n ~ 50 (0.192, against 0.018 at n = 25 and 0.027 at n = 140).  That
        is what the additive constraint actually buys: not a uniformly lower
        curve, but the *relocation of the interpolation catastrophe out of the
        clinical sample-size range*.  A benchmark with 50-400 sessions lands on
        the unstructured model's peak and past FRD's.

        Extended sweep, 41 seeds, IQM downstream regret:
            n      15     25     40     50     60     90    140    200    400     800   1600
            FRD  0.021  0.018  0.169  0.192  0.134  0.063  0.027  0.022  0.009  0.005  0.003
            RRD  0.521  0.300  0.200  0.158  0.128  0.081  0.031  0.039  0.154  0.022  0.011

    (b) Credit localisation, evaluated on states drawn from the behaviour
        distribution, for the reason given in `ReturnDecomposer.factor_credit`.

    Everything is aggregated over seeds by interquartile mean, with the
    seed-wise maximum reported alongside.  An earlier single-seed version
    produced an FRD regret column of 0.287, 0.335, 0.052, 0.338, 0.012 --
    non-monotone in n by a factor of thirty, i.e. reporting sampling noise --
    and an eleven-seed version was still noisy enough to reverse the sign of the
    comparison at n = 100.
    """
    print("\n[3] Proposition 3 -- factored return decomposition")
    cfg = Config()
    P = build_kernel(cfg)
    _P, _pi_star, J_star = optimal(cfg, P)
    test = collect_trajectories(cfg, n_episodes=200, seed=9999, P=P)

    sizes = (50, 100, 200, 400, 800, 1600)
    curve, models = {}, {}
    for n in sizes:
        acc = {"frd": {"regret": [], "r2": []}, "rrd": {"regret": [], "r2": []}}
        for seed in seeds:
            train = collect_trajectories(cfg, n_episodes=n, seed=seed, P=P)
            for factored in (True, False):
                key = "frd" if factored else "rrd"
                model = ReturnDecomposer(cfg, factored=factored).fit(train, seed=seed)
                if seed == seeds[0]:
                    models[(n, factored)] = model
                acc[key]["regret"].append(
                    downstream_regret(cfg, model, P, J_star=J_star)["regret"])
                acc[key]["r2"].append(evaluate_recovery(cfg, model, test, P)["r2"])
        curve[n] = {k: {"regret": _iqm(d["regret"]), "r2": _iqm(d["r2"]),
                        "worst": max(d["regret"])}
                    for k, d in acc.items()}

    print(f"    IQM over {len(seeds)} seeds; 'max' is the worst seed")
    print(f"    {'n':>6} {'FRD reg':>9} {'FRD max':>9} {'RRD reg':>9} {'RRD max':>9} "
          f"{'FRD R2':>8} {'RRD R2':>8}")
    for n in sizes:
        r = curve[n]
        print(f"    {n:>6} {r['frd']['regret']:>9.5f} {r['frd']['worst']:>9.5f} "
              f"{r['rrd']['regret']:>9.5f} {r['rrd']['worst']:>9.5f} "
              f"{r['frd']['r2']:>8.3f} {r['rrd']['r2']:>8.3f}")
    cross = next((n for n in sizes
                  if curve[n]["rrd"]["regret"] < curve[n]["frd"]["regret"]), None)
    print(f"    IQM crossover: unstructured RRD first wins at n = {cross}")
    print(f"    (unstructured model has {models[(50, False)].n_params} parameters "
          f"and one equation per episode, so it is underdetermined below "
          f"n = {models[(50, False)].n_params})")

    # The claim this replaced -- "FRD's worst-case regret beats the unstructured
    # baseline's throughout the clinical range" -- is false, and 41 seeds say so
    # cleanly rather than ambiguously.  At n = 50 the two are tied on a paired
    # sign test (17/41, p = 0.35) and FRD's upper tail is the heavier one
    # (p90 0.386 vs 0.243); at n = 100 they are tied exactly (21/41, p = 1.00).
    # FRD's advantage is significant only from n = 200 (31/41, p = 0.0015) and
    # is largest at n = 400 (39/41, p < 1e-4).  The eleven-seed run that first
    # suggested the unstructured model *wins* at n = 100 was reading noise in
    # the other direction, which is the same mistake with the opposite sign.
    for n in (200, 400, 800, 1600):
        if n not in curve:
            continue
        check(f"n={n}: FRD's IQM regret is below the unstructured baseline's",
              curve[n]["frd"]["regret"] < curve[n]["rrd"]["regret"],
              f"{curve[n]['frd']['regret']:.5f} vs {curve[n]['rrd']['regret']:.5f}")

    # The comparator that decides whether closed-loop control is worth anything:
    # the best single fixed protocol, chosen by an oracle that knows the target.
    # A learned adaptive policy that cannot beat it has not earned its keep.
    _pi_c, J_const = best_constant_policy(cfg, P)
    const_regret = J_star - J_const
    n_big = max(curve)
    print(f"    best fixed protocol (oracle): regret {const_regret:.5f} "
          f"= {100 * const_regret / J_star:.2f}% of J*")
    check("FRD's learned policy beats the best fixed protocol at the largest n",
          curve[n_big]["frd"]["regret"] < const_regret,
          f"n={n_big}: FRD {curve[n_big]['frd']['regret']:.5f} vs fixed {const_regret:.5f}")

    # How many sessions does each model need before adapting is worth more than
    # committing to the best fixed protocol?  That is the clinically meaningful
    # form of the sample-efficiency claim, and unlike a regret comparison at one
    # n it does not flip when the seed count changes.  An assertion that the
    # unstructured model never reaches the fixed protocol anywhere in range was
    # tried first and rejected for exactly that reason: it holds at 41 seeds
    # (0.01056 vs 0.00884) and fails at 5 (0.00819), i.e. it was an assertion
    # about the seed count rather than about the models.
    def _n_beat(key):
        return next((n for n in sizes if curve[n][key]["regret"] < const_regret), None)

    n_frd, n_rrd = _n_beat("frd"), _n_beat("rrd")
    check("FRD needs fewer sessions than RRD to beat the best fixed protocol",
          n_frd is not None and (n_rrd is None or n_frd < n_rrd),
          f"FRD first beats it at n={n_frd}, unstructured at n={n_rrd}")
    # Total upward movement along the learning curve.  A learning curve should
    # only go down; every unit of rise is variance, not information.  This is a
    # tolerance-free way of saying "one of these two has an interpolation peak."
    def _rise(seq):
        return sum(max(0.0, b - a) for a, b in zip(seq, seq[1:]))

    frd_seq = [curve[n]["frd"]["regret"] for n in sizes]
    rrd_seq = [curve[n]["rrd"]["regret"] for n in sizes]
    check("FRD's learning curve rises less than the unstructured baseline's",
          _rise(frd_seq) < _rise(rrd_seq),
          f"rise {_rise(frd_seq):.5f} vs {_rise(rrd_seq):.5f}  |  "
          f"FRD " + " -> ".join(f"{v:.4f}" for v in frd_seq) + "  |  "
          f"RRD " + " -> ".join(f"{v:.4f}" for v in rrd_seq))
    check("FRD uses fewer parameters than unstructured RRD",
          models[(50, True)].n_params < models[(50, False)].n_params,
          f"{models[(50, True)].n_params} vs {models[(50, False)].n_params}")

    # Secondary diagnostic only -- see the identifiability note in frd.py.
    r_frd, r_rrd = curve[1600]["frd"], curve[1600]["rrd"]
    check("FRD reward recovery R2 > 0.5 (diagnostic)", r_frd["r2"] > 0.5,
          f"R2={r_frd['r2']:.3f} vs RRD {r_rrd['r2']:.3f}")

    # Credit is read off the largest model, on the behaviour distribution.
    big = models[(1600, True)]
    states = test["states"].reshape(-1)
    region = big.factor_credit(states, "region")
    band = big.factor_credit(states, "band")
    direction = big.factor_credit(states, "direction")
    check("region credit peaks at the true target region",
          int(np.argmax(region)) == cfg.target_region,
          f"argmax={int(np.argmax(region))} target={cfg.target_region} "
          f"credits={np.round(region, 4).tolist()}")
    check("band credit peaks at the true target band",
          int(np.argmax(band)) == cfg.target_band,
          f"argmax={int(np.argmax(band))} target={cfg.target_band} "
          f"credits={np.round(band, 4).tolist()}")
    check("direction credit favours the correct direction",
          int(np.argmax(direction)) == cfg.target_direction,
          f"argmax={int(np.argmax(direction))} target={cfg.target_direction} "
          f"credits={np.round(direction, 4).tolist()}")

    # Positive control for the identifiability claim.
    #
    # The claim is that per-factor credit exists only because part of each
    # factor's causal path runs through h, which the decomposer cannot see.
    # The obvious control -- refit the *factored* model with h in psi and watch
    # the credits die -- is confounded and we report it as a failure rather than
    # drop it: psi is replicated inside every action-factor block, so giving the
    # model h gives each block an h-column, and since matching a factor raises
    # h, the credit simply re-expresses itself through that column.  Measured
    # credit spread went 0.02505 -> 0.02797, i.e. up.  An action-aware model can
    # route around the intervention, so the intervention tests nothing.
    #
    # The valid control compares two models with *no action dependence at all*.
    # If h is the part of the return that no function of the observable state
    # can explain, then adding h to a state-only model must close most of the
    # return-prediction gap -- and that gap is the entire budget out of which
    # per-factor credit is paid.
    train = collect_trajectories(cfg, n_episodes=1600, seed=seeds[0], P=P)
    kw = dict(action_aware=False, factored=True)
    blind = ReturnDecomposer(cfg, observe_hit=False, **kw).fit(train, seed=seeds[0])
    seeing = ReturnDecomposer(cfg, observe_hit=True, **kw).fit(train, seed=seeds[0])
    full = ReturnDecomposer(cfg, factored=True).fit(train, seed=seeds[0])
    r2_blind, r2_seeing, r2_full = (return_r2(blind, test),
                                    return_r2(seeing, test),
                                    return_r2(full, test))
    print(f"    return R2: state-only without h = {r2_blind:.3f}, "
          f"state-only with h = {r2_seeing:.3f}, factored (actions) = {r2_full:.3f}")
    check("h is what a state-only model cannot explain (positive control)",
          r2_seeing > r2_blind + 0.1,
          f"{r2_blind:.3f} -> {r2_seeing:.3f} on adding h to a state-only model")
    check("action credit lives in exactly that gap",
          r2_full > r2_blind + 0.05,
          f"state-only {r2_blind:.3f} vs factored {r2_full:.3f}")

    # Subset estimator should not destroy the result.
    frd_sub = ReturnDecomposer(cfg, factored=True).fit(
        train, subset_size=5, draws=4, seed=seeds[0])
    r_sub = evaluate_recovery(cfg, frd_sub, test, P)
    check("randomized-subset estimator still recovers credit (R2 > 0.4)",
          r_sub["r2"] > 0.4, f"R2={r_sub['r2']:.3f}")


# ---------------------------------------------------------------------------
def test_oracle_is_not_trivial():
    """A benchmark whose optimum is reached by a trivial policy proves nothing.

    Beating a *random* policy is not evidence of anything and the first version
    of this check asked for no more than that.  The comparator that matters is
    the best single fixed protocol, and measuring it is what forced the honest
    restatement of Proposition 5 recorded in `solvers.best_constant_policy`:
    the adaptivity premium here is 0.6% of J* at eta = 0.8 and exactly zero for
    eta <= 0.5.  The number is printed at every eta so that no reader has to
    take the closed-loop premise on trust.
    """
    print("\n[6] the benchmark is non-trivial")
    cfg = Config()
    P, _pi_star, J_star = optimal(cfg)
    rng = np.random.default_rng(0)
    pi_rand = rng.integers(cfg.action.n_actions, size=(cfg.horizon, cfg.n_states))
    J_rand = true_return(cfg, P, pi_rand)
    check("optimal beats random by a wide margin", J_star > J_rand + 0.05,
          f"J*={J_star:.4f}  J_rand={J_rand:.4f}")

    print("    adaptivity premium J* - J(best fixed protocol), by carryover:")
    for eta in (0.0, 0.4, 0.6, 0.8, 0.95):
        c = cfg.replace(eta=eta)
        Pe, _pi, Je = optimal(c)
        _pi_c, J_c = best_constant_policy(c, Pe)
        print(f"      eta={eta:>4.2f}  J*={Je:.4f}  premium={Je - J_c:.5f} "
              f"({100 * (Je - J_c) / Je:.2f}% of J*)")
    _pi_c, J_const = best_constant_policy(cfg, P)
    check("a state-dependent policy beats the best fixed protocol at all",
          J_star > J_const + 1e-9,
          f"J*={J_star:.4f}  J_fixed={J_const:.4f}  premium={J_star - J_const:.5f} "
          f"({100 * (J_star - J_const) / J_star:.2f}% of J* -- small, and the "
          f"reason is in solvers.best_constant_policy)")

    phi0 = measured_proxy(cfg.replace(session=0))
    phi20 = measured_proxy(cfg.replace(session=20))
    check("the proxy inflates across sessions while the outcome map is fixed",
          phi20.max() > phi0.max() + 1e-9,
          f"max Phi: {phi0.max():.3f} -> {phi20.max():.3f}")


if __name__ == "__main__":
    test_kernel()
    test_proposition_1()
    test_proposition_4()
    test_proposition_5()
    test_proposition_3()
    test_oracle_is_not_trivial()

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all proposition checks passed")
