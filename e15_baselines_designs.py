"""E15-E17 (CIBM revision): identification against the missing baselines, under
non-additive ground truths and under several data-collection designs.

Answers three criticisms of the IEEE Access round (Access-2026-58868):

  * "The baselines are not sufficient."  Every arm below reads ONE committed
    protocol off the same offline data:
        frd      factored return decomposition (state features x factor levels)
        mereg    main-effects regression of the session return on factor-level
                 counts, no state features.  This is least-squares estimation of
                 an additive reward from trajectory-level return (trajectory
                 feedback), and the estimator a combinatorial bandit with
                 full-bandit feedback uses.  With the protocol fixed within a
                 session FRD is close to it; we measure how close.
        rrd      unstructured return decomposition (state features x joint action)
        bandit   offline greedy bandit: session return regressed on joint-action
                 counts, best OBSERVED protocol
        lcb      the same model, best observed protocol by lower confidence bound
                 (pessimistic / conservative offline selection)
        bc       behaviour cloning: the most frequent protocol in the data
  * "The identification contrast is a result of the design."  Four ground truths
    (nfgym.variants) of which only one is additive in the anatomical factors.
  * Data designs: step_random, session_random (factorial, protocol fixed per
    session), ofat (clinic default + single-factor departures), ofat_plus (ofat
    with 20% of sessions drawn from the full factorial), single_fixed.

Also records a misspecification diagnostic a practitioner can run on their own
data: 5-fold cross-validated session-return MSE of the main-effects model
against main effects + all pairwise factor interactions (paired one-sided
t-test on held-out squared errors, p < 0.05 -> "flag").

Output: e15_results.jsonl, one record per (variant, design, n, seed).
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy import stats
from nfgym.config import Config, decode_action_array
from nfgym.dynamics import initial_distribution
from nfgym.frd import ReturnDecomposer
from nfgym.variants import VARIANTS, build_kernel_v, true_step_outcome_v

OUT = os.environ.get("E15_OUT", "e15_results.jsonl")
SIZES = (25, 50, 100, 200, 400, 800)
SEEDS = tuple(range(1, 22))
DESIGNS = ("step_random", "session_random", "ofat", "ofat_plus", "single_fixed")
ARMS = ("frd", "mereg", "rrd", "bandit", "lcb", "bc")


def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))


def constant_values(cfg, P, u):
    """Exact true return of each of the 72 constant protocols."""
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    d0 = initial_distribution(cfg)
    vals = np.zeros(nA)
    for a in range(nA):
        Pa = P[:, a, :]
        V = np.zeros(nS)
        for _ in range(T):
            V = Pa @ (u + V)
        vals[a] = d0 @ V
    return vals


def ofat_pool(cfg, rng, tgt):
    sizes = cfg.action.sizes
    while True:
        d = tuple(int(rng.integers(k)) for k in sizes)
        if sum(int(d[j] == tgt[j]) for j in range(3)) <= 1:
            break
    prot = {d}
    for j, k in enumerate(sizes):
        for v in range(k):
            q = list(d); q[j] = v; prot.add(tuple(q))
    return [cfg.action.encode(*p) for p in sorted(prot)]


def collect(cfg, cdf, u, n, design, rng, tgt):
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    s0 = int(np.argmax(initial_distribution(cfg)))
    if design in ("ofat", "ofat_plus"):
        pool = np.array(ofat_pool(cfg, rng, tgt))
    elif design == "single_fixed":
        pool = np.array([int(rng.integers(nA))])
    if design == "step_random":
        A = rng.integers(nA, size=(n, T))
    elif design == "session_random":
        A = np.repeat(rng.integers(nA, size=n)[:, None], T, axis=1)
    else:
        a = pool[rng.integers(len(pool), size=n)]
        if design == "ofat_plus":
            mix = rng.random(n) < 0.2
            a = np.where(mix, rng.integers(nA, size=n), a)
        A = np.repeat(a[:, None], T, axis=1)
    S = np.zeros((n, T), dtype=np.int64)
    R = np.zeros(n)
    s = np.full(n, s0)
    for t in range(T):
        S[:, t] = s
        r = rng.random(n)
        s2 = np.minimum((cdf[s, A[:, t]] < r[:, None]).sum(1), nS - 1)
        R += u[s2]
        s = s2
    return {"states": S, "actions": A.astype(np.int64), "returns": R}


# --------------------------------------------------------------- estimators
def factor_counts(cfg, A):
    codes = decode_action_array(cfg, A)                 # (n, T, 4)
    cols = []
    for j, k in enumerate(cfg.action.sizes):
        cols.append(np.stack([(codes[..., j] == v).sum(1) for v in range(k)], 1))
    return np.concatenate(cols, 1).astype(float), codes


def pair_counts(cfg, codes):
    sizes = cfg.action.sizes
    cols = []
    for i in range(4):
        for j in range(i + 1, 4):
            for vi in range(sizes[i]):
                for vj in range(sizes[j]):
                    cols.append(((codes[..., i] == vi) & (codes[..., j] == vj)).sum(1))
    return np.stack(cols, 1).astype(float)


def ridge(X, y, lam=1e-3):
    Xc = np.column_stack([np.ones(len(X)), X])
    R = lam * np.eye(Xc.shape[1]); R[0, 0] = 0.0
    A = Xc.T @ Xc + R
    w = np.linalg.solve(A, Xc.T @ y)
    return w, A, Xc


def mereg_pick(cfg, F):
    def f(X, y):
        w, _, _ = ridge(X, y)
        w = w[1:]
        out, o = [], 0
        for k in cfg.action.sizes:
            out.append(int(np.argmax(w[o:o + k]))); o += k
        return tuple(out)
    return f


def joint_counts(cfg, A):
    nA = cfg.action.n_actions
    return np.stack([(A == a).sum(1) for a in range(nA)], 1).astype(float)


def bandit_picks(cfg, A, y):
    C = joint_counts(cfg, A)
    seen = C.sum(0) > 0
    w, M, Xc = ridge(C, y)
    beta = w[1:]
    resid = y - Xc @ w
    dof = max(len(y) - int(seen.sum()) - 1, 1)
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(M)
    se = np.sqrt(np.clip(np.diag(cov)[1:], 0, None))
    # value of committing to protocol a for the whole session = T * beta_a
    T = cfg.horizon
    greedy = np.where(seen, T * beta, -np.inf)
    lcb = np.where(seen, T * beta - 1.0 * T * se, -np.inf)
    return int(np.argmax(greedy)), int(np.argmax(lcb))


def cv_flag(F, Pq, y, rng, k=5):
    n = len(y)
    if n < 2 * k:
        return None, None
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    e1, e2 = np.zeros(n), np.zeros(n)
    X2 = np.column_stack([F, Pq])
    for te in folds:
        tr = np.setdiff1d(idx, te)
        for X, e in ((F, e1), (X2, e2)):
            w, _, _ = ridge(X[tr], y[tr], lam=1.0)
            pred = np.column_stack([np.ones(len(te)), X[te]]) @ w
            e[te] = (y[te] - pred) ** 2
    d = e1 - e2
    if np.allclose(d, 0):
        return 0, 1.0
    t, p = stats.ttest_1samp(d, 0.0, alternative="greater")
    return int(p < 0.05), float(p)


# --------------------------------------------------------------- one seed
def run_seed(args):
    variant, seed = args
    tgt = subject(seed)
    cfg = Config(target_region=tgt[0], target_band=tgt[1], target_direction=tgt[2])
    P = build_kernel_v(cfg, variant)
    cdf = np.cumsum(P, axis=2)
    u = true_step_outcome_v(cfg, variant)
    vals = constant_values(cfg, P, u)
    a_or = int(np.argmax(vals))
    or3 = tuple(cfg.action.decode(a_or))[:3]
    recs = []
    for design in DESIGNS:
        for n in SIZES:
            rng = np.random.default_rng(
                [seed, n, DESIGNS.index(design), VARIANTS.index(variant)])
            tr = collect(cfg, cdf, u, n, design, rng, tgt)
            y = tr["returns"]; A = tr["actions"]
            st = tr["states"].reshape(-1)
            F, codes = factor_counts(cfg, A)
            picks = {}
            m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=seed)
            picks["frd"] = cfg.action.encode(*[int(np.argmax(m.factor_credit(st, f)))
                                              for f in cfg.action.factor_names])
            picks["mereg"] = cfg.action.encode(*mereg_pick(cfg, F)(F, y))
            mm = ReturnDecomposer(cfg, factored=False).fit(tr, seed=seed)
            picks["rrd"] = int(np.argmax(mm.factor_credit(st, "joint")))
            picks["bandit"], picks["lcb"] = bandit_picks(cfg, A, y)
            vc = np.bincount(A.reshape(-1), minlength=cfg.action.n_actions)
            picks["bc"] = int(rng.choice(np.flatnonzero(vc == vc.max())))
            flag, pflag = cv_flag(F, pair_counts(cfg, codes), y, rng)
            seen = np.unique(A)
            rec = {"variant": variant, "design": design, "n": n, "seed": seed,
                   "J_star_const": float(vals[a_or]), "oracle_action": a_or,
                   "oracle_triple_in_data": bool(any(tuple(cfg.action.decode(int(a)))[:3] == or3
                                                     for a in seen)),
                   "n_protocols": int(len(seen)),
                   "misspec_flag": flag, "misspec_p": pflag,
                   "J_rand": float(vals.mean())}
            for arm in ARMS:
                a = int(picks[arm])
                rec[arm + "_hit3"] = int(tuple(cfg.action.decode(a))[:3] == or3)
                rec[arm + "_value"] = float(vals[a] / vals[a_or])
            rec["frd_eq_mereg"] = int(picks["frd"] == picks["mereg"])
            rec["frd_eq_mereg3"] = int(tuple(cfg.action.decode(picks["frd"]))[:3]
                                       == tuple(cfg.action.decode(picks["mereg"]))[:3])
            recs.append(rec)
    return recs


if __name__ == "__main__":
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        jobs = jobs[:2]
    t0 = time.time()
    with open(OUT, "w") as fh, Pool(2) as pool:
        for recs in pool.imap_unordered(run_seed, jobs):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("done %.0fs" % (time.time() - t0))
