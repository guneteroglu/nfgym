"""E7: the hybrid the paper implies but never built.

FRD identifies (region, band, direction) from 25 episodes and is asymptotically
biased on intensity, plateauing at 91.41% of J* while the unstructured baseline
reaches 95.18%.  Section III-E diagnoses the cause: intensity acts through the
fatigue damping multiplier and is therefore not additively separable from the
state, so a per-factor credit *averaged over the behaviour distribution*
collapses a state-dependent quantity into one number.

The diagnosis names two candidate fixes, and they are different claims:

  H1  readout.  The additive model already carries a per-intensity state block
      (psi is replicated inside every block), so the state dependence is IN the
      fitted model and is destroyed only when factor_credit averages it out.
      H1 keeps the model and changes the readout: anatomical factors from the
      state-averaged credit as before, intensity from the credit evaluated on
      the states the *chosen* protocol actually reaches, estimated from the
      offline data by conditioning on trajectories whose anatomical factors
      matched the pick.

  H2  model class.  Add the low-rank interaction term of Section II-D: an
      explicit rank-r coupling between the intensity feature and the state
      features, fitted jointly, then read intensity from it.

If H1 alone closes the gap, the bias was never in the hypothesis class and
Section III-E's "asymptotically biased" is a statement about the estimator's
readout, not about additivity.  That is the more interesting outcome and the
one the paper should report if it holds.

Arms:  frd (additive, state-averaged readout) | h1 | h2 | rrd | fixed oracle
Reported per n: hit3, hit4 (all four factors) and value as a fraction of J*.
"""
import json, os, sys, time
import numpy as np
from nfgym.config import Config, decode_state_array
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, state_features
from nfgym.solvers import optimal, best_constant_policy, true_return

OUT = "e7_hybrid.jsonl"
SIZES = (25, 50, 100, 200, 400, 800, 1600)
SEEDS = tuple(range(1, 22))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0


def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))


def intensity_credit_on(model, states):
    """Per-intensity credit averaged over an arbitrary state sample."""
    j = model.names.index("intensity")
    psi = state_features(model.cfg, np.asarray(states).reshape(-1), model.observe_hit)
    size = model.blocks[j]
    c = np.zeros(size)
    for v in range(size):
        lo = model.offsets[j] + v * model.d
        c[v] = float(np.mean(psi @ model.w[lo:lo + model.d]))
    return c - c.mean()


class LowRank:
    """H2: additive blocks for the three anatomical factors + a rank-r
    intensity-by-state interaction, fitted by alternating least squares."""

    def __init__(self, cfg, rank=2, ridge=1e-3):
        self.cfg, self.rank, self.ridge = cfg, rank, ridge
        self.base = ReturnDecomposer(cfg, factored=True, ridge=ridge)

    def fit(self, data, seed=0):
        cfg = self.cfg
        self.base.fit(data, seed=seed)
        S, A = data["states"], data["actions"]
        psi = state_features(cfg, S)                       # (n,T,d)
        ai = np.asarray(A) % cfg.action.n_intensity        # intensity code
        nI, d = cfg.action.n_intensity, psi.shape[-1]
        # residual return after the additive fit, minus its intensity block
        pred = self.base.step_design(S, A).sum(axis=1) @ self.base.w
        jI = self.base.names.index("intensity")
        lo, hi = self.base.offsets[jI], self.base.offsets[jI + 1]
        wI = self.base.w.copy(); wI[:lo] = 0; wI[hi:] = 0
        predI = self.base.step_design(S, A).sum(axis=1) @ wI
        y = data["returns"] - (pred - predI)
        # design: per-intensity full state block, unconstrained (rank r <= nI)
        X = np.zeros((S.shape[0], nI * d))
        for v in range(nI):
            mask = (ai == v)[..., None].astype(float)
            X[:, v * d:(v + 1) * d] = (psi * mask).sum(axis=1)
        # truncate to rank r in the (nI x d) coefficient matrix
        W = np.linalg.solve(X.T @ X + self.ridge * np.eye(nI * d), X.T @ y)
        M = W.reshape(nI, d)
        U, s, Vt = np.linalg.svd(M - M.mean(0, keepdims=True), full_matrices=False)
        r = min(self.rank, len(s))
        self.M = M.mean(0, keepdims=True) + (U[:, :r] * s[:r]) @ Vt[:r]
        self.psi_ref = psi.reshape(-1, d)
        return self

    def intensity_credit(self, states=None):
        psi = self.psi_ref if states is None else \
            state_features(self.cfg, np.asarray(states).reshape(-1))
        c = self.M @ psi.mean(axis=0)
        return c - c.mean()


done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r["n"], r["seed"]))
t0 = time.time(); total = len(SIZES) * len(SEEDS)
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
    _cache.clear(); _cache[seed] = (cfg, P, J_star, J_fixed, vals, (g, b, d))
    return _cache[seed]


for n in SIZES:
    for seed in SEEDS:
        if (n, seed) in done:
            continue
        if time.time() - t0 > BUDGET:
            print("PARTIAL %d/%d" % (len(done), total)); sys.exit(0)
        cfg, P, J_star, J_fixed, vals, tgt = solved(seed)
        tr = collect_trajectories(cfg, n_episodes=n, seed=1000 * seed + n, P=P)
        st = tr["states"].reshape(-1)
        nI = cfg.action.n_intensity

        m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=seed)
        anat = tuple(int(np.argmax(m.factor_credit(st, f)))
                     for f in ("region", "band", "direction"))
        p_frd = int(np.argmax(m.factor_credit(st, "intensity")))
        a_frd = cfg.action.encode(*anat, p_frd)

        # H1: same model, intensity read on the states the chosen protocol reaches
        A = np.asarray(tr["actions"])
        g_, b_, d_ = anat
        codes = np.stack([(A // (3 * 2 * nI)) % 4, (A // (2 * nI)) % 3,
                          (A // nI) % 2], axis=-1)
        sel = (codes[..., 0] == g_) & (codes[..., 1] == b_) & (codes[..., 2] == d_)
        sub = np.asarray(tr["states"])[sel] if sel.sum() >= 20 else st
        p_h1 = int(np.argmax(intensity_credit_on(m, sub)))
        a_h1 = cfg.action.encode(*anat, p_h1)

        # H2: low-rank intensity-by-state interaction
        lr = LowRank(cfg, rank=2).fit(tr, seed=seed)
        p_h2 = int(np.argmax(lr.intensity_credit(sub)))
        a_h2 = cfg.action.encode(*anat, p_h2)

        mm = ReturnDecomposer(cfg, factored=False).fit(tr, seed=seed)
        a_rrd = int(np.argmax(mm.factor_credit(st, "joint")))

        best4 = int(np.argmax(vals))
        rec = {"n": n, "seed": seed, "target": list(tgt), "J_star": J_star,
               "J_fixed": J_fixed, "J_rand": float(vals.mean()),
               "hit3": int(anat == tgt),
               "frd_value": float(vals[a_frd]), "frd_p": p_frd,
               "h1_value": float(vals[a_h1]), "h1_p": p_h1,
               "h2_value": float(vals[a_h2]), "h2_p": p_h2,
               "rrd_value": float(vals[a_rrd]),
               "best_p": int(cfg.action.decode(best4)[3]),
               "n_matched": int(sel.sum())}
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done.add((n, seed))
print("COMPLETE %d/%d" % (len(done), total))
