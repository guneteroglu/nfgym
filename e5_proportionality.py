"""E5: how far does Proposition 2 survive when the proxy is only correlated
with the outcome rather than proportional to it?

Proposition 2's proof separates the naive objective as

    J_naive(pi) = (beta + alpha*T) * J_u(pi) + alpha * kappa * I(pi)

and that separation needs the *genuine* component of the recorded index to be
an exact multiple of u.  Section II-C flags this and Section IV-C calls it
unfinished theory.  This script finishes it numerically.

The wrong way to break the assumption is to add zero-mean noise to the reward:
in expectation the separation is untouched and nothing happens.  The assumption
is about the *shape* of the map from state to recorded index, so we perturb that
map.  We replace

    Phi(s) = T*u(s) + kappa*artifact(s)
with
    Phi_lam(s) = T*( (1-lam)*u(s) + lam*g(s) ) * c(lam) + kappa*artifact(s)

where g is a fixed deterministic function of the state, drawn once per seed,
standardised to u's mean and spread, and c(lam) rescales so that the genuine
component keeps the same variance across lam -- otherwise a change in regret
could be an artifact of the proxy shrinking rather than of it tilting.  At
lam = 0 the proxy is proportional to u and Proposition 2 applies exactly.  As
lam grows the proxy stays correlated with u but stops being a multiple of it.

Reported per lam:
  corr        Pearson correlation between the genuine component and u over
              states, weighted by the oracle's visitation distribution
  naive k=0   outcome regret of the naive-scalarised optimum at kappa = 0.
              Proposition 2 says this is exactly 0 under proportionality.
  naive k=8   the same at the co-adaptation level used in Table I
  pbrs        outcome regret under potential-based shaping of the *same*
              perturbed proxy.  Proposition 1 assumes nothing about Phi, so
              this should stay at 0 no matter how badly proportionality fails.
  mono        whether outcome regret is still non-decreasing in k over k=0..8
"""
import json, sys
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel, true_step_outcome, decode_state, initial_distribution
from nfgym.rewards import RewardModel
from nfgym.solvers import backward_induction, true_return, optimal, state_visitation

LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
SEEDS = tuple(range(1, 12))
SESSIONS = tuple(range(0, 9))


def genuine_component(cfg, lam, rng):
    """(1-lam)*u + lam*g, rescaled to u's mean and standard deviation."""
    u = true_step_outcome(cfg)
    g = rng.normal(size=u.shape)
    g = (g - g.mean()) / (g.std() + 1e-12) * (u.std() + 1e-12) + u.mean()
    v = (1.0 - lam) * u + lam * g
    v = (v - v.mean()) / (v.std() + 1e-12) * (u.std() + 1e-12) + u.mean()
    return v


def proxy(cfg, v, kappa):
    nS = cfg.n_states
    phi = np.zeros(nS)
    for s in range(nS):
        _m, _f, p, _h = decode_state(cfg, s)
        phi[s] = cfg.horizon * v[s] + kappa * (p / (cfg.action.n_intensity - 1))
    return phi


class _Naive(RewardModel):
    def __init__(self, cfg, phi):
        super().__init__(cfg)
        u = true_step_outcome(cfg)
        r = cfg.beta * u + cfg.alpha * phi
        self._r = np.broadcast_to(r[None, None, :],
                                  (cfg.n_states, cfg.action.n_actions, cfg.n_states))

    def at(self, t):
        return self._r


class _PBRS(RewardModel):
    def __init__(self, cfg, phi):
        super().__init__(cfg)
        u = true_step_outcome(cfg)
        nS, nA = cfg.n_states, cfg.action.n_actions
        base = cfg.beta * u[None, None, :] - phi[:, None, None]
        self._mid = np.broadcast_to(base + cfg.gamma * phi[None, None, :], (nS, nA, nS))
        self._last = np.broadcast_to(base, (nS, nA, nS))

    def at(self, t):
        return self._last if t == self.cfg.horizon - 1 else self._mid


def main():
    cfg = Config()
    P = build_kernel(cfg)
    _, pi_star, J_star = optimal(cfg, P)
    w = state_visitation(cfg, P, pi_star)
    w = np.asarray(w).reshape(-1, cfg.n_states).sum(0)
    w = w / w.sum()
    u = true_step_outcome(cfg)

    def wcorr(a, b):
        am, bm = np.average(a, weights=w), np.average(b, weights=w)
        ca, cb = a - am, b - bm
        return float(np.average(ca * cb, weights=w) /
                     np.sqrt(np.average(ca * ca, weights=w) * np.average(cb * cb, weights=w)))

    import os, time
    OUT = "e5_proportionality.jsonl"
    done = {json.loads(l)["lam"] for l in open(OUT)} if os.path.exists(OUT) else set()
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0
    t0 = time.time()
    out = []
    print("%5s %7s %11s %11s %10s %6s" % ("lam","corr","naive k=0","naive k=8","pbrs k=8","mono"))
    for lam in LAMBDAS:
        if lam in done:
            continue
        if time.time() - t0 > budget:
            print(f"PARTIAL {len(done)}/{len(LAMBDAS)}")
            return
        cs, n0, n8, pb, mono = [], [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(1000 + seed)
            v = genuine_component(cfg, lam, rng)
            cs.append(wcorr(v, u))
            regs = []
            for k in SESSIONS:
                c = cfg.replace(session=k)
                kappa = c.kappa0 + c.rho * k
                ph = proxy(c, v, kappa)
                pi, _ = backward_induction(c, P, _Naive(c, ph))
                regs.append(J_star - true_return(c, P, pi))
            n0.append(regs[0]); n8.append(regs[-1])
            mono.append(all(regs[i + 1] >= regs[i] - 1e-12 for i in range(len(regs) - 1)))
            c = cfg.replace(session=SESSIONS[-1])
            ph = proxy(c, v, c.kappa0 + c.rho * SESSIONS[-1])
            pi, _ = backward_induction(c, P, _PBRS(c, ph))
            pb.append(J_star - true_return(c, P, pi))
            if lam == 0.0:
                break            # deterministic at lam = 0; g has no influence
        rec = {"lam": lam, "corr": float(np.mean(cs)),
               "naive_k0": float(np.mean(n0)), "naive_k0_max": float(np.max(n0)),
               "naive_k8": float(np.mean(n8)), "pbrs_k8": float(np.max(np.abs(pb))),
               "mono_frac": float(np.mean(mono)), "n_seeds": len(cs)}
        out.append(rec)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done.add(lam)
        print("%5.2f %7.3f %11.5f %11.5f %10.2e %6.2f" % (
            lam, rec["corr"], rec["naive_k0"], rec["naive_k8"],
            rec["pbrs_k8"], rec["mono_frac"]))
    print("COMPLETE %d/%d  J_star = %.4f" % (len(done), len(LAMBDAS), J_star))


if __name__ == "__main__":
    main()
