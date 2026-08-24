"""Why do both hybrids fail identically?  A gated-benefit probe.

H1 (readout on matched states) and H2 (rank-2 intensity-by-state interaction)
both pick intensity 0 where the oracle picks 1, at every n, with a paired
difference of exactly zero against plain FRD.  Identical failure means the two
fixes address something that was not the cause.

Hypothesis: intensity's *benefit* is gated by the latent match count h -- higher
intensity amplifies the effect of a correctly chosen montage -- while its *cost*
(fatigue damping) is paid unconditionally.  Under a uniform random behaviour
policy only 1 step in 24 carries the matching anatomical triple, so the benefit
is diluted 24-fold in the fitted coefficients and the cost is not.  Re-weighting
the state sample at readout time cannot undo that: the dilution is in the
coefficients.  A low-rank interaction with the *observable* state cannot undo it
either, because the gate is h, which psi does not contain.

Decisive test: refit with h in psi (observe_hit=True) and see whether intensity
is then chosen correctly.  If it is, the failure is attributable to the latent
gate and to nothing else, and no estimator in this family can be expected to fix
it from these features.
"""
import json, sys, numpy as np, collections
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer
from nfgym.solvers import optimal, true_return

def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))

N = 800
rows = []
for seed in range(1, 12):
    g, b, d = subject(seed)
    cfg = Config(target_region=g, target_band=b, target_direction=d)
    P = build_kernel(cfg)
    _, _, J_star = optimal(cfg, P)
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    vals = np.array([true_return(cfg, P, np.full((T, nS), a, dtype=np.int64))
                     for a in range(nA)])
    tr = collect_trajectories(cfg, n_episodes=N, seed=1000 * seed + N, P=P)
    st = tr["states"].reshape(-1)
    r = {"seed": seed}
    for tag, kw in [("blind", dict(observe_hit=False)), ("gate", dict(observe_hit=True))]:
        m = ReturnDecomposer(cfg, factored=True, **kw).fit(tr, seed=seed)
        anat = tuple(int(np.argmax(m.factor_credit(st, f)))
                     for f in ("region", "band", "direction"))
        p = int(np.argmax(m.factor_credit(st, "intensity")))
        a = cfg.action.encode(*anat, p)
        r[tag + "_p"] = p; r[tag + "_hit3"] = int(anat == (g, b, d))
        r[tag + "_value"] = float(vals[a] / J_star)
        r[tag + "_credit"] = [float(x) for x in m.factor_credit(st, "intensity")]
    r["best_p"] = int(cfg.action.decode(int(np.argmax(vals)))[3])
    r["oracle_value"] = float(vals.max() / J_star)
    rows.append(r)
    print(seed, {k: v for k, v in r.items() if k.endswith(("_p", "_value"))}, flush=True)
json.dump(rows, open("e7b_probe.json", "w"), indent=1)
for tag in ["blind", "gate"]:
    print(tag, 'intensity picks', collections.Counter(x[tag+"_p"] for x in rows),
          'mean value %.4f' % np.mean([x[tag+"_value"] for x in rows]),
          'mean credit', np.round(np.mean([x[tag+"_credit"] for x in rows], axis=0), 4))
print('oracle picks', collections.Counter(x["best_p"] for x in rows),
      'mean value %.4f' % np.mean([x["oracle_value"] for x in rows]))
