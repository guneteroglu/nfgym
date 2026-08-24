"""H3: the two-stage hybrid, after H1, H2 and the gate probe ruled out the
explanations we had.

The probe settles it.  With the latent match count h handed to the model, the
intensity credit is unchanged (+0.0016, 0.0000, -0.0016 blind; identical with
h), so the failure is not a latent gate.  Re-weighting the readout states does
nothing and a rank-2 intensity-by-state interaction does nothing, so it is not
the state coupling either.  What is left is the one thing additivity forbids by
construction: intensity's value depends on the *other action factors*, not on
the state.  Under a uniform behaviour policy the anatomical triple matches on
1 step in 24, so averaged over that policy the fatigue cost of intensity is real
and its amplifying benefit is almost never realised.  The credit is a correct
statement about the behaviour distribution and the wrong object for choosing a
protocol in which the anatomical factors have already been set to their argmax.
No estimator in the additive class can represent that dependence, because
representing it is exactly what additivity rules out.

H3 therefore does not try.  It keeps additivity where it earns its keep and
drops it where it cannot hold:

  stage 1  fit FRD on all data, read (region, band, direction) from the
           per-factor credits -- the part that identifies a subject from 25
           episodes.
  stage 2  restrict the data to trajectories whose anatomical factors match the
           stage-1 pick and *refit* an intensity model there, so the intensity
           coefficients are estimated on the conditional distribution the
           decision is actually about.

Stage 2 sees roughly n/24 of the episodes, so this trades intensity accuracy
against sample efficiency and the trade should be visible in n.
"""
import json, os, sys, time, collections
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, state_features
from nfgym.solvers import optimal, best_constant_policy, true_return

OUT = "e7c_twostage.jsonl"
SIZES = (25, 50, 100, 200, 400, 800, 1600, 3200)
SEEDS = tuple(range(1, 22))
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 38.0


def subject(seed):
    rng = np.random.default_rng(70000 + seed)
    return (int(rng.integers(4)), int(rng.integers(3)), int(rng.integers(2)))


def stage2_intensity(cfg, tr, anat, ridge=1e-3):
    """Refit an intensity-only reward model on the matched sub-population."""
    nI = cfg.action.n_intensity
    A = np.asarray(tr["actions"])
    g = (A // (cfg.action.n_band * cfg.action.n_direction * nI)) % cfg.action.n_region
    b = (A // (cfg.action.n_direction * nI)) % cfg.action.n_band
    d = (A // nI) % cfg.action.n_direction
    keep = (g == anat[0]) & (b == anat[1]) & (d == anat[2])
    S = np.asarray(tr["states"]); psi = state_features(cfg, S)
    dd = psi.shape[-1]
    ai = A % nI
    X = np.zeros((S.shape[0], nI * dd))
    for v in range(nI):
        mask = ((ai == v) & keep)[..., None].astype(float)
        X[:, v * dd:(v + 1) * dd] = (psi * mask).sum(axis=1)
    ep = keep.sum(axis=1) > 0
    if ep.sum() < 5:
        return None, int(ep.sum())
    y = np.asarray(tr["returns"])[ep]; Xs = X[ep]
    w = np.linalg.solve(Xs.T @ Xs + ridge * np.eye(nI * dd), Xs.T @ y)
    ref = psi[ep].reshape(-1, dd).mean(axis=0)
    c = w.reshape(nI, dd) @ ref
    return c - c.mean(), int(ep.sum())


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
    _, J_fixed = best_constant_policy(cfg, P)
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    vals = np.array([true_return(cfg, P, np.full((T, nS), a, dtype=np.int64))
                     for a in range(nA)])
    _cache.clear(); _cache[seed] = (cfg, P, J_star, J_fixed, vals, (g, b, d))
    return _cache[seed]


for n in SIZES:
    for seed in SEEDS:
        if (n, seed) in done: continue
        if time.time() - t0 > BUDGET:
            print("PARTIAL %d" % len(done)); sys.exit(0)
        cfg, P, J_star, J_fixed, vals, tgt = solved(seed)
        tr = collect_trajectories(cfg, n_episodes=n, seed=1000 * seed + n, P=P)
        st = tr["states"].reshape(-1)
        m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=seed)
        anat = tuple(int(np.argmax(m.factor_credit(st, f)))
                     for f in ("region", "band", "direction"))
        p_frd = int(np.argmax(m.factor_credit(st, "intensity")))
        c2, n_match = stage2_intensity(cfg, tr, anat)
        p_h3 = p_frd if c2 is None else int(np.argmax(c2))
        rec = {"n": n, "seed": seed, "hit3": int(anat == tgt), "J_star": J_star,
               "frd_p": p_frd, "h3_p": p_h3, "n_match": n_match,
               "frd_value": float(vals[cfg.action.encode(*anat, p_frd)]),
               "h3_value": float(vals[cfg.action.encode(*anat, p_h3)]),
               "best_p": int(cfg.action.decode(int(np.argmax(vals)))[3]),
               "J_best": float(vals.max())}
        with open(OUT, "a") as fh: fh.write(json.dumps(rec) + "\n")
        done.add((n, seed))
print("COMPLETE %d" % len(done))
