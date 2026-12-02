"""E12b (CIBM revision): the E12 learning-speed comparison with observable
features only (Reviewer 2, IEEE Access comment 4).

E12 gave the tabular Q-learner the simulator's latent state (m, f, p, h).  Here
the learner's table is indexed by what a neurofeedback system can actually
observe at step t: the step index, a noisy reading of the trained index
(alignment m read through Gaussian noise of SD `SIGMA` alignment units, rounded
to the 7 levels), and its own previous intensity p.  Fatigue f and the match
count h are hidden.  Rewards are formed from the recorded proxy (an observed
quantity), so potential-based shaping still telescopes along every trajectory.
Greedy policies are scored by Monte Carlo under the true outcome (N_EVAL
episodes, common random numbers across arms).
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from nfgym.config import Config, decode_state
from nfgym.dynamics import build_kernel, true_step_outcome, measured_proxy, initial_distribution
from nfgym.solvers import optimal

OUT = os.environ.get("E12B_OUT", "e12b_observable.jsonl")
SEEDS = tuple(range(1, 11))
CHECK = (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000)
B, LR, EPS, SIGMA, N_EVAL = 250, 0.1, 0.2, 0.5, 20000

cfg0 = Config()
P = build_kernel(cfg0)
cdf = np.cumsum(P, axis=2)
u = true_step_outcome(cfg0)
_, _, J_star = optimal(cfg0, P)
T, nS, nA = cfg0.horizon, cfg0.n_states, cfg0.action.n_actions
s0 = int(np.argmax(initial_distribution(cfg0)))
dec = np.array([decode_state(cfg0, s) for s in range(nS)])
M, PP = dec[:, 0], dec[:, 2]
NO = cfg0.state.n_m * cfg0.action.n_intensity


def observe(s, rng):
    m_obs = np.clip(np.rint(M[s] + SIGMA * rng.standard_normal(len(s))), 0, cfg0.state.n_m - 1)
    return (m_obs.astype(int) * cfg0.action.n_intensity + PP[s]).astype(int)


def evaluate(Q, seed):
    rng = np.random.default_rng(10_000 + seed)
    s = np.full(N_EVAL, s0); Y = np.zeros(N_EVAL)
    for t in range(T):
        o = observe(s, rng)
        a = Q[t, o].argmax(1)
        s = np.minimum((cdf[s, a] < rng.random(N_EVAL)[:, None]).sum(1), nS - 1)
        Y += u[s]
    return float(Y.mean())


def run(job):
    arm, k, seed = job
    cfg = cfg0.replace(session=k)
    phi = measured_proxy(cfg)
    rng = np.random.default_rng(100 * seed + k)
    Q = np.zeros((T, NO, nA))
    out, done_ep, ci = [], 0, 0
    while ci < len(CHECK):
        s = np.full(B, s0); Y = np.zeros(B)
        o = observe(s, rng)
        for t in range(T):
            greedy = Q[t, o].argmax(1)
            a = np.where(rng.random(B) < EPS, rng.integers(nA, size=B), greedy)
            s2 = np.minimum((cdf[s, a] < rng.random(B)[:, None]).sum(1), nS - 1)
            o2 = observe(s2, rng)
            Y += u[s2]
            last = (t == T - 1)
            r = Y.copy() if last else np.zeros(B)
            if arm == "pbrs":
                r = r + (0.0 if last else phi[s2]) - phi[s]
            elif arm == "naive":
                r = r + cfg.alpha * phi[s2]
            target = r if last else r + Q[t + 1, o2].max(1)
            flat = o * nA + a
            cnt = np.bincount(flat, minlength=NO * nA)
            tot = np.bincount(flat, weights=target, minlength=NO * nA)
            vis = cnt > 0
            Qt = Q[t].reshape(-1)
            Qt[vis] += LR * (tot[vis] / cnt[vis] - Qt[vis])
            s, o = s2, o2
        done_ep += B
        if done_ep >= CHECK[ci]:
            J = evaluate(Q, seed)
            out.append({"arm": arm, "k": k, "seed": seed, "episodes": CHECK[ci],
                        "J": J, "regret_pct": 100 * (J_star - J) / J_star})
            ci += 1
    return out


if __name__ == "__main__":
    jobs = [(a, k, s) for s in SEEDS for k in (0, 8) for a in ("sparse", "pbrs", "naive")
            if not (a == "sparse" and k == 8)]
    t0 = time.time()
    with open(OUT, "w") as fh, Pool(2) as pool:
        for res in pool.imap_unordered(run, jobs):
            for r in res:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("done %.0fs J*=%.4f" % (time.time() - t0, J_star))
