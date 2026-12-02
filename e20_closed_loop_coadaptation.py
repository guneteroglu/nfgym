"""E20 (CIBM revision): co-adaptation that depends on the controller.

Reviewer 1 (IEEE Access): "the co-adaptation term in Section II-B does not
depend on the controller", so the model does not contain the participant who
learns from the same signal.  Here the artifact loading grows with the artifact
exposure the deployed controller actually produced in the previous session:

    kappa_{k+1} = kappa_k + rho * Ibar(pi_k) / Ibar(pi*)

Ibar is the mean applied intensity (0..1) of the policy deployed in session k
and pi* the outcome-optimal policy.  A controller that drives no harder than
pi* reproduces the original schedule kappa_k = rho*k exactly, so that schedule
is the special case of a controller that does not exploit the artifact; a
controller that escalates accelerates its own corruption.  Exact backward
induction, no seeds.  Arms: naive (closed loop), pbrs (closed loop), naive with
the original exogenous schedule (reference).
"""
import csv, os
import numpy as np
from nfgym.config import Config, decode_state
from nfgym.dynamics import build_kernel, true_step_outcome, initial_distribution
from nfgym.solvers import backward_induction, true_return, optimal
from e11_artifact_variants_lib import Naive, PBRS

cfg = Config()
P = build_kernel(cfg)
_, pi_star, J_star = optimal(cfg, P)
u = true_step_outcome(cfg)
nS, nA, T = cfg.n_states, cfg.action.n_actions, cfg.horizon
dec = np.array([decode_state(cfg, s) for s in range(nS)])
psi = dec[:, 2] / (cfg.action.n_intensity - 1)
load = np.array([cfg.action.decode(a)[3] for a in range(nA)]) / (cfg.action.n_intensity - 1)


def mean_load(pi):
    d = initial_distribution(cfg).copy(); tot = 0.0
    for t in range(T):
        tot += float(d @ load[pi[t]])
        d = P[np.arange(nS), pi[t], :].T @ d
    return tot / T


I_star = mean_load(pi_star)
K = 33
rows = []
for arm in ("naive_closed", "pbrs_closed", "naive_exogenous"):
    kappa = cfg.kappa0
    for k in range(K):
        if arm == "naive_exogenous":
            kappa = cfg.kappa0 + cfg.rho * k
        phi = T * u + kappa * psi
        model = PBRS(cfg, P, u, phi) if arm.startswith("pbrs") else Naive(cfg, P, u, phi)
        pi, _ = backward_induction(cfg, P, model)
        J = true_return(cfg, P, pi)
        Ib = mean_load(pi)
        rows.append({"arm": arm, "k": k, "kappa": kappa, "regret": J_star - J,
                     "regret_pct": 100 * (J_star - J) / J_star, "mean_intensity_0_2": 2 * Ib})
        if arm != "naive_exogenous":
            kappa = kappa + cfg.rho * Ib / I_star
out = os.environ.get("E20_OUT", "results/e20_closed_loop.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("J*=%.4f  I*=%.3f" % (J_star, 2 * I_star))
for r in rows:
    if r["k"] in (0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32):
        print("%-16s k=%2d kappa=%.2f regret=%.2f%% intensity=%.2f" % (
            r["arm"], r["k"], r["kappa"], r["regret_pct"], r["mean_intensity_0_2"]))
