"""Exact finite-horizon solvers: the oracle, policy evaluation, and regret.

Everything here is backward induction over the tabular core.  No learning, no
sampling, no seeds -- these numbers are exact, which is what lets regret be
reported as a hard quantity rather than an estimate carrying its own error bars.

Why an oracle matters: without an externally defined optimum, training and
evaluating inside a simulator you designed makes every ablation tautological.
Regret against a policy the method never saw is the only simulation result a
reviewer has reason to believe.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .dynamics import build_kernel, initial_distribution
from .rewards import RewardModel, make_reward


def _expected_reward(P: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.einsum("san,san->sa", P, R)


def backward_induction(cfg: Config, P: np.ndarray, reward: RewardModel):
    """Return (policy, V). policy is (T, nS); V is (T+1, nS)."""
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    V = np.zeros((T + 1, nS))
    policy = np.zeros((T, nS), dtype=np.int64)
    Pf = P.reshape(nS * nA, nS)

    # Every scheme here is stationary except PBRS, which differs only on the
    # last step, so the (s,a,s')-contraction is recomputed only when `at(t)`
    # actually returns a different array.  At 336 states that contraction is
    # 8M fused multiply-adds and dominates the solve.
    ER, last_R = None, None
    for t in range(T - 1, -1, -1):
        R = reward.at(t)
        if R is not last_R:
            ER, last_R = _expected_reward(P, R), R
        Q = ER + cfg.gamma * Pf.dot(V[t + 1]).reshape(nS, nA)
        policy[t] = np.argmax(Q, axis=1)
        V[t] = Q[np.arange(nS), policy[t]]
    return policy, V


def evaluate(cfg: Config, P: np.ndarray, reward: RewardModel, policy: np.ndarray):
    """Value of a time-indexed policy under `reward`."""
    T, nS = cfg.horizon, cfg.n_states
    V = np.zeros((T + 1, nS))
    idx = np.arange(nS)
    ER, last_R = None, None
    for t in range(T - 1, -1, -1):
        R = reward.at(t)
        if R is not last_R:
            ER, last_R = _expected_reward(P, R), R
        a = policy[t]
        V[t] = ER[idx, a] + cfg.gamma * P[idx, a, :].dot(V[t + 1])
    return V


def myopic_policy(cfg: Config, P: np.ndarray, reward: RewardModel):
    """The contextual-bandit policy: greedy on the immediate transition reward.

    Comparator for Proposition 5.  At eta = 0 it must coincide with the oracle;
    how fast it falls behind as eta grows is the empirical content of the
    bandit-insufficiency threshold.
    """
    ER = _expected_reward(P, reward.at(0))
    return np.tile(np.argmax(ER, axis=1), (cfg.horizon, 1))


def best_constant_policy(cfg: Config, P: np.ndarray):
    """The best *fixed protocol*: one action, applied in every state at every step.

    This is the baseline the whole closed-loop premise has to beat, and it is a
    far harder comparator than the random policy the first version of the test
    suite used.  It is also an oracle -- it is chosen knowing the subject's
    target -- so a learner is not entitled to it for free.

    It exists here because measuring it changed what this benchmark is allowed
    to claim.  The *adaptivity premium* J* - J(best fixed protocol) is small:
    identically zero for eta <= 0.5 and about 0.6% of J* at eta = 0.8.  The
    reason is structural rather than a matter of tuning -- the plasticity term
    omega * h/3 + omega_x * 1[h=3] depends on the action alone, so most of the
    achievable outcome is won by picking the right protocol rather than by
    changing it at the right moment, and sweeping the effect sizes and adding an
    overtraining term moved the premium only between 0.5% and 2.7%.

    Two consequences are recorded rather than smoothed over.  First, the
    sequential difficulty of this benchmark lives in the *partially observed*
    layer -- a learner must infer (g*, b*) from history before it can play the
    best fixed protocol at all -- not in the tabular core, where the oracle is
    told the target.  Second, and this is the sharper one, the myopic policy of
    Proposition 5 is a *contextual* bandit and loses 8.8% at eta = 0.8, while
    this non-contextual baseline loses 0.6%.  Acting greedily on the context is
    worse here than ignoring it, which is a more interesting claim than the one
    Proposition 5 originally made and is the one the code actually supports.
    """
    # (values are exact -- no sampling, so this baseline carries no error bars)
    T, nS, nA = cfg.horizon, cfg.n_states, cfg.action.n_actions
    values = np.array([true_return(cfg, P, np.full((T, nS), a, dtype=np.int64))
                       for a in range(nA)])
    a_best = int(values.argmax())
    return np.full((T, nS), a_best, dtype=np.int64), float(values[a_best])


def true_return(cfg: Config, P: np.ndarray, policy: np.ndarray) -> float:
    """J_true(pi): expected outcome Y under the true objective."""
    V = evaluate(cfg, P, make_reward(cfg, "outcome"), policy)
    return float(initial_distribution(cfg).dot(V[0]))


def solve(cfg: Config, scheme: str):
    """Optimise under `scheme`, then report the value under the *true* objective."""
    P = build_kernel(cfg)
    policy, _ = backward_induction(cfg, P, make_reward(cfg, scheme))
    return {"kernel": P, "policy": policy, "J_true": true_return(cfg, P, policy)}


def optimal(cfg: Config, P: np.ndarray | None = None):
    P = build_kernel(cfg) if P is None else P
    pi, _ = backward_induction(cfg, P, make_reward(cfg, "outcome"))
    return P, pi, true_return(cfg, P, pi)


def regret_table(cfg: Config, schemes=("outcome", "naive", "pbrs")):
    P, pi_star, J_star = optimal(cfg)
    out = {"J_star": J_star}
    for name in schemes:
        pi, _ = backward_induction(cfg, P, make_reward(cfg, name))
        J = true_return(cfg, P, pi)
        out[name] = {
            "J_true": J,
            "regret": J_star - J,
            "action_agreement": float(np.mean(pi == pi_star)),
        }
    return out


def state_visitation(cfg: Config, P: np.ndarray, policy: np.ndarray):
    """Occupancy measure -- useful for diagnosing *how* a biased policy fails."""
    T, nS = cfg.horizon, cfg.n_states
    d = initial_distribution(cfg)
    occ = np.zeros(nS)
    for t in range(T):
        occ += d
        d = P[np.arange(nS), policy[t], :].T.dot(d)
    occ += d
    return occ / (T + 1)
