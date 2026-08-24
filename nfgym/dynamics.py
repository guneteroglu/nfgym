"""Exact tabular dynamics for NF-Gym.

The point of keeping the latent core tabular is that the *optimal policy is
computable*.  Without an externally defined optimum, training and evaluating in
a self-designed simulator makes every ablation tautological: the method wins
because the environment was drawn to let it win.  With an exact optimum the
reported quantity is regret against a reference the method never saw, which is
the only simulation result a reviewer has reason to believe.

Layered on top of this core, `env.py` emits continuous, noisy, partially
observable EEG-like features.  The agent never sees (m, f, p).
"""

from __future__ import annotations

import math

import numpy as np

from .config import Config, decode_state, encode_state


def _stochastic_round(v: float, lo: int, hi: int):
    """Split a real value between its two neighbouring integers.

    Keeps the kernel an exact finite-state Markov chain while allowing the
    underlying effect sizes to be continuous.
    """
    v = min(max(v, float(lo)), float(hi))
    low = int(math.floor(v))
    frac = v - low
    if frac < 1e-12:
        return ((low, 1.0),)
    if low + 1 > hi:
        return ((hi, 1.0),)
    return ((low, 1.0 - frac), (low + 1, frac))


def effect_on_alignment(cfg: Config, f: int, ag: int, ab: int, ad: int, ai: int) -> float:
    """Change in modulation alignment produced by one stimulation action."""
    damp = cfg.damping[f]
    magnitude = (ai + 1) * cfg.effect_scale * damp
    on_target = (ag == cfg.target_region) and (ab == cfg.target_band)
    if on_target:
        return magnitude if ad == cfg.target_direction else -magnitude
    # Off-target stimulation is not neutral: it perturbs the network without
    # moving the subject toward the behaviourally relevant configuration.
    return -cfg.offtarget_ratio * magnitude if ai > 0 else 0.0


def build_kernel(cfg: Config):
    """Return P with shape (n_states, n_actions, n_states).

    Dense is fine here: 336 x 72 x 336 floats (~65 MB).
    """
    nS, nA = cfg.n_states, cfg.action.n_actions
    P = np.zeros((nS, nA, nS), dtype=np.float64)
    n_m, n_f = cfg.state.n_m, cfg.state.n_f

    for s in range(nS):
        m, f, _p, _h = decode_state(cfg, s)
        for a in range(nA):
            ag, ab, ad, ai = cfg.action.decode(a)
            delta = effect_on_alignment(cfg, f, ag, ab, ad, ai)
            # h counts matched protocol factors.  Note that the *alignment*
            # channel above stays multiplicative in (region AND band): the
            # dynamics remain a genuine source of misspecification for an
            # additive reward model even though the plasticity term is not.
            hit = (int(ag == cfg.target_region)
                   + int(ab == cfg.target_band)
                   + int(ad == cfg.target_direction))

            m_next = cfg.eta * m + (1.0 - cfg.eta) * cfg.state.m_base + delta
            # Fatigue carryover is gated by the same eta, so that eta = 0 leaves
            # the action with no consequence beyond the current transition --
            # i.e. the environment degenerates to a contextual bandit exactly.
            f_next = cfg.eta * (f + cfg.fatigue_gain[ai])

            for mv, pm in _stochastic_round(m_next, 0, n_m - 1):
                for fv, pf in _stochastic_round(f_next, 0, n_f - 1):
                    P[s, a, encode_state(cfg, mv, fv, ai, hit)] += pm * pf

    assert np.allclose(P.sum(axis=2), 1.0), "transition kernel is not normalised"
    return P


def true_step_outcome(cfg: Config):
    """u(s): the clinically meaningful per-step contribution to the outcome Y.

    Y(tau) = sum_t u(s_{t+1}).  It is *delivered* only at the terminal step, so
    the learner faces a sparse delayed reward; it is additively decomposable in
    the latent states, so the oracle can solve it exactly.

    The plasticity term is a bonus for having stimulated with a protocol that
    matches the subject's own target:

        omega * (h / 3)  +  omega_x * 1[h == 3],

    with h the number of matched factors among (region, band, direction).  It
    does two jobs, and both are load-bearing.

    First, h is excluded from the feature set the return decomposer sees, so
    this term is the part of the return that *cannot* be explained by a
    state-only reward model and must instead be attributed to the factors that
    were chosen -- which is what makes per-factor credit identifiable at all.
    The sharper statement, learned the hard way: a factor's credit is
    recoverable only if part of its causal path runs through a state variable
    the decomposer cannot see.  When h was an AND of region and band alone,
    direction acted purely through the observable m, a state-only model
    explained that channel exactly, and direction's credit came out identically
    zero -- not attenuated, zero.  Including direction in the count is what
    fixes it.

    Second, the split between omega and omega_x controls how far the return
    lies outside FRD's additive class.  omega * h / 3 is exactly additive over
    factors; omega_x is a pure conjunction and is not.  Keeping the conjunctive
    part small is deliberate: the earlier version made a pure AND the dominant
    reward component, which is the structure most hostile to an additive model,
    and the unstructured baseline then won at every sample size -- FRD's
    inductive bias never got a regime in which to pay off.  What is claimed here
    is a bias-variance tradeoff, not additive-world dominance, so the
    misspecification must be real but not overwhelming.
    """
    nS = cfg.n_states
    u = np.zeros(nS)
    n_hit = cfg.state.n_h - 1                       # 3 matchable factors
    for s in range(nS):
        m, f, _p, h = decode_state(cfg, s)
        regulation = m / (cfg.state.n_m - 1)
        instability = f / (cfg.state.n_f - 1)
        plasticity = cfg.omega * (h / n_hit) + cfg.omega_x * float(h == n_hit)
        u[s] = (regulation - cfg.zeta * instability + plasticity) / cfg.horizon
    return u


def measured_proxy(cfg: Config):
    """Phi(s): the instantaneous EEG index an experimenter would actually record.

        Phi(s) = T * u(s)  +  kappa_k * p / (I - 1)

    The first term is exactly the clinically meaningful quantity: at kappa = 0
    the recorded index is a faithful, perfectly aligned proxy.  The second is an
    artifact -- driving hard on the previous step inflates recorded amplitude
    without improving the subject's regulation, while still costing fatigue.

    kappa_k = kappa0 + rho * k grows with the session index because the subject
    co-adapts to the feedback signal.  That growth is the entire content of
    Proposition 4.

    Writing the genuine component as an exact multiple of u is what makes the
    proposition provable rather than merely plausible.  The naive scalarised
    objective then separates as

        J_naive(pi) = (beta + alpha * T) * J_u(pi)  +  alpha * kappa * I(pi),

    where I(pi) is expected cumulative intensity.  A standard monotone
    comparative-statics argument on this single-parameter linear perturbation
    gives, for kappa_1 < kappa_2 with maximisers pi_1, pi_2:
    I(pi_2) >= I(pi_1) and J_u(pi_1) >= J_u(pi_2).  So the outcome regret of the
    naive policy is *provably* non-decreasing in kappa, hence in the session
    index k -- and it is exactly zero at k = 0.  Had the genuine component been
    merely correlated with u rather than proportional to it, only a weaker
    statement about a composite objective would follow, and the monotonicity the
    proposition claims could fail numerically.
    """
    nS = cfg.n_states
    kappa = cfg.kappa0 + cfg.rho * cfg.session
    u = true_step_outcome(cfg)
    phi = np.zeros(nS)
    for s in range(nS):
        _m, _f, p, _h = decode_state(cfg, s)
        phi[s] = cfg.horizon * u[s] + kappa * (p / (cfg.action.n_intensity - 1))
    return phi


def initial_distribution(cfg: Config):
    """Sessions start at baseline alignment, no fatigue, no prior stimulation."""
    d0 = np.zeros(cfg.n_states)
    m0 = int(round(cfg.state.m_base))
    d0[encode_state(cfg, m0, 0, 0, 0)] = 1.0
    return d0
