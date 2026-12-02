"""Ground-truth variants for the CIBM revision (E15-E17).

Reviewer 1 (IEEE Access, Nov 2026) pointed out that in the default benchmark
region, band and direction enter the return through the match count h, which is
additive by construction, and that FRD uses the same additive class -- so the
identification result follows from the design.  These variants change ONLY the
rule that maps (region, band, direction) to the latent plasticity code h, and
the outcome weight attached to each code, so that the return is no longer
additive in the anatomical factors.  Dynamics of m and f, the artifact, the
horizon and the feature map seen by every estimator are unchanged.

  additive     the default: h = number of matched factors,
               plasticity = omega*h/3 + omega_x*1[h=3]
  conjunctive  plasticity only at a full match: omega_c*1[all three match]
               (omega_c = omega + omega_x, so the oracle's plasticity is equal)
  crossed      the right band depends on the region: b*(g) = (b* + g - g*) mod 3.
               Averaged over regions every band is right equally often, so the
               band main effect carries no information about b*.
  antagonistic the right direction depends on the band: d*(b) = d* at b = b*,
               1 - d* elsewhere.  Averaged over bands the WRONG direction has the
               larger main effect, so an additive readout is confidently wrong.

In every variant h is a code in {0,1,2,3} stored in the state exactly where the
default stores the count, so the decomposers' feature map (which discards h)
needs no change.
"""
from __future__ import annotations

import numpy as np

from .config import Config, decode_state, encode_state
from .dynamics import _stochastic_round, effect_on_alignment

VARIANTS = ("additive", "conjunctive", "crossed", "antagonistic")


def hit_code(cfg: Config, variant: str, ag: int, ab: int, ad: int) -> int:
    g0, b0, d0 = cfg.target_region, cfg.target_band, cfg.target_direction
    nb = cfg.action.n_band
    if variant == "additive":
        return int(ag == g0) + int(ab == b0) + int(ad == d0)
    if variant == "conjunctive":
        return 3 if (ag == g0 and ab == b0 and ad == d0) else 0
    if variant == "crossed":
        b_star = (b0 + ag - g0) % nb
        return int(ag == g0) + int(ab == b_star) + int(ad == d0)
    if variant == "antagonistic":
        d_star = d0 if ab == b0 else 1 - d0
        return int(ag == g0) + int(ab == b0) + int(ad == d_star)
    raise ValueError(variant)


def build_kernel_v(cfg: Config, variant: str):
    nS, nA = cfg.n_states, cfg.action.n_actions
    P = np.zeros((nS, nA, nS))
    n_m, n_f = cfg.state.n_m, cfg.state.n_f
    for s in range(nS):
        m, f, _p, _h = decode_state(cfg, s)
        for a in range(nA):
            ag, ab, ad, ai = cfg.action.decode(a)
            delta = effect_on_alignment(cfg, f, ag, ab, ad, ai)
            hit = hit_code(cfg, variant, ag, ab, ad)
            m_next = cfg.eta * m + (1.0 - cfg.eta) * cfg.state.m_base + delta
            f_next = cfg.eta * (f + cfg.fatigue_gain[ai])
            for mv, pm in _stochastic_round(m_next, 0, n_m - 1):
                for fv, pf in _stochastic_round(f_next, 0, n_f - 1):
                    P[s, a, encode_state(cfg, mv, fv, ai, hit)] += pm * pf
    return P


def true_step_outcome_v(cfg: Config, variant: str):
    nS = cfg.n_states
    u = np.zeros(nS)
    for s in range(nS):
        m, f, _p, h = decode_state(cfg, s)
        reg = m / (cfg.state.n_m - 1)
        if variant == "conjunctive":
            plast = (cfg.omega + cfg.omega_x) * float(h == 3)
        else:
            plast = cfg.omega * (h / 3) + cfg.omega_x * float(h == 3)
        u[s] = (reg + plast) / cfg.horizon
    return u
