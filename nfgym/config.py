"""NF-Gym configuration.

All structural constants of the neurofeedback benchmark live here so that every
experiment reports the exact parameterisation it ran under.

Notation follows the CARE-RL methodology document:
    eta  (carryover)      : within-session persistence of the latent state.
                            eta = 0  -> the problem collapses to a contextual bandit
                            eta -> 1 -> full sequential credit assignment required
    rho  (co-adaptation)  : per-session growth of the coupling between stimulation
                            intensity and the *measured* EEG index. This is the
                            mechanism behind co-adaptive proxy drift (Proposition 4).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActionSpec:
    """Factored action space  A = G x F x D x I."""

    n_region: int = 4      # G  - anatomical region
    n_band: int = 3        # F  - frequency band
    n_direction: int = 2   # D  - up / down regulation      (0 = down, 1 = up)
    n_intensity: int = 3   # I  - low / medium / high

    @property
    def sizes(self):
        return (self.n_region, self.n_band, self.n_direction, self.n_intensity)

    @property
    def n_actions(self):
        g, b, d, i = self.sizes
        return g * b * d * i

    @property
    def factor_names(self):
        return ("region", "band", "direction", "intensity")

    def decode(self, a):
        g, b, d, i = self.sizes
        ai = a % i
        a //= i
        ad = a % d
        a //= d
        ab = a % b
        a //= b
        ag = a
        return (ag, ab, ad, ai)

    def encode(self, ag, ab, ad, ai):
        _, b, d, i = self.sizes
        return ((ag * b + ab) * d + ad) * i + ai


@dataclass(frozen=True)
class StateSpec:
    """Latent tabular state  s = (m, f, p, h).

    m : modulation alignment  (0 .. n_m-1), higher = better self-regulation
    f : fatigue / instability (0 .. n_f-1)
    p : intensity applied at the previous step (0 .. n_intensity-1)
    h : how many of the three protocol factors (region, band, direction) the
        previous action matched to the subject's own target  (0 .. 3)

    p carries no dynamical consequence.  It exists so that the measurement
    artifact -- driving hard inflates the recorded EEG index -- is a *state*
    function, which is what makes potential-based shaping applicable to it and
    the naive scalarised reward vulnerable to it.

    h carries no dynamical consequence either, and exists for a different
    reason: identifiability of action credit.  Without it the trajectory return
    is a function of the observed state sequence alone, a state-only reward
    model already explains almost all of it, and the per-factor credits FRD is
    supposed to expose collapse to the noise floor.  h contributes a plasticity
    bonus to the outcome that is *not* readable from the measurable state, so
    predicting the return requires attributing credit to the protocol factors
    that were actually chosen.  It is deliberately excluded from the feature set
    in `frd.state_features` -- in a real subject you cannot measure whether you
    hit their target, which is the entire inference problem.

    h is a *count*, not a conjunction, and the difference decides Proposition 3.
    A pure AND of region and band -- the first version of this benchmark -- gives
    every factor an unobservable channel only jointly, which is the single
    structure most hostile to an additive model and most congenial to a
    per-action one; with it as the dominant reward term the unstructured
    baseline won at every sample size and FRD's inductive bias could not be
    priced fairly.  A count is mostly additive with a mild superadditive bonus
    at a full match (omega_x), which is both the physiologically defensible
    reading -- a partially matched protocol produces partial plasticity -- and a
    misspecification mild enough that the bias-variance tradeoff the proposition
    describes is actually visible.  It also gives *direction* an unobservable
    channel: previously direction acted only through m, was therefore fully
    explained by the state features, and its credit was identically zero.
    """

    n_m: int = 7
    n_f: int = 4
    n_h: int = 4
    m_base: float = 3.0


@dataclass(frozen=True)
class Config:
    action: ActionSpec = field(default_factory=ActionSpec)
    state: StateSpec = field(default_factory=StateSpec)

    horizon: int = 20              # T, steps per session
    eta: float = 0.8               # carryover coefficient
    rho: float = 0.15              # co-adaptation rate (per session)
    kappa0: float = 0.0            # baseline artifact coupling
    session: int = 0               # k, session index

    # --- true outcome ---------------------------------------------------
    zeta: float = 0.0              # direct fatigue penalty inside Y.  Zero on
                                   # purpose: fatigue must cost the agent only
                                   # through *future* damping, which is exactly
                                   # what a myopic policy cannot see.
    omega: float = 0.45            # plasticity bonus at a *full* protocol match,
                                   # delivered as omega * h / 3 so that each
                                   # matched factor contributes additively.  Not
                                   # readable from the measured state -- see
                                   # StateSpec.h.
    omega_x: float = 0.15          # extra bonus for matching all three factors
                                   # at once.  This is the part of the return
                                   # that lies outside FRD's additive class, so
                                   # it sets how badly FRD is misspecified and
                                   # therefore where the FRD/RRD crossover sits.
                                   # Sweeping it turns "how much bias can the
                                   # constraint absorb?" into an experiment.

    # --- naive scalarised reward ---------------------------------------
    alpha: float = 0.05            # weight on the instantaneous EEG proxy
    beta: float = 1.0              # weight on the delayed clinical outcome

    gamma: float = 1.0             # within-session discount

    # --- dynamics shape -------------------------------------------------
    # These are tuned so that the greedy action is *not* the optimal action at
    # high carryover.  High intensity buys the largest immediate gain in m but
    # drives fatigue to a level where the damping multiplier collapses, so the
    # myopic policy destroys its own future effectiveness.  effect_scale is kept
    # small enough that m does not saturate at the ceiling, which would remove
    # the tradeoff entirely and make Proposition 5 vacuous.
    effect_scale: float = 0.5      # base magnitude of an on-target action
    offtarget_ratio: float = 0.4   # disruption caused by off-target stimulation
    damping: tuple = (1.0, 0.7, 0.35, 0.05)  # effect multiplier by fatigue level
    fatigue_gain: tuple = (-0.6, 0.15, 0.9)  # fatigue change by intensity

    # --- subject context ------------------------------------------------
    target_region: int = 1
    target_band: int = 2
    target_direction: int = 1      # d* = up

    seed: int = 0

    @property
    def n_states(self):
        return (self.state.n_m * self.state.n_f
                * self.action.n_intensity * self.state.n_h)

    def replace(self, **kw):
        from dataclasses import replace as _replace
        return _replace(self, **kw)


def encode_state(cfg, m, f, p, h):
    return ((m * cfg.state.n_f + f) * cfg.action.n_intensity + p) * cfg.state.n_h + h


def decode_state(cfg, s):
    nh = cfg.state.n_h
    ni = cfg.action.n_intensity
    h = s % nh
    s //= nh
    p = s % ni
    s //= ni
    f = s % cfg.state.n_f
    m = s // cfg.state.n_f
    return m, f, p, h


def decode_state_array(cfg, s):
    """Vectorised `decode_state`.  Returns four integer arrays.

    The scalar version inside a Python loop was the dominant cost of the E3
    sweep -- it runs once per (episode, step) per model fit, which at eleven
    seeds is several million iterations.  Identical arithmetic, no behavioural
    difference.
    """
    import numpy as _np

    s = _np.asarray(s, dtype=_np.int64)
    nh = cfg.state.n_h
    ni = cfg.action.n_intensity
    h = s % nh
    s = s // nh
    p = s % ni
    s = s // ni
    f = s % cfg.state.n_f
    m = s // cfg.state.n_f
    return m, f, p, h


def decode_action_array(cfg, a):
    """Vectorised `ActionSpec.decode`.  Returns an (..., 4) integer array."""
    import numpy as _np

    a = _np.asarray(a, dtype=_np.int64)
    _g, b, d, i = cfg.action.sizes
    ai = a % i
    a = a // i
    ad = a % d
    a = a // d
    ab = a % b
    ag = a // b
    return _np.stack([ag, ab, ad, ai], axis=-1)
