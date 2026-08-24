"""Reward schemes under comparison.

Each scheme is a transition reward r_t(s, a, s'), exposed through `at(t)` so
that a scheme may depend on the step index without materialising a
(T, |S|, |A|, |S|) tensor.

    outcome   r = beta * u(s')                                (sparse ground truth)
    naive     r = beta * u(s') + alpha * Phi(s')              (weighted sum -- misspecified)
    pbrs      r = beta * u(s') + gamma * Phi(s') - Phi(s)     (policy-invariant)

A detail that is easy to get wrong and that reviewers do check: in an episodic
task, potential-based shaping is policy-invariant only if the potential of the
absorbing post-terminal state is zero.  Otherwise the shaping sum telescopes to
gamma^T * Phi(s_T) - Phi(s_0), whose first term is policy-dependent, and the
shaping quietly rewards *ending* in a high-potential state.  `PBRSReward`
therefore uses  -Phi(s)  on the final transition.  `test_propositions.py`
verifies the resulting invariance numerically, and also verifies that dropping
this convention breaks it -- which is the honest way to show the detail matters.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .dynamics import measured_proxy, true_step_outcome


class RewardModel:
    """Base: a time-indexed transition reward."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def at(self, t: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class _StationaryReward(RewardModel):
    def __init__(self, cfg: Config, r_next: np.ndarray):
        super().__init__(cfg)
        self._r = np.broadcast_to(r_next[None, None, :],
                                  (cfg.n_states, cfg.action.n_actions, cfg.n_states))

    def at(self, t: int) -> np.ndarray:
        return self._r


class OutcomeReward(_StationaryReward):
    def __init__(self, cfg: Config):
        super().__init__(cfg, cfg.beta * true_step_outcome(cfg))


class NaiveReward(_StationaryReward):
    def __init__(self, cfg: Config):
        u = true_step_outcome(cfg)
        phi = measured_proxy(cfg)
        super().__init__(cfg, cfg.beta * u + cfg.alpha * phi)


class PBRSReward(RewardModel):
    """beta * u(s') + gamma * Phi(s') - Phi(s), with Phi(absorbing) = 0."""

    def __init__(self, cfg: Config, zero_terminal_potential: bool = True):
        super().__init__(cfg)
        u = true_step_outcome(cfg)
        phi = measured_proxy(cfg)
        nS, nA = cfg.n_states, cfg.action.n_actions
        base = cfg.beta * u[None, None, :] - phi[:, None, None]
        self._mid = np.broadcast_to(base + cfg.gamma * phi[None, None, :], (nS, nA, nS))
        if zero_terminal_potential:
            self._last = np.broadcast_to(base, (nS, nA, nS))
        else:
            self._last = self._mid

    def at(self, t: int) -> np.ndarray:
        return self._last if t == self.cfg.horizon - 1 else self._mid


class TabularReward(_StationaryReward):
    """Wrap an arbitrary r(s, a) table -- e.g. a learned return decomposition --
    so it can be fed to the exact solvers and scored by downstream regret."""

    def __init__(self, cfg: Config, r_sa: np.ndarray):
        RewardModel.__init__(self, cfg)
        self._r = np.broadcast_to(np.asarray(r_sa)[:, :, None],
                                  (cfg.n_states, cfg.action.n_actions, cfg.n_states))


SCHEMES = {
    "outcome": OutcomeReward,
    "naive": NaiveReward,
    "pbrs": PBRSReward,
}


def make_reward(cfg: Config, scheme: str, **kw) -> RewardModel:
    return SCHEMES[scheme](cfg, **kw)
