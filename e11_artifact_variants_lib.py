"""Reward classes shared by E11 and E20 (same arithmetic as e11_artifact_variants.py)."""
import numpy as np
from nfgym.rewards import RewardModel


class Naive(RewardModel):
    def __init__(self, cfg, P, u, phi):
        super().__init__(cfg)
        nS, nA = cfg.n_states, cfg.action.n_actions
        r = cfg.beta * u + cfg.alpha * phi
        self._r = np.broadcast_to(r[None, None, :], (nS, nA, nS))

    def at(self, t):
        return self._r


class PBRS(RewardModel):
    def __init__(self, cfg, P, u, phi):
        super().__init__(cfg)
        nS, nA = cfg.n_states, cfg.action.n_actions
        base = cfg.beta * u[None, None, :] - phi[:, None, None]
        self._mid = np.broadcast_to(base + cfg.gamma * phi[None, None, :], (nS, nA, nS))
        self._last = np.broadcast_to(base, (nS, nA, nS))

    def at(self, t):
        return self._last if t == self.cfg.horizon - 1 else self._mid
