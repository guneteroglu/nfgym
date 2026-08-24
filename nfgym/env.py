"""NF-Gym: the observable environment.

The tabular core in `dynamics.py` is the ground truth.  The agent never sees it.
What the agent sees is a noisy multichannel EEG-like feature vector, which makes
the learning problem a POMDP:

  * the subject-specific target (g*, b*) is not disclosed and must be inferred
    from the interaction history;
  * the latent alignment m is observed only through contaminated band powers;
  * the outcome Y arrives once, at the end of the session.

Gymnasium is used if installed, but is not required -- the class implements the
standard reset/step contract either way, so the file runs in a bare numpy
environment.
"""

from __future__ import annotations

import numpy as np

from .config import Config, decode_state
from .dynamics import (
    build_kernel,
    initial_distribution,
    measured_proxy,
    true_step_outcome,
)

try:  # pragma: no cover - convenience only
    import gymnasium as gym

    _Base = gym.Env
    _HAS_GYM = True
except Exception:  # pragma: no cover
    _Base = object
    _HAS_GYM = False


class NeurofeedbackEnv(_Base):
    """Delayed-outcome, factored-action neurofeedback session.

    reward_mode:
        "sparse"  -- 0 everywhere, Y at the terminal step        (ground truth)
        "naive"   -- alpha * Phi(s') per step, plus Y            (misspecified)
        "pbrs"    -- potential-based shaping, plus Y             (policy-invariant)
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: Config | None = None, reward_mode: str = "sparse",
                 obs_noise: float = 0.05, seed: int | None = None):
        self.cfg = cfg or Config()
        self.reward_mode = reward_mode
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng(self.cfg.seed if seed is None else seed)

        self.P = build_kernel(self.cfg)
        self.u = true_step_outcome(self.cfg)
        self.phi = measured_proxy(self.cfg)
        self.d0 = initial_distribution(self.cfg)

        self.n_channels = self.cfg.action.n_region * self.cfg.action.n_band
        self.obs_dim = self.n_channels + 3

        if _HAS_GYM:
            self.action_space = gym.spaces.Discrete(self.cfg.action.n_actions)
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
            )

        self._s = None
        self._t = 0
        self._return = 0.0

    # ------------------------------------------------------------------ obs
    def _observe(self):
        cfg = self.cfg
        m, f, p, _h = decode_state(cfg, self._s)
        alignment = m / (cfg.state.n_m - 1)
        artifact = (cfg.kappa0 + cfg.rho * cfg.session) * (p / (cfg.action.n_intensity - 1))

        chan = np.full(self.n_channels, 0.25)
        target = cfg.target_region * cfg.action.n_band + cfg.target_band
        chan[target] += alignment
        chan += artifact  # the artifact is broadband -- it does not localise
        chan += self.rng.normal(0.0, self.obs_noise, self.n_channels)

        extras = np.array([
            self.phi[self._s] + self.rng.normal(0.0, self.obs_noise),
            f / (cfg.state.n_f - 1) + self.rng.normal(0.0, self.obs_noise),
            self._t / cfg.horizon,
        ])
        return np.concatenate([chan, extras]).astype(np.float32)

    # ---------------------------------------------------------------- gym api
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._s = int(self.rng.choice(len(self.d0), p=self.d0))
        self._t = 0
        self._return = 0.0
        return self._observe(), {"latent": self._s}

    def step(self, action: int):
        cfg = self.cfg
        s = self._s
        s_next = int(self.rng.choice(self.P.shape[2], p=self.P[s, action]))

        step_outcome = self.u[s_next]
        self._return += step_outcome
        self._t += 1
        terminated = self._t >= cfg.horizon

        if self.reward_mode == "sparse":
            reward = self._return if terminated else 0.0
        elif self.reward_mode == "naive":
            reward = cfg.alpha * self.phi[s_next] + (cfg.beta * self._return if terminated else 0.0)
        elif self.reward_mode == "pbrs":
            # Phi(absorbing) = 0 on the final transition, otherwise the shaping
            # sum keeps a policy-dependent Phi(s_T) term and invariance fails.
            phi_next = 0.0 if terminated else self.phi[s_next]
            shaping = cfg.gamma * phi_next - self.phi[s]
            reward = shaping + (cfg.beta * self._return if terminated else 0.0)
        else:
            raise ValueError(f"unknown reward_mode {self.reward_mode!r}")

        self._s = s_next
        info = {
            "latent": s_next,
            "step_outcome": step_outcome,
            "proxy": self.phi[s_next],
            "outcome": self._return if terminated else None,
        }
        return self._observe(), float(reward), terminated, False, info


# --------------------------------------------------------------------- data
def collect_trajectories(cfg: Config, policy=None, n_episodes: int = 400,
                         epsilon: float = 0.4, seed: int = 0,
                         P: np.ndarray | None = None):
    """Generate an offline dataset the way a real neurofeedback lab would.

    The behaviour policy is a noisy version of some clinician heuristic, never
    the optimal policy -- otherwise offline RL and behaviour cloning become
    indistinguishable and the benchmark says nothing.

    Returns a dict of arrays with one row per (episode, step) and the terminal
    return repeated across the episode, which is the format the return
    decomposition methods consume.

    `P` may be passed in; it is a pure function of cfg, and rebuilding it once
    per dataset dominates the cost of a multi-seed sweep.
    """
    rng = np.random.default_rng(seed)
    P = build_kernel(cfg) if P is None else P
    u = true_step_outcome(cfg)
    d0 = initial_distribution(cfg)
    nS, nA = cfg.n_states, cfg.action.n_actions
    T = cfg.horizon

    states = np.zeros((n_episodes, T), dtype=np.int64)
    actions = np.zeros((n_episodes, T), dtype=np.int64)
    next_states = np.zeros((n_episodes, T), dtype=np.int64)
    returns = np.zeros(n_episodes)

    # Sampling by inverse CDF rather than rng.choice: identical distribution,
    # but choice re-validates the probability vector on every one of the ~700k
    # calls an eleven-seed sweep makes, and that validation dominated the run.
    cdf = np.cumsum(P, axis=2)
    d0_cdf = np.cumsum(d0)

    for ep in range(n_episodes):
        s = int(np.searchsorted(d0_cdf, rng.random()))
        total = 0.0
        for t in range(T):
            if policy is None or rng.random() < epsilon:
                a = int(rng.integers(nA))
            else:
                a = int(policy[t, s])
            s_next = min(int(np.searchsorted(cdf[s, a], rng.random())), nS - 1)
            states[ep, t] = s
            actions[ep, t] = a
            next_states[ep, t] = s_next
            total += u[s_next]
            s = s_next
        returns[ep] = total

    return {
        "states": states,
        "actions": actions,
        "next_states": next_states,
        "returns": returns,
        "true_step_reward": u[next_states],  # held out; used only for evaluation
    }
