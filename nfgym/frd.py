"""Factored Return Decomposition (FRD).

Return decomposition asks: given only a trajectory-level return R(tau), what was
each *step* worth?  Randomized Return Decomposition answers it with an
unstructured per-step model r_hat(s, a).

FRD constrains that model to the additively factored class

        r_hat(s, a) = sum_j  r_hat^j(s, a_j),      j in {region, band, direction, intensity}

and fits it against the same trajectory-return regression

        L(theta) = E_tau [ ( R(tau) - (T/m) * sum_{t in I_m} r_hat(s_t, a_t) )^2 ].

Two things follow, and they are the reason this is the paper's backbone rather
than an implementation detail.

1.  The redistributed reward is additively decomposable over action factors *by
    construction*.  The linear Q-decomposition result for factored action spaces
    assumes exactly that property of the reward; here it is manufactured rather
    than assumed, so the remaining zero-bias condition reduces to the transition
    factorisation alone.  (Proposition 3.)

2.  The explanation is the model.  r_hat^region(s, g) *is* the credit assigned to
    choosing region g in state s -- not a post-hoc surrogate distilled from a
    black box, so there is no fidelity gap to measure and no faithfulness
    objection to answer.

Identifiability, stated plainly because it changes what may be claimed:

  (a) The decomposition is unique only up to constants shifting between factors.
      Factor credits are therefore reported after centering within each factor.
      Comparisons across values of the *same* factor are meaningful; the
      absolute level of a single factor is not.

  (b) More seriously: whatever part of R(tau) is a function of the *observed*
      state sequence is explained by a state-only r_hat, and action credit is
      identified only by the residue.  Sharpened, and this is the operative rule
      for anyone building on this: an action factor's credit is recoverable only
      if part of its causal path runs through a state variable the decomposer
      cannot see.  Here that variable is h.  When h counted only (region AND
      band), direction influenced the return solely through the observable
      alignment m, a state-only model absorbed that channel exactly, and
      direction's credit came out as identically zero -- total
      non-identification, not attenuation.  Any claim of the form "FRD recovers
      the true per-step reward" is consequently a claim about one member of an
      equivalence class, and which member depends on what the features hide.

`downstream_regret` exists because of (b).  The identifiable question is not
whether r_hat equals r*, but whether a policy trained on r_hat loses less to the
oracle -- and that number is invariant to the unidentified direction.  Reward
recovery R^2 is retained as a secondary diagnostic, not as the headline.
"""

from __future__ import annotations

import numpy as np

from .config import Config, decode_action_array, decode_state_array


def state_features(cfg: Config, states: np.ndarray, observe_hit: bool = False):
    """psi(s). Deliberately small and smooth -- the point is credit structure,
    not function-approximator capacity.

    The latent match count h is decoded and then *discarded*.  This is not an
    oversight.  In a real subject you cannot measure whether a given montage hit
    that subject's own target; if you could, there would be no inference
    problem.  Because the plasticity term enters the return and cannot be read
    off psi, the only way to predict it is to attribute credit to the protocol
    factors that were actually selected -- which is precisely the quantity FRD
    is supposed to expose.

    `observe_hit=True` puts h back in, and exists as a *positive control* -- but
    only in combination with `action_aware=False`, and the reason is worth
    recording because the first version of this control was confounded and
    passed nothing.

    The naive control was: refit the factored model with h in psi and check that
    the per-factor credits collapse.  They do not, and they should not.  psi is
    replicated inside *every* action-factor block, so handing the model h does
    not produce a state-only model -- it hands each factor block an h-column,
    and since matching a factor raises h, the block loads that column
    differently for the matching value.  The credit simply re-expresses itself
    through the new feature.  Measured: total centred credit spread 0.02505
    without h, 0.02797 with it.  A control that an action-aware model can route
    around is not a control.

    The valid version compares two *action-free* models (`action_aware=False`),
    with and without h, on trajectory-return R^2 (`return_r2`).  That isolates
    the claim: h is the part of the return no function of the observable state
    can explain, and it is therefore the entire budget from which per-factor
    credit is paid.
    """
    arr = np.asarray(states)
    mi, fi, pi, hi = decode_state_array(cfg, arr.reshape(-1))
    m, f, p, h = (mi.astype(float), fi.astype(float),
                  pi.astype(float), hi.astype(float))
    m = m / (cfg.state.n_m - 1)
    f = f / (cfg.state.n_f - 1)
    p = p / (cfg.action.n_intensity - 1)
    cols = [np.ones_like(m), m, m ** 2, f, p]
    if observe_hit:
        # Both the additive and the conjunctive part of the plasticity term, so
        # the control is decisive: the state features then span the whole of it
        # and any surviving per-factor credit needs another explanation.
        n_hit = cfg.state.n_h - 1
        cols += [h / n_hit, (h == n_hit).astype(float)]
    psi = np.stack(cols, axis=1)
    return psi.reshape(*arr.shape, psi.shape[-1])


class ReturnDecomposer:
    """Least-squares return decomposition.

    factored=True  -> FRD  (parameters: sum_j n_j * d)
    factored=False -> unstructured RRD baseline (parameters: |A| * d)
    """

    def __init__(self, cfg: Config, factored: bool = True, ridge: float = 1e-3,
                 observe_hit: bool = False, action_aware: bool = True):
        self.cfg = cfg
        self.factored = factored
        self.ridge = ridge
        self.observe_hit = observe_hit
        self.action_aware = action_aware
        self.d = 7 if observe_hit else 5  # dimension of psi
        if not action_aware:
            # r_hat(s, a) = w . psi(s): no action dependence at all.  This is the
            # reference the identifiability argument is about -- see
            # `return_r2` and the positive control in test_propositions.py.
            self.blocks = [1]
            self.names = ["state"]
        elif factored:
            self.blocks = list(cfg.action.sizes)          # (4, 3, 2, 3)
            self.names = list(cfg.action.factor_names)
        else:
            self.blocks = [cfg.action.n_actions]
            self.names = ["joint"]
        self.offsets = np.cumsum([0] + [b * self.d for b in self.blocks])
        self.n_params = int(self.offsets[-1])
        self.w = np.zeros(self.n_params)

    # ------------------------------------------------------------ design
    def _factor_values(self, actions: np.ndarray) -> np.ndarray:
        """(..., n_factors) integer codes for each action."""
        arr = np.asarray(actions)
        if not self.action_aware:
            return np.zeros(arr.shape + (1,), dtype=np.int64)
        if not self.factored:
            return arr.reshape(arr.shape + (1,)).astype(np.int64)
        return decode_action_array(self.cfg, arr)

    def step_design(self, states, actions) -> np.ndarray:
        """Per-step feature row x(s, a) such that r_hat = w . x(s, a)."""
        psi = state_features(self.cfg, states, self.observe_hit)   # (..., d)
        codes = self._factor_values(actions)                   # (..., n_blocks)
        shape = psi.shape[:-1]
        X = np.zeros(shape + (self.n_params,))
        for j, _size in enumerate(self.blocks):
            base = self.offsets[j] + codes[..., j] * self.d    # (...)
            idx = base[..., None] + np.arange(self.d)          # (..., d)
            np.put_along_axis(X, idx.astype(np.int64), psi, axis=-1)
        return X

    # ------------------------------------------------------------- fitting
    def fit(self, data: dict, subset_size: int | None = None, draws: int = 1,
            seed: int = 0):
        """Regress trajectory returns on summed per-step features.

        subset_size = m implements the randomized-subset estimator; m = T (the
        default) is the exact full-trajectory version, which for a linear model
        is solvable in closed form and therefore free of optimisation noise.
        """
        rng = np.random.default_rng(seed)
        states, actions = data["states"], data["actions"]
        returns = data["returns"]
        n_ep, T = states.shape
        m = T if subset_size is None else int(subset_size)

        rows, targets = [], []
        for _ in range(draws):
            if m == T:
                X = self.step_design(states, actions).sum(axis=1)
                rows.append(X)
                targets.append(returns)
            else:
                idx = np.argsort(rng.random((n_ep, T)), axis=1)[:, :m]
                sub_s = np.take_along_axis(states, idx, axis=1)
                sub_a = np.take_along_axis(actions, idx, axis=1)
                X = self.step_design(sub_s, sub_a).sum(axis=1) * (T / m)
                rows.append(X)
                targets.append(returns)

        X = np.concatenate(rows, axis=0)
        y = np.concatenate(targets, axis=0)
        A = X.T @ X + self.ridge * np.eye(self.n_params)
        self.w = np.linalg.solve(A, X.T @ y)
        return self

    # ---------------------------------------------------------- prediction
    def predict(self, states, actions):
        return self.step_design(states, actions) @ self.w

    def factor_credit(self, states, factor: str):
        """r_hat^j(s, a_j) for every value of one factor, averaged over states.

        This is the explanation object.  It is produced by the same parameters
        that generate the policy's reward signal, so no fidelity metric is
        required to justify reading it.

        `states` must be a *sample from the behaviour distribution*, not
        `arange(n_states)`.  The model was fit only where data exist; psi
        contains an m^2 term, so averaging it uniformly over the whole state
        space weights extrapolation regions -- states the behaviour policy
        essentially never visits -- as heavily as the data.  Doing that was
        enough to flip the argmax of the region and direction credits in an
        earlier version of this code, which is a diagnostic artifact and not a
        property of the decomposition.
        """
        j = self.names.index(factor)
        psi = state_features(self.cfg, np.asarray(states).reshape(-1),
                             self.observe_hit)
        size = self.blocks[j]
        credits = np.zeros(size)
        for v in range(size):
            lo = self.offsets[j] + v * self.d
            credits[v] = float(np.mean(psi @ self.w[lo:lo + self.d]))
        return credits - credits.mean()  # centered: see identifiability note


def return_r2(model: ReturnDecomposer, data: dict) -> float:
    """R^2 of the model's *trajectory return* prediction on held-out episodes.

    This is the quantity the identifiability argument is actually about, and it
    is not the same as `evaluate_recovery`'s per-step R^2.  The claim is:
    whatever part of R(tau) a model with no action dependence can already
    explain is a part for which action credit is unidentified.  Comparing a
    state-only model with and without the latent match count h in psi therefore
    measures exactly how much of the return h is responsible for -- which is the
    budget out of which every per-factor credit must be paid.
    """
    pred = model.step_design(data["states"], data["actions"]).sum(axis=1) @ model.w
    y = data["returns"]
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def reward_matrix(cfg: Config, model: ReturnDecomposer) -> np.ndarray:
    """r_hat(s, a) for every state-action pair, shape (nS, nA)."""
    nS, nA = cfg.n_states, cfg.action.n_actions
    states = np.repeat(np.arange(nS), nA)
    actions = np.tile(np.arange(nA), nS)
    return model.predict(states, actions).reshape(nS, nA)


def downstream_regret(cfg: Config, model: ReturnDecomposer, P: np.ndarray,
                      J_star: float | None = None) -> dict:
    """Train on the redistributed reward; score against the oracle.

    This, not reward recovery, is the identifiable claim.  A return
    decomposition is unique only up to terms whose trajectory sums are constant
    under the behaviour distribution, so "did we recover r*?" is partly a
    question about an unidentified nuisance direction.  "Does a policy trained
    on r_hat lose less to the oracle?" is not: it is a single number that does
    not care which member of the equivalence class was returned.

    `J_star` may be supplied by the caller.  It depends only on (cfg, P), so
    recomputing it inside a sweep solves the same MDP dozens of times over.
    """
    from .rewards import TabularReward
    from .solvers import backward_induction, optimal, true_return

    if J_star is None:
        _P, _pi_star, J_star = optimal(cfg, P)
    pi, _ = backward_induction(cfg, P, TabularReward(cfg, reward_matrix(cfg, model)))
    J = true_return(cfg, P, pi)
    return {"J_star": J_star, "J": J, "regret": J_star - J}


def evaluate_recovery(cfg: Config, model: ReturnDecomposer, data: dict, P: np.ndarray):
    """How well does the redistributed reward match the true transition reward?

    The comparison target is E[u(s') | s, a] -- the best any function of (s, a)
    could achieve.  Reported as R^2 after removing an affine transform, since a
    return decomposition is only identified up to one.
    """
    from .dynamics import true_step_outcome

    u = true_step_outcome(cfg)
    expected = (P * u[None, None, :]).sum(axis=2)          # (nS, nA)
    target = expected[data["states"], data["actions"]].reshape(-1)
    pred = model.predict(data["states"], data["actions"]).reshape(-1)

    A = np.stack([pred, np.ones_like(pred)], axis=1)
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    fitted = A @ coef
    ss_res = float(np.sum((target - fitted) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    return {
        "r2": 1.0 - ss_res / ss_tot,
        "pearson": float(np.corrcoef(pred, target)[0, 1]),
        "n_params": model.n_params,
    }
