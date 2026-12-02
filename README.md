# NF-Gym

An offline reinforcement learning benchmark for EEG neurofeedback, built to test
three claims rather than to showcase a method.

```
pip install numpy          # required
pip install gymnasium      # optional; the env implements the API either way

python test_propositions.py   # check the claims
python run_all.py             # produce the figures' underlying CSVs
python run_all.py --quick     # smoke test
```

---

## Why the environment is built this way

**The optimum is computable.** The latent core is a small tabular MDP
(7 alignment levels x 4 fatigue levels x 3 previous-intensity levels x 4 match
counts = 336 states, 72 factored actions, horizon 20), solved exactly by
backward induction. Every
result is therefore reported as *regret against an external optimum*, not as
"our method scored higher in our own simulator." Without this, an ablation in a
self-designed environment is tautological — the method wins because the
environment was drawn to let it win — and that is the single objection most
likely to sink a simulation-only paper.

**The agent does not see the core.** `NeurofeedbackEnv` emits noisy multichannel
band powers. The subject-specific target region and band are never disclosed and
must be inferred from history; the outcome arrives once, at the end of the
session. So the learner faces a genuine POMDP with a sparse delayed reward while
the evaluator retains an exact reference.

**Two state variables carry no dynamics and exist to keep the claims falsifiable.**
Both were added after a first version of the benchmark failed its own tests, and
the reason each is here is worth stating because it is the kind of thing a
referee will ask.

`p`, the previous step's intensity, makes the measurement artifact a *function of
the state*. That is what makes potential-based shaping applicable to it at all,
and what makes the naive scalarised reward vulnerable to it.

`h`, how many of the three protocol factors (region, band, direction) the
previous action matched to the subject's own target, fixes an identifiability
problem. Without it the trajectory return is a function of the observed state
sequence alone: a state-only reward model explains almost all of it, action
credit is pinned down only by the boundary term, and the per-factor credits FRD
is supposed to expose sit at the noise floor. `h` contributes a plasticity bonus
`omega * h/3 + omega_x * 1[h == 3]` to the outcome and is *deliberately excluded*
from `frd.state_features` — in a real subject you cannot measure whether a
montage hit that subject's target, which is the entire inference problem.
Predicting the return therefore requires attributing credit to the factors that
were chosen.

Two design decisions inside `h` were forced by failures, and both are worth
stating.

*Why a count and not a conjunction.* The first version set `h = 1[region hit AND
band hit]` with `omega = 0.5`. That made the single dominant reward component a
pure AND — the structure most hostile to an additive model and most congenial to
a per-action one — and the unstructured baseline then beat FRD at every sample
size, so the inductive bias never got a regime in which to pay off. A count is
mostly additive with a mild superadditive bonus at a full match, which is also
the physiologically defensible reading: a partially matched protocol produces
partial plasticity. The alternative repair, shrinking `omega` until FRD wins,
would have been exactly the tautology this file is arranged to avoid.

*Why direction is in the count.* This is the sharper lesson, and it generalises
beyond this benchmark: **an action factor's credit is recoverable only if part of
its causal path runs through a state variable the decomposer cannot see.** When
`h` counted region and band alone, direction influenced the return solely through
the observable alignment `m`; a state-only reward model absorbed that channel
exactly, and direction's credit came out as `[0.0, -0.0]` — total
non-identification, not attenuation.

`test_propositions.py` runs the converse as a positive control, and the first
version of that control was wrong in a way worth recording. The obvious test —
refit the *factored* model with `h` in the feature set and watch the credits die
— is confounded: `psi` is replicated inside every action-factor block, so giving
the model `h` gives each block its own `h` column, and since matching a factor
raises `h`, the credit simply re-expresses itself through that column. Measured
credit spread went `0.02505 → 0.02797`, i.e. *up*. A control an action-aware
model can route around tests nothing. The valid version compares two models with
no action dependence at all, with and without `h`, on trajectory-return R²: if
`h` is the part of the return no function of the observable state can explain,
adding it must close most of the gap — and that gap is the entire budget from
which per-factor credit is paid.

**Fatigue costs the agent nothing directly (`zeta = 0`).** Its only cost is the
damping multiplier it applies to *future* stimulation. A myopic policy is
structurally blind to that, which is what gives Proposition 5 something to
measure. In the first version fatigue carried a direct penalty and the lowest
intensity actively reduced it, so the greedy action was also the optimal action
at every carryover level and myopic regret was zero everywhere — a benchmark
that cannot fail its own proposition is not evidence for it.

---

## The three claims

### Proposition 4 — co-adaptive proxy drift (`exp_proxy_drift`)

The recorded EEG index is

```
Phi(s) = T * u(s)  +  kappa_k * p / (I - 1),        kappa_k = kappa_0 + rho * k
```

The first term is exactly the clinically meaningful per-step outcome. The second
is an artifact: having driven hard on the previous step inflates recorded
amplitude without improving regulation, while still costing fatigue. `rho` is the
rate at which the subject co-adapts to the feedback signal across sessions.

Under the naive scalarised reward `alpha * Phi + beta * u`, the objective
separates as

```
J_naive(pi) = (beta + alpha*T) * J_u(pi)  +  alpha * kappa * I(pi)
```

with `I(pi)` the expected cumulative intensity. Monotone comparative statics on
this one-parameter linear perturbation gives, for `kappa_1 < kappa_2`,
`I(pi_2) >= I(pi_1)` and `J_u(pi_1) >= J_u(pi_2)`. **Outcome regret is provably
non-decreasing in the session index, and exactly zero at k = 0.** Under
potential-based shaping it is exactly zero for every k.

This is the formal version of a documented and otherwise awkward neurofeedback
finding: EEG self-regulation improves across sessions while behavioural transfer
does not. The predicted failure mode is specific — the corrupted policy does not
fail randomly, it escalates stimulation intensity — and `mean_intensity` reports it.

*Detail that decides the result.* In an episodic task, potential-based shaping is
policy-invariant only if the potential of the absorbing post-terminal state is
zero. Otherwise the shaping sum telescopes to `gamma^T * Phi(s_T) - Phi(s_0)`,
whose first term is policy-dependent, and the shaping quietly rewards *ending* in
a high-potential state. `PBRSReward` uses `-Phi(s)` on the final transition, and
`test_propositions.py` verifies both that this yields invariance and that
dropping it destroys invariance.

### Proposition 5 — greedy contextualisation vs none (`exp_bandit_gap`)

**This proposition has been restated because measuring it refuted the version we
first wrote.** The original claim was bandit *insufficiency*: reduce this problem
to a contextual bandit and you pay for it. The claim as measured is narrower and
more interesting, and the paragraph after next explains why we could not keep the
first one.

`eta` is the within-session carryover of the latent state. It gates both
alignment persistence and fatigue accumulation, so `eta = 0` leaves an action
with no consequence beyond its own transition and the environment degenerates
*exactly* to a contextual bandit. The myopic policy is then provably optimal, and
the code confirms zero regret to machine precision — a sanity check on the
construction as much as on the claim.

As `eta` grows, myopic regret grows with it, reaching **8.8% of `J*` at
`eta = 0.8`**. But the comparator that decides what this means is not the random
policy the first test suite used; it is `best_constant_policy`, the best *fixed
protocol* — one action, applied in every state at every step, chosen knowing the
subject's target. That baseline loses **0.6%** at the same `eta`. So the myopic
policy is a contextual bandit that is *worse than not using the context at all*,
because greedy optimisation overdrives intensity and pays for it in fatigue two
steps later. That inversion — not the size of the myopic regret — is what the
sweep supports, and it is what the proposition now claims.

**What this benchmark therefore does not show, stated here rather than left for a
referee.** The *adaptivity premium* `J* - J(best fixed protocol)` is
`0.00884`, i.e. **0.56% of `J*` at `eta = 0.8`, and exactly zero for
`eta <= 0.5`**. A single constant action captures 99.4% of what the oracle
achieves. So the tabular core does not by itself justify the closed-loop premise,
and we do not let the code imply otherwise: `test_propositions.py` prints the
premium at every swept `eta`.

Two checks were run before accepting this rather than tuning it away. A
zero-reward model gives regret `1.069` against a random policy's `1.055`, so the
near-zero premium is not a tie-breaking artifact of the solver. And an
overtraining/saturation term swept over `overdrive` x `eta` moved the premium only
between 0.00% and 2.72%, so it is not a matter of parameter choice. It is
structural: the plasticity bonus `omega * h/3 + omega_x * 1[h == 3]` depends on the
action alone, so most of the attainable outcome is won by choosing the right
protocol rather than by changing it at the right moment.

The consequence for the paper is that this benchmark's sequential difficulty lives
in the **partially observed layer** — a learner must infer `(g*, b*)` from history
before it can even play the best fixed protocol — and not in the tabular core,
where the oracle is handed the target. The honest next step is unchanged: estimate
`eta` from real EEG and report where it lands.

### Proposition 3 — factored return decomposition (`exp_frd`)

Return decomposition asks what each step was worth given only a trajectory-level
return. FRD constrains the per-step model to the additively factored class

```
r_hat(s, a) = sum_j r_hat^j(s, a_j),     j in {region, band, direction, intensity}
```

and fits it with the same trajectory-return regression, so the redistributed
reward is additively decomposable over action factors *by construction*. The
linear Q-decomposition result for factored action spaces assumes exactly that
property of the reward; here it is manufactured rather than assumed, leaving the
transition factorisation as the only remaining zero-bias condition.

The interpretability consequence is the reason this is the backbone rather than a
detail: `r_hat^region(s, g)` **is** the credit assigned to choosing region `g` —
not a post-hoc surrogate distilled from a black box. There is no fidelity gap to
measure and no faithfulness objection to answer.

`evaluate_recovery` compares the redistributed reward against `E[u(s') | s, a]`,
the best any function of `(s, a)` could achieve, up to the affine transform a
return decomposition leaves unidentified. `factor_credit` reports the explanation
object, centered within each factor (the decomposition is unique only up to
constants shifting between factors, so comparisons *within* a factor are
meaningful and the absolute level of one factor is not).

**The additive constraint is a bias, and it is priced.** The alignment channel is
multiplicative in region and band — stimulation moves `m` only when *both* match
the subject's target — and the full-match bonus `omega_x` is a pure conjunction
of all three factors, so the additive model is deliberately misspecified. Bias–
variance then predicts that FRD's 60 parameters win in the low-data regime, that
the unstructured model's 360 win once there are enough trajectories to fit them,
and that a crossover sits in between. **The first two hold; the crossover is not
observed anywhere in `n <= 1600`, and this file no longer claims it is.**

What the sweep actually shows is double descent, in both models, each peaking at
its own parameter count. The regression is on trajectory *sums* — one equation
per episode — so a model with `p` parameters is underdetermined for every
`n < p` and its variance peaks at `n ≈ p`. IQM downstream regret, 41 seeds:

```
n      15     25     40     50     60     90    140    200    400    800   1600
FRD  0.021  0.018  0.169  0.192  0.134  0.063  0.027  0.022  0.009  0.005  0.003
RRD  0.521  0.300  0.200  0.158  0.128  0.081  0.031  0.039  0.154  0.022  0.011
```

RRD peaks at `n = 400` and FRD at `n ≈ 50`, exactly where their 360 and 60
parameters say they should. This was set up as a prediction and then measured:
having read RRD's `n = 400` bump as an interpolation threshold, we predicted FRD
must have its own near `n ≈ 60` and swept `n ∈ {15, 25, 40, 60, 90, 140}` to look
for it. FRD is *better* at `n = 15` than at `n = 50`.

So the correct statement of what the additive constraint buys is not that it
lowers the curve uniformly — it does not, and at `n = 50` the two models are
statistically tied — but that it **relocates the interpolation catastrophe out of
the clinically relevant sample-size range**. A trial yields tens to low hundreds
of sessions; FRD's blow-up sits below that window and RRD's sits inside it.

The tie is a measurement, not a hedge. Since both models see the same data at the
same seed, the correct test is paired: at `n = 50` FRD wins 17 of 41 seeds
(sign test `p = 0.35`, with a heavier tail — p90 0.386 vs 0.243), and at
`n = 100` exactly 21 of 41 (`p = 1.00`). FRD's advantage becomes significant at
`n = 200` (31/41, `p = 0.0015`) and is strongest at `n = 400` (39/41). One caveat
we state rather than round off: at `n = 1600` the sign test is only marginal
(27/41, `p = 0.06`) even though the IQM gap is a factor of three, because a sign
test counts wins and ignores their size. The large-`n` claim rests on the
magnitude, and the reader should know which test supports which sentence.
An earlier version of this file reported "RRD wins at `n = 100`" and a
still earlier one reported the opposite; both were reading noise, and the test
suite now asserts only at `n >= 200`, where the difference survives a paired test.

The assertion we removed is worth recording, because it was the same error twice.
`test_propositions.py` briefly checked that the unstructured baseline never beats
the fixed protocol anywhere in range. That holds at 41 seeds (0.01056 vs 0.00884)
and fails at 5 (0.00819) — an assertion about the seed count, not about the
models. It was replaced by the smallest `n` at which each model beats the fixed
protocol, which is stable: **FRD first beats it at `n = 800`, RRD nowhere in
range.** That is the sample-efficiency claim in the only form worth making — how
many sessions before adapting is worth more than committing to the best fixed
protocol.

`omega_x` is the dial that sets *how* misspecified the additive class is, and the
crossover should be a function of it. That turns "how much bias can this
constraint absorb before it stops paying?" from a caveat into an experiment —
which is the honest form of the claim, and which we have not yet run.

**Everything in E3 is an interquartile mean over seeds.** Downstream regret at
n = 50–400 varies by an order of magnitude across seeds; a single-seed curve here
is a plot of the random number generator, and an earlier version of this file
reported one (0.287, 0.335, 0.052, 0.338, 0.012 — non-monotone in `n` by a factor
of thirty).

Claiming FRD dominates everywhere would have required either an environment
built to be additive — which is the tautology this whole file is arranged to
avoid — or reporting a single sample size chosen after the fact. We report the
curve.

The credit still localises the target under this misspecification, because
averaging over the mismatched partner leaves the true region and band less
penalised than the others. That is the interpretability claim, and it is
separate from the regret claim.

*Diagnostic caveat that cost us a false negative.* `factor_credit` averages
`psi(s)` over the states it is given. Handing it `arange(n_states)` weights
states the behaviour policy essentially never visits — where a model containing
an `m^2` term extrapolates freely — as heavily as the data, and that alone was
enough to flip the argmax of the region and direction credits. Pass a sample
from the behaviour distribution.

**A second limitation, and the harder one.** A return decomposition is unique
only up to any direction whose trajectory sums are constant under the behaviour
distribution, so "did we recover `r*`?" is partly a question about an
unidentified nuisance direction. `downstream_regret` — train a policy on the
redistributed reward, score it against the oracle — is the primary metric
because it is invariant to that direction. Reward-recovery `R2` is retained as a
secondary diagnostic and should be read as such.

---

## Layout

```
nfgym/config.py        structural constants; eta, rho, and the factored action spec
nfgym/dynamics.py      exact tabular kernel, true outcome u(s), recorded proxy Phi(s)
nfgym/rewards.py       outcome / naive / PBRS, with the terminal-potential convention
nfgym/solvers.py       backward induction, policy evaluation, myopic policy, regret
nfgym/env.py           partially observable Gymnasium env + offline data collection
nfgym/frd.py           factored return decomposition and its unstructured baseline
nfgym/experiments.py   E1, E2, E3 -> results/*.csv
test_propositions.py   numerical checks of Propositions 1, 3, 4, 5
e8_omega_sweep.py      E8: crossover vs misspecification -> results/e8_*.csv
```

```
python e8_omega_sweep.py           # ~25 min, 21 seeds
python e8_omega_sweep.py --quick   # smoke test
```

## Status

The propositions are stated as drafts and this code is their first
falsification attempt, not a proof. Four things remain open and none should be
papered over.

Proposition 3's reduction depends on the exact form of the zero-bias condition in
the factored-action Q-decomposition literature, which needs checking against the
primary source rather than against a summary.

The `eta` that matters is the one measured in real EEG, not the one swept here.

The adaptivity premium in the tabular core is 0.56% at the default `eta` and zero
below `eta = 0.5`. Until the partially observed layer is evaluated with a learner
that must infer `(g*, b*)` from history, this benchmark measures credit assignment
and reward corruption well and does not yet demonstrate that closed-loop control
beats a fixed protocol.

The predicted RRD-overtakes-FRD crossover was not found for `n <= 1600` at the
default `omega_x = 0.15`. `e8_omega_sweep.py` settles why: it sweeps
`omega_x in {0, 0.15, 0.30, 0.60, 1.00, 1.50}` against `n in {50 ... 1600}` at 21
seeds, requiring a paired sign test at `p < 0.05` before declaring an ordering.
Three predictions were registered in the module docstring before the run. One
held, one held only in a degenerate form, and one is falsified. The run took
463 s; the numbers below are `results/e8_omega_sweep.csv`.

**P2 held.** At `omega_x = 0` the additive class contains the truth of the
h-channel and FRD has lower IQM regret at every sample size, significantly so from
`n = 200` (18/21, p = 0.0015) through `n = 1600` (20/21, p = 2.1e-5). No
crossover exists there, as predicted.

**P3 is falsified.** FRD does not lead at `n = 50` for every `omega_x`. It leads
there only at `omega_x = 0`, and even that lead is not significant (12/21,
p = 0.66). From `omega_x = 0.30` the unstructured model is significantly *better*
at `n = 50` (5/21, p = 0.027), and the margin widens monotonically: at
`omega_x = 1.5` FRD's regret at `n = 50` is 0.907 against RRD's 0.158 (2/21,
p = 2.2e-4). The prediction's premise — that 360 parameters are unfittable from 50
episodes and therefore FRD must win by default — was wrong about which error
dominates. It also should have been caught before the run: E3's own small-sample
rows at the default `omega_x` already said so, by IQM (`n = 50`: FRD 0.192
against RRD 0.158, the 41-seed sweep tabulated above) and by the paired test the
E3 section itself argues for (`n = 50`: FRD wins 17 of 41 seeds; `n = 60`: 14 of
41). The prediction was
drafted against the aggregate curve rather than against the data already in the
repository.

**P1 held, but degenerately, and it mislabels the phenomenon.** The crossover is
finite for `omega_x >= 0.30` and non-increasing, but it collapses immediately to
the smallest sample size on the grid rather than decreasing through it, so the
sweep resolves only that `n_x <= 50` there. More importantly, P1 assumed the
ordering flips *once* as `n` grows, with FRD ahead early. The data show the
opposite ordering: the unstructured model leads at small `n` and FRD overtakes it
at large `n` for moderate misspecification — at `omega_x = 0.30`, RRD wins at
`n = 50` (p = 0.027) and FRD wins at `n = 400` (18/21, p = 0.0015).

What the sweep actually measures is cleaner than the quantity it was written to
find. FRD's regret at `n = 50` rises almost linearly in `omega_x` — 0.150, 0.206,
0.289, 0.442, 0.666, 0.907, a slope of roughly 0.5 — while RRD's is flat at
0.158–0.185. FRD's error is bias, and the bias is proportional to the mass of
return lying in the conjunction; RRD's error is variance, and the variance does
not care what the return looks like. The same split appears asymptotically in the
recovery R²: at `n = 1600` FRD's R² falls 0.908 -> 0.851 -> 0.787 -> 0.673 ->
0.562 -> 0.475 across the sweep while RRD's rises 0.921 -> 0.987.

So the useful number is not a crossover sample size but a **misspecification
budget**: the largest non-additive component the constraint still pays for. FRD
retains a significant regret advantage at some `n` in range up to
`omega_x = 0.30` and loses it by `omega_x = 0.60`; by IQM alone its asymptotic
advantage at `n = 1600` survives to `omega_x ~ 0.7`. As a fraction of the
optimum, `omega_x / J*` is 0.096 at the paper's default and 0.175 at
`omega_x = 0.30`, so the constraint tolerates roughly a fifth of the optimal
return sitting outside the additive class. The default is therefore not a value
chosen to flatter the method — it sits at about half the budget, and at that
default FRD's regret at `n = 1600` is 0.0033 against RRD's 0.0130, a factor of
four.

The honest caveat: this is a budget measured against one synthetic conjunction. It
says how much of *this* misspecification the constraint absorbs, not how much a
real EEG protocol space would present.

---

## Additional experiments (December 2026 revision)

Scripts and raw records added for the revised manuscript ("When does factored credit
assignment identify a neurofeedback protocol from offline data? Baselines,
non-additive ground truths and co-adaptive reward drift"):

| File | What it produces |
|---|---|
| `nfgym/variants.py` | Ground-truth variants: additive, conjunctive, crossed, antagonistic |
| `e15_baselines_designs.py` → `e15_results.jsonl` | FRD vs. main-effects regression, RRD, offline greedy bandit, LCB and BC under 5 data-collection designs, n = 25–800, 21 seeds (2,520 records) |
| `e20_closed_loop_coadaptation.py` → `results/e20_closed_loop.csv` | Exogenous vs. controller-driven co-adaptive reward drift; naive vs. potential-based shaping |
| `e11_artifact_variants_lib.py` | Reward classes used by `e20` |
| `e12b_observable.py` → `e12b_observable.jsonl` | Sample-based learning from an observable table (noisy readings) |

```
python e15_baselines_designs.py
python e20_closed_loop_coadaptation.py
python e12b_observable.py
```
