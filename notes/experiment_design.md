# Experiment design: certified synthetic-data Laplace mixtures

## Question and guarantee boundary

The experiments ask whether an adaptively sized mixture of per-synthetic-dataset
Laplace approximations can certify a posterior estimand at finite sample size.
The primary estimand is

\[
f(\theta)=\operatorname{sigmoid}(\theta),\qquad 0\leq f\leq 1,
\qquad \operatorname{Lip}(f)=1/4.
\]

The code implements the scalar theorem for any declared `f in [a,b]` and any
supplied Lipschitz constant. It does **not** turn that theorem into a generic TV
or W1 certificate. It separately implements KGB Theorem 17 for scalar
binomial-logistic components; failed assumptions return TV diameter one.
Numerical W1 and TV comparisons are reported as reference diagnostics. The
Gaussian benchmark has an additional analytic finite-mixture TV bound because
its density envelope is available in closed form.

The package also exposes a distribution-level certificate in maximum mean
discrepancy (MMD) for any bounded kernel. If `k(x,x) <= kappa^2`, the empirical
mixture has the time-uniform radius

\[
\operatorname{MMD}_k(\bar P,P_M)
\leq \frac{\kappa\{1+\sqrt{2\log(1/\delta_j)}\}}{\sqrt{m_j}}.
\]

Component diagnostics convert through
`MMD <= min(2*kappa*TV, L_k*W1)`, where `L_k` bounds the Lipschitz constants of
the kernel unit ball. A provider-assisted MMD bias audit is implemented from the
same augmented-versus-downstream identity. Every Gaussian trial includes an
exact RBF-kernel MMD audit on a declared prefix of at most 128 components; the
prefix cap keeps the exact quadratic calculation cheap and is recorded in
every row and in JSON.

## Three-term observable certificate

Let `Pi_Z` be the target posterior after confidential data `Z`. Let `S` denote
one synthetic dataset, `Pi_S` its exact downstream posterior, and `Q_S` its
Laplace approximation. For iid `S_1,...,S_M`,

\[
\left|\Pi_Z f-\frac1M\sum_{i=1}^M Q_{S_i}f\right|
\leq B_{\rm syn}(f)
+ \left|\mathbb E_S\Pi_Sf-\frac1M\sum_i\Pi_{S_i}f\right|
+ \frac1M\sum_i\epsilon_i(f).
\]

Here `B_syn(f)` upper-bounds the synthetic-data bias and

\[
\epsilon_i(f)=\min\{b-a,\;(b-a)\,\mathrm{TV}(\Pi_{S_i},Q_{S_i}),
\;\operatorname{Lip}(f)W_1(\Pi_{S_i},Q_{S_i})\}
\]

over the diagnostics that are available. Because `Pi_S f` lies in `[a,b]`,
Hoeffding's inequality controls the middle term. At the `j`-th prespecified
check, whose mixture size is `M=m_j`, the failure probability is

\[
\delta_j=\frac{6\alpha}{\pi^2j^2},\qquad
r_j=(b-a)\sqrt{\frac{\log(2/\delta_j)}{2m_j}}.
\]

The failure probabilities sum to `alpha`; therefore every radius holds on one
event, including at an adaptively selected stopping time. Experiments use a
fixed doubling schedule plus the finite horizon; the public API can instead
check every `m` by setting `j=m`. The rule stops at the first checkpoint for
which `B_syn + r_j + mean(epsilon_i) <= tolerance`. If the
synthetic-bias plus component-diagnostic floor exceeds the tolerance, the code
returns `stopped = false` at `max_components` rather than manufacturing a result.

## Two ways to obtain the synthetic-bias term

1. **External certificate.** A mechanism-specific theorem or audit supplies
   `B_syn(f)`. In the benchmarks this value is computed from the exact target and
   exact infinite synthetic mixture. This is an oracle evaluation of the
   externally supplied-bound interface, not a claim that confidential target
   expectations are normally available downstream.

2. **Provider-assisted audit.** A provider who retains `Z` also fits the augmented
   posterior `Pi_{Z,S}`. A required `target_gap_bound` first accounts for any
   discrepancy between the analyst's intended target and the provider's joint-
   model target. Conditional on that explicit term, the posterior-predictive identity
   `Pi_Z = E[Pi_{Z,S} | Z]` gives

   \[
   B_{\rm syn}(f)
   =\left|\mathbb E_S[\Pi_{Z,S}f-\Pi_Sf]\right|.
   \]

   The audit averages the corresponding augmented and downstream Laplace
   expectations, adds the target-gap bound and both component diagnostics, and applies a time-uniform
   Hoeffding radius to a variable in `[-(b-a), b-a]`. Half of the total failure
   budget is assigned to this audit and half to the final finite-mixture term.
   This mode requires provider cooperation and is deliberately more conservative.
   In both benchmarks, provider and analyst use the same congenial joint target
   model, so the declared target-gap bound is exactly zero; this assumption is
   written into every raw row and JSON settings block rather than left implicit.

## Conjugate Gaussian benchmark

The confidential likelihood is `X_j | theta ~ N(theta, sigma^2)` with a normal
prior. Only the observed sample size and mean are required. For each synthetic
dataset:

1. draw `theta_s` from the exact target posterior;
2. draw its sample mean from
   `N(theta_s + generator_location_shift, sigma^2 / n_syn)`;
3. let the downstream analyst fit the unshifted conjugate model.

The exact component posterior equals its Laplace approximation. Component means
are normally distributed and all components have the same variance, so the
infinite mixture is another normal distribution. Target-to-ideal W1 and TV are
computed analytically. The shifted-generator case is intentionally incompatible:
the provider knows the shift in the augmented likelihood, while the downstream
analyst does not.

For components `N(m_S,v)` with `m_S ~ N(mu,a^2)`, the integrated L2 envelope is

\[
A\leq\{2(a^2+v/2)/v\}^{1/4}.
\]

The implementation consequently reports the optional-stopping-valid Gaussian
mixture TV radius

\[
\mathrm{TV}(\bar P,P_M)\leq
\frac{A}{2\sqrt M}+\sqrt{\frac{\log(1/\delta_M)}{2M}}.
\]

This bound becomes worse as components narrow and explicitly captures why more
mixture components may be needed when the synthetic sample size grows.

## Logistic benchmark and component diagnostic

The non-Gaussian benchmark is an intercept-only binomial-logistic model with a
normal prior. Exact one-dimensional posterior normalizers and expectations are
computed by adaptive quadrature. The ideal synthetic mixture is finite because a
synthetic dataset is represented by its success count `K=0,...,n_syn`. Its exact
predictive weights are normalizer ratios (including the binomial coefficient),
also for the shifted-logit incompatibility mechanism.

Let `V` be a component's negative log posterior, `theta_hat` its mode,
`H=V''(theta_hat)`, and `alpha=1/prior_sd^2`. The Gaussian prior makes
`V'' >= alpha`. For intercept logistic likelihoods,

\[
\sup_\theta |V'''(\theta)|
\leq n_{\rm syn}\frac{\sqrt3}{18}=:L_3.
\]

The score mismatch under the Laplace Gaussian is at most
`(L_3/2)|theta-theta_hat|^2`. Strong log concavity, log-Sobolev/transport, and the
Gaussian fourth moment yield the computable bound

\[
W_1(\Pi_S,Q_S)\leq W_2(\Pi_S,Q_S)
\leq \frac{\sqrt3 L_3}{2\alpha H}.
\]

Multiplication by `1/4` converts this to the sigmoid-expectation diagnostic; the
unit range supplies a safe cap. The code also evaluates the specialized KGB TV
bound and uses the smaller valid sigmoid-query bound. Boundary counts or failed
KGB assumptions leave the transport fallback unchanged. The weak-curvature
scenario makes `alpha` tiny and KGB nontriviality vanish, so the selected
diagnostic becomes uninformative and the adaptive rule correctly refuses to
stop at the requested tolerance.

## Scenario matrix

| Scenario | Purpose | Expected signature |
|---|---|---|
| nominal | calibrated posterior-predictive synthesis | small synthetic bias; stopping when the Monte Carlo radius falls |
| informative prior (logistic) | stronger certified global curvature with otherwise nominal counts | both the external and provider-assisted non-Gaussian rules stop at the unchanged tolerance |
| small synthetic `N` | finite synthetic-data distortion | the larger finite-`N` bias consumes more of the tolerance, so these benchmarks require more mixture components before stopping |
| incompatible generator | downstream model omits a location/logit shift | nonvanishing bias detected by exact and provider-assisted audits |
| weak curvature (logistic) | nearly flat prior contribution | large Laplace diagnostic and no false stopping |

The Gaussian suite includes nominal, small-`N`, and incompatible scenarios. The
logistic suite includes all five rows.

## Raw outputs and reported metrics

Each runner writes:

- `*_trials.csv`: one row per independent replication, including deterministic
  seed, stopping decision, selected `M`, every actual decomposition term, every
  certificate term, coverage, slack, tightness ratio, provider-audit result, and
  the Gaussian MMD/TV audits where applicable. Rows also contain the
  fixed-budget error and an evaluation-only
  oracle: the first checkpoint at which the unknown actual error crosses the
  tolerance. The oracle is never used by the certified stopping rule;
- `*_trajectories.csv`: power-of-two checkpoints plus selected stopping points
  for the first replication of each scenario;
- `*_summary.json`: settings, scenario-level coverage/stopping/tightness
  aggregates, exact/reference quantities, KGB applicability, exact predictive
  mass for each named terminal KGB failure state, predictive-mass and
  quadrature errors, and grid-refined W1/TV comparisons. Gaussian summaries
  additionally contain every actual and certified term in the RBF-MMD and TV
  audits and a Gauss--Hermite convergence diagnostic. That diagnostic compares
  the 64-node target/ideal and 24-node component expectations used by the
  experiment against independent recomputations with 128 and 48 nodes over all
  components in the first replication; the stored absolute deltas are
  numerical checks rather than rigorous error bounds. Logistic summaries make
  the analogous 64-versus-128-node comparison for the target and every exact
  predictive-count component and augmented component, reporting each category's
  maximum absolute delta. Coverage is
  accompanied by a two-sided 95% Wilson score interval rather than only a point
  estimate.

The deterministic figure builder produces: (i) stacked certificate terms against
`M` with tolerance and actual error; (ii) empirical external/provider coverage
with Wilson intervals; (iii) certified adaptive versus oracle versus fixed-budget
component counts; and (iv) the exponential dimension dependence of the Gaussian
TV envelope for three mean/component variance ratios. Every plot labels the
metric as either a certified observable error or a distributional diagnostic.

## Reproducibility

From the repository root:

```bash
PYTHONPATH=src pytest -q
python scripts/run_all_experiments.py --output-directory artifacts/results
python scripts/build_figures.py
```

All simulation streams are derived from a recorded NumPy `SeedSequence`. Exact
logistic reference calculations are deterministic, runtime is intentionally
excluded from the result schema, and a second complete run reproduces the six
CSV/JSON output hashes bit for bit in the pinned environment.

## Limitations reviewers should see stated explicitly

- The generic theorem certifies declared bounded observables, not TV or W1 of an
  arbitrary mixture. The bounded-kernel MMD theorem is distributional but
  kernel-dependent; only the Gaussian special case additionally has a TV finite-
  mixture certificate.
- The non-Gaussian experiment is scalar and intercept-only. It isolates the
  certificate rather than demonstrating high-dimensional scalability.
- Logistic quadrature and grid distances are high-accuracy reference calculations,
  not interval-arithmetic proofs. The analytic component diagnostic itself does
  not depend on the exact quadrature.
- Strong-convexity diagnostics can be loose. This is visible in tightness and is a
  feature of the adversarial weak-curvature test, not hidden by post-selection.
- An external synthetic-bias guarantee needs mechanism-specific assumptions. The
  provider-assisted alternative needs access to `Z` and augmented posterior fits.
- Coverage is conditional on the fixed observed sufficient statistics and is over
  repeated synthetic datasets. It is not a claim about repeated confidential-data
  sampling unless that additional layer is explicitly simulated.
