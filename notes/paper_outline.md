# Compressed paper narrative

## Cold-start summary

Synthetic-data Bayesian inference can be made consistent by averaging exact
posteriors across many sufficiently large posterior-predictive datasets.
Practice replaces each exact posterior by a Laplace Gaussian and uses a finite,
usually arbitrary number of synthetic datasets. Existing theory says neither
how far this finite Laplace mixture is from the target nor when to stop
generating datasets.

We split the error into three terms with different remedies:

1. **Synthetic-data bias** is the distance from the confidential-data target
   posterior to the infinite exact synthetic-posterior mixture. Larger or more
   compatible synthetic datasets can reduce it; increasing the mixture count
   cannot.
2. **Finite-mixture error** is Monte Carlo error from replacing the infinite
   mixture by `M` synthetic datasets. An anytime concentration bound makes this
   the one term that generating more datasets is guaranteed to reduce.
3. **Component Laplace error** averages finite-sample diagnostics for replacing
   each exact synthetic-data posterior by its Laplace approximation. Better
   curvature or a more accurate inference method can reduce it; increasing `M`
   usually only stabilizes its average.

The adaptive rule stops at the first checkpoint where the sum is below a
declared tolerance. Its validity survives looking repeatedly because the
finite-mixture bound is simultaneous over checkpoints. A finite-sample
synthetic-bias witness must come from the provider or a structural theorem:
the releases alone cannot distinguish compatible and incompatible targets.

## Claims and decisive evidence

### Claim 1: the three-way certificate is finite-sample and compositional

- Deterministic IPM triangle inequality and mixture convexity.
- RBF-MMD corollary translates per-component total-variation or
  1-Wasserstein diagnostics into a distribution-level guarantee.
- Query corollary translates the same diagnostics into a sharper guarantee for
  a bounded Lipschitz posterior functional.
- Provider-assisted augmented-posterior witness makes the bias term
  finite-sample computable; an impossibility proposition shows why this extra
  information is necessary.

### Claim 2: the first-passing choice of `M` is valid and informative

- Hilbert-valued MMD concentration and scalar Hoeffding bounds with
  alpha-spending over all inspected checkpoints.
- Conjugate Gaussian experiments use exact target, exact infinite mixture, and
  exact component posteriors. Across repeated synthesis runs, audit simultaneous
  coverage, stopping coverage, conservatism, and runtime.
- Vary synthetic dataset size and mixture count independently to show that a
  larger synthetic dataset can lower bias while requiring more mixture
  components.

### Claim 3: the three terms diagnose failures that `M` cannot repair

- Exact logistic-intercept quadrature tests non-Gaussian components and a
  rigorous finite-sample Laplace bound.
- Incompatible Gaussian and weak-curvature logistic cases deliberately do not
  stop at stringent tolerances.
- Compare against fixed `M` and a naive rule that omits the bias or Laplace
  term; show false confidence rather than merely worse average error.

## Main-paper structure and the job of each section

1. **Introduction.** State the practical gap, the three-term answer, numerical
   evidence, and limitations. Define every term informally before notation.
2. **Setup.** Define target, synthesis law, exact component posterior, Laplace
   component, infinite mixture, and the chosen metric. Distinguish synthetic
   dataset size `n` from mixture count `M`.
3. **Certificate and adaptive rule.** Present the deterministic decomposition,
   component diagnostic conversion, anytime MMD/query bounds, stopping rule,
   provider witness, and impossibility proposition.
4. **Experiments.** Lead with exact Gaussian validation, then non-Gaussian
   component error, then incompatibility/abstention. Every subsection begins
   with the hypothesis it tests and ends with what the result supports.
5. **Related work.** Contrast specifically with asymptotic synthetic-mixture
   consistency, finite-sample component diagnostics, multiple synthesis,
   BayesBag, MMD, and confidence sequences.
6. **Limitations and guidance.** State weaker-than-TV MMD semantics, diagnostic
   assumptions, provider involvement, privacy conditions, and conservatism.
7. **Appendices.** Full proofs, TV-envelope extension, model derivations,
   quadrature checks, experiment grid, extra plots, and reference audit.

## Planned figures

1. **The whole paper in one figure.** Left: target -> infinite exact mixture ->
   finite exact mixture -> finite Laplace mixture, with the three arrows named.
   Right: a real adaptive trajectory, stacked error terms, tolerance line, and
   first valid stopping checkpoint. Caption defines `n`, `M`, metric, confidence,
   and the single intended takeaway.
2. **Exact Gaussian audit.** Coverage versus nominal confidence, actual error
   and certificate versus `M`, and selected `M` versus synthetic size. Include
   uncertainty over independent synthesis runs.
3. **What more datasets cannot fix.** Side-by-side compatible, incompatible,
   and weak-curvature examples. Emphasize bias/component floors and abstention.
4. **Calibration and conservatism.** Certificate-to-error ratio and stopping
   rate across dimension, tolerance, and synthetic size; avoid red-green color
   coding.

## Planned tables

1. A compact map from error term to cause, computable input, reduction strategy,
   and failure behavior.
2. Exact experiment grid and summary statistics: runs, coverage, stopping rate,
   median selected `M`, median slack, and maximum observed error/certificate.
3. Assumption audit for each model and which quantities are analytic versus
   numerical reference values.
