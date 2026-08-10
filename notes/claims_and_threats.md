# Claims, scope, and adversarial review checklist

## Intended claims

1. For any integral probability metric that is convex under mixing, the error
   of a finite mixture of per-synthetic-data Laplace approximations admits the
   deterministic decomposition

   `synthetic-data bias + finite-mixture error + average component error`.

2. For a bounded-kernel maximum mean discrepancy (MMD), the finite-mixture
   term has a dimension-free, high-probability bound that is simultaneous over
   a prespecified sequence of checkpoints. For a bounded posterior query, a
   scalar Hoeffding confidence sequence is sharper. Either bound permits a
   valid first-passing adaptive rule for the number of synthetic datasets.

3. The total-variation and 1-Wasserstein diagnostics of Kasprzak, Giordano,
   and Broderick can be translated componentwise into MMD or posterior-query
   error. A failed diagnostic is not silently discarded: the implementation
   reports failure or substitutes the metric diameter.

4. The consistency result of Räisä, Jälkö, and Honkela makes the
   synthetic-data bias asymptotically small under congeniality and their
   common-random-limit condition; the stated rate additionally needs their
   uniform-integrability condition. None makes the finite-sample term
   observable. A provider can audit it by comparing augmented and
   synthetic-only posteriors only under a coherent joint model and an explicit
   provider--analyst target-gap bound. Without provider information or a
   structural bound, a nontrivial data-only certificate is impossible.

5. The released adaptive rule controls its stated posterior metric/query at a
   data-dependent stopping time. It does not certify compatibility, privacy,
   numerical optimization, or arbitrary posterior functionals for free.

## Threats that must be addressed in the manuscript

- **Unidentifiable bias.** Two provider worlds can release identically
  distributed synthetic datasets while having different target posteriors.
  State and prove the resulting impossibility proposition.
- **Privacy accounting.** A provider audit must depend only on an already
  private statistic `Z` (hence is post-processing) or receive its own privacy
  analysis. It must not quietly inspect the raw confidential data.
- **Optional stopping.** Fixed-`M` bounds are invalid after repeatedly checking
  them. Use an alpha-spending schedule over declared checkpoints.
- **Metric mismatch.** Total variation, Wasserstein distance, MMD, and a single
  posterior query are different guarantees. Every graph and table must name
  the metric it evaluates.
- **Diagnostic assumptions.** The Laplace bounds require curvature, derivative,
  and tail-separation conditions. Numerical maximization is not an upper bound;
  analytic or interval-certified constants are needed for theorem-level claims.
- **Double use of approximation bounds.** A separately reportable provider
  bias audit can include augmented and downstream Laplace errors, while the
  final mixture also includes downstream error. Report this conservatism and a
  tighter direct provider certificate separately.
- **Vacuity.** Show the fraction of runs where the bound is below the metric
  diameter, the stopping rate, certificate/actual-error ratios, and deliberate
  no-stop cases.
- **Baselines.** Compare against fixed numbers of synthetic datasets and the
  asymptotic `M -> infinity` mixture, not only against a deliberately weak
  single-synthetic-dataset baseline.
- **Synthetic size versus mixture count.** Vary both independently. Increasing
  synthetic size can reduce bias while narrowing components and increasing the
  number of components needed to cover the target.
- **Incompatibility.** Include a misspecified/congeniality-failure experiment in
  which mixture count cannot repair bias.
- **Weak curvature.** Include a non-Gaussian setting where the component
  diagnostic becomes dominant or fails, and make the adaptive rule abstain.
- **Numerical reference quality.** Ground-truth one-dimensional posteriors must
  use normalized high-resolution quadrature with convergence checks; Gaussian
  cases should be independently evaluated from closed forms.
- **Reproducibility.** Freeze seeds, emit tidy raw results and a manifest, test
  identities and coverage logic, and build every paper number from artifacts.

## Narrative

The paper's memorable statement should be: *generate synthetic datasets until
the uncertainty from using finitely many of them is no larger than the errors
that more datasets cannot fix*. The three reported terms explain whether the
next unit of computation should be spent on more synthetic datasets, larger
synthetic datasets, or a better component approximation/model.
