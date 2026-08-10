# Adversarial AISTATS/JMLR review

> **Historical pre-revision audit.** This document intentionally preserves the
> first reject-level review. Its P0 findings drove the required target-gap API,
> fail-closed KGB implementation, stronger experiments, and manuscript
> qualifications. It should not be read as a description of the final tree;
> the final code and manuscript audits report the post-revision state.

Audit date: 2026-08-10. Files reviewed: `notes/claims_and_threats.md`,
`notes/literature.md`, `notes/theory.md`, `notes/experiment_design.md`, all
modules in `src/cslm/`, and the current tests. I checked the two anchor papers
against their official JMLR versions, inspected the relevant theorems in the
official PDFs, ran the test suite, and performed small analytic/numerical
cross-checks. This is a review of the current repository, not of a finished
manuscript.

## Recommendation: reject in present form; potentially publishable after major revision

The elementary certification core is mathematically sound: the triangle
decomposition, bounded-query Hoeffding boundary, Hilbert-valued MMD boundary,
metric conversions, Gaussian TV envelope, and alpha-spending argument all use
valid constants. The paper's present empirical and implementation story does
not, however, deliver the advertised combination of the two JMLR papers. The
only non-Gaussian code uses a different strong-log-concavity bound, while no
KGB diagnostic or its assumption/failure checks are implemented. The current
benchmarks are two scalar toys and omit essentially every comparator needed to
establish usefulness or novelty. Most importantly, the provider-audit API omits
the provider--analyst target gap; without an explicit exact-congeniality
assumption it can return a false certificate.

## P0: correctness and claim-safety issues

### 1. The provider audit does not certify an arbitrary analyst target

`audit_provider_bias` (`src/cslm/certificate.py:234`) uses the valid tower
identity

\[
\Pi_z^S=\mathbb E[\Pi_{z,S}^S\mid z]
\]

inside one provider joint model. It therefore estimates the provider-model gap
between \(\Pi_z^S\) and the ideal downstream mixture. It does **not** by itself
bound the desired analyst gap from \(\Pi_z^A\). The same omission affects
`provider_mmd_bias_bound` (`src/cslm/mmd.py:92`). The correct generic bound has
an additional target-congeniality term, for example

\[
 |\Pi_z^A f-\mathbb E\Pi_S^A f|
 \leq (b-a)\,\mathrm{TV}(\Pi_z^A,\Pi_z^S)
      + |\mathbb E(\Pi_{z,S}^Sf-\Pi_S^Af)|,
\]

and analogously \(2\kappa g_z\) for MMD when
\(k(q,q)\leq\kappa^2\).

A two-point counterexample is immediate: let the provider target, every
augmented posterior, and every downstream posterior equal \(\delta_0\), while
the analyst target is \(\delta_1\), and take \(f(q)=q\) on \(\{0,1\}\). Both
provider audit routines return zero with exact components, while the true
analyst-target bias is one. This is exactly the indistinguishable-world issue
the notes otherwise recognize.

Concrete fix:

- State exact target congeniality \(\Pi_z^A=\Pi_z^S\) as a required assumption
  everywhere the current audit is called a synthetic-bias certificate, or add a
  required `target_gap_bound` to both provider APIs and propagate it into the
  final certificate.
- Rename the raw audit output to `provider_model_bias_bound` unless that gap has
  been added.
- Add the counterexample above as a unit test/theorem example.
- Qualify intended claim 4 in `notes/claims_and_threats.md`: augmented-versus-
  downstream comparison certifies the full bias only under a stated provider
  joint-model identity and target-congeniality bound.

The current Gaussian and logistic experiments happen to have zero target gap:
the provider and analyst agree on the observed-data target and disagree only
on the shifted synthetic likelihood. Their numerical tower identities are
correct to floating-point error. That special construction does not make the
generic API safe.

### 2. The code does not implement the advertised KGB component diagnostic

Intended claim 3 says the Kasprzak--Giordano--Broderick (KGB) TV/W1 diagnostics
are translated componentwise and that diagnostic failures are surfaced. In
the current code there is no implementation of KGB Theorem 17 or 18, no
representation of their radius, curvature, local third-derivative, prior-tail,
or global-separation constants, and no KGB failure state. The Gaussian
benchmark has exact Gaussian components. The logistic benchmark uses a
separate global strong-log-concavity argument:

\[
W_1(P,Q)\leq W_2(P,Q)
\leq \frac{\sqrt{3}L_3}{2\alpha H}.
\]

That inequality is valid: combine the \(\alpha\)-log-concave target's
log-Sobolev and \(T_2\) inequalities with the Gaussian score remainder
\(|V'(x)-H(x-\hat\theta)|\leq L_3|x-\hat\theta|^2/2\) and
\(\mathbb E_Q|X-\hat\theta|^4=3/H^2\). But it is not the KGB diagnostic and does
not test the KGB assumptions emphasized by the paper.

Concrete fix: either (a) implement at least one complete KGB MAP- or
MLE-centered bound, with analytic/interval-certified constants and explicit
failure reasons, and use it in a nonconjugate experiment; or (b) narrow the
paper to a generic composition theorem that accepts external component bounds,
describe the logistic transport bound as a separate instantiation, and stop
claiming that the released implementation operationalizes KGB. Option (b)
substantially weakens the novelty story.

### 3. The present evidence cannot support the proposed general contribution

The experiments are a scalar conjugate normal model and an intercept-only,
globally log-concave binomial model. There is no real or realistic multivariate
analysis, no actual KGB computation, no multimodality or failed-global-
separation case, no dimension scaling, and no runtime comparison showing that
certification is affordable. A weak Gaussian prior makes the custom logistic
bound vacuous, but that is not a test of KGB's advertised non-strongly-
log-concave regime.

Concrete fix before submission:

- Add a multivariate logistic/GLM benchmark in which all constants used by a
  KGB theorem are genuinely certified, plus a case that fails a named KGB
  assumption and abstains.
- Include at least one realistic dataset or provider mechanism; scalar toy
  calculations should remain theorem sanity checks, not the main evidence.
- Compare adaptive cost/error against prespecified fixed \(M\), Reiter/von-
  Hippel-style imputation-count rules where applicable, a modern bounded-mean
  confidence sequence, and an oracle smallest \(M\).
- Vary synthetic size \(N\) and mixture size \(M\) independently on a grid,
  not only through four hand-selected scenarios.
- Report actual termwise error, bound/actual ratio, abstention rate, coverage
  with binomial intervals, total work (not only wall time), and the fraction of
  bounds at the metric diameter. Two hundred trials are too few to make a
  convincing claim of 95% coverage: a rate near 0.95 has a standard error of
  about 1.5 percentage points before any multiple-scenario considerations.

## P1: theorem statements and statistical interfaces

### 4. The asymptotic anchor needs more than congeniality and “large synthetic data”

The official JMLR paper confirms that Theorem 9 assumes both congeniality and
Condition 7; Theorem 13 additionally uses the nonstandard uniform-integrability
Condition 11. Congeniality plus a large \(N\) alone is not the theorem. Tighten
intended claim 4 and all abstracts/introduction prose accordingly. A safe
statement is: under congeniality **and the common-random-limit condition of
Räisä et al.**, the ideal mixture bias vanishes; their rate result requires the
additional uniform-integrability condition and is not a computable finite-
sample witness.

Official records checked:

- Räisä, Jälkö, and Honkela, JMLR 26(74), 2025:
  <https://www.jmlr.org/papers/v26/23-1428.html>
- Kasprzak, Giordano, and Broderick, JMLR 26(87), 2025:
  <https://www.jmlr.org/papers/v26/24-0619.html>

### 5. The alpha-budget contract is underspecified for external/random bounds

`adaptive_certificate_path` spends all supplied `alpha` on its finite-mixture
Hoeffding event and treats `synthetic_bias_bound` as deterministic. That is
valid in the current oracle experiments. It is not automatically valid when an
external synthesis bound is itself a \((1-\alpha_b)\)-confidence bound. The
user must pass an already allocated \(\alpha_M\) and combine failure
probabilities externally. The same issue applies to any randomized numerical
component certificate.

Concrete fix: document the API contract as “conditional on simultaneous
validity of all supplied bounds,” expose a global error-budget helper, and add a
test/example with \(\alpha_b+\alpha_M=\alpha\). KGB bounds are deterministic
conditional on data only when every optimization constant is genuinely an
upper bound; numerical success probabilities must otherwise also enter the
budget.

### 6. The optional-stopping argument is valid, but its registration assumptions must be theorem-level

For the bounded query, the code uses

\[
r_M=(b-a)\sqrt{\frac{\log(2/\delta_j)}{2M}},\qquad
\delta_j=\frac{6\alpha}{\pi^2j^2},
\]

which is the correct two-sided Hoeffding radius. With custom checkpoints,
`j=look_index`; when every sample size is checked, `j=M`. The union bound is
therefore simultaneous and first-passage stopping is valid. It remains valid
when the observed average component bound helps determine stopping because
those component inequalities are pathwise; no independence from that average
is needed.

The guarantee nevertheless requires that the query, its range, the kernel and
bandwidth for MMD, the checkpoint sequence, tolerance, maximum budget, and
alpha allocation are fixed independently of the inspected path (or included in
a registered finite family with another union bound). Put these conditions in
the main theorem and algorithm input, not only in limitations prose. A
data-selected query or bandwidth is not covered.

### 7. The Gaussian TV formula is correct, but the scaling claim is regime-specific

For scalar \(G_X=N(M_X,v)\), \(M_X\sim N(\mu,a^2)\), direct integration confirms

\[
\int\sqrt{\mathbb E g_X(q)^2}\,dq
=\left(\frac{v+2a^2}{v}\right)^{1/4}.
\]

Thus `gaussian_location_tv_mixture_radius` correctly returns

\[
\min\!\left\{1,
\frac{[(v+2a^2)/v]^{1/4}}{2\sqrt M}
+\sqrt{\frac{\log(1/\delta)}{2M}}
\right\}.
\]

The multivariate determinant expression in `notes/theory.md` is also correct.
However, \(\mathcal A_N\asymp N^{d/4}\) and hence the sufficient condition
\(M\gg N^{d/2}\) require fixed \(d\), uniformly controlled eigenvalues, fixed
between-component spread, and component covariance proportional to \(N^{-1}\).
They are not generic “regular Laplace component” facts when \(d\), the original
sample size, or conditioning changes jointly. State the precise asymptotic
regime around equations (35)--(36).

Also correct equation (28)'s discussion at `notes/theory.md:468`: because
\(U_k\) is defined with diameter capping, it cannot have a liminf larger than
\(2\sqrt K\). The claimed lower bound is true only for the uncapped raw
certificate; name that separate quantity or write
\(\lim U_k=\min\{2\sqrt K,2\sqrt K(\bar g_z+Eb+Ee)\}\) under the relevant laws
of large numbers.

### 8. Privacy language is mathematically defensible only as “no additional DP loss”

The post-processing statement is correct if every input to the audit—including
the augmented fits, stopping decision, and released bound—is a function only
of one fixed \((\varepsilon,\delta)\)-DP output and independent randomness. If
the provider re-reads raw confidential data, refits a private mechanism, or
issues fresh private queries, composition applies. This does not establish
semantic safety or absence of membership risk.

Concrete fix: avoid the unqualified phrase “privacy-preserving audit.” Say
“incurs no additional differential-privacy loss by post-processing under
Assumption DP-POST,” spell out the audit transcript, and give a separate branch
for raw-data access. Keep privacy accounting distinct from statistical
certificate coverage.

### 9. The literature audit omits directly relevant work on choosing the number of synthetic datasets

The novelty table should include Jackson, Mitra, Francis, and Dove (2022),
“On Integrating the Number of Synthetic Data Sets \(m\) into the ‘a priori’
Synthesis Approach,” *Privacy in Statistical Databases*, pp. 205--219, DOI
<https://doi.org/10.1007/978-3-031-13945-1_15>. It explicitly treats \(m\) as a
tuning parameter and analyzes a risk--utility tradeoff. It does not supply this
paper's posterior-distance certificate, but omitting a work whose title states
the same design variable invites a damaging novelty objection.

More broadly, “the open, publishable gap is ...” in `notes/literature.md` is a
conclusion from a targeted, not systematic, search. Use “candidate gap,” avoid
priority claims, publish exact search strings/databases/dates, and distinguish
the actual novelty: conditional error-budget composition plus a finite-
\(N\) witness and abstaining rule. The triangle inequality and alpha-spending
schedule alone are too elementary for a strong venue.

## P1: numerical and experimental validity

### 10. Logistic “ground truth” has no convergence verification

`src/cslm/logistic.py:143-160` ignores both error estimates returned by
`scipy.integrate.quad`; `normal_expectation` uses one fixed Gauss--Hermite order;
the grid W1/TV routines normalize a truncated grid and explicitly leave tail and
resolution checks to callers, but no caller performs them. `predictive_mass_error`
is recorded but never used as a failure threshold. Consequently, current exact-
reference labels are high-accuracy aspirations, not demonstrated ground truth.

Concrete fix:

- Check `quad` status/error against a declared tolerance and repeat with tighter
  tolerances or an independent change of variables.
- Compare at least two Gauss--Hermite orders and at least two doubled grids/tail
  widths; store convergence deltas in artifacts.
- Fail or mark a scenario unreliable when predictive mass, tail mass, or grid
  refinement exceeds tolerance.
- Add exhaustive small-\(n\) tests of actual component W1, not only sigmoid
  expectation error, against the analytic transport bound.

### 11. No stochastic coverage test targets the distribution-level bounds

The MMD tests check formulas and Gaussian identities, and the Gaussian TV test
checks only the envelope expression. Neither exercises repeated-sampling
coverage of the MMD or TV finite-mixture radius, including at a selected time.
Add Monte Carlo tests with exact Gaussian mixture distances and simultaneous
path coverage. `_gaussian_mmd_audit` truncates to at most 128 components, so it
may audit a different prefix from the selected mixture; do not present that as
the selected mixture's certificate unless the labels state this explicitly.

### 12. Reproducibility documentation is currently inconsistent

The README invokes nonexistent `scripts/run_experiments.py`,
`scripts/make_figures.py`, and `paper/main.tex`; the repository currently has
`scripts/run_all_experiments.py`. It also promises artifacts and a
`paper/reference_audit.md` that do not exist. BibTeX parses all 66 records, but
plain BibTeX warns that the `dwork2014algorithmic` book entry supplies both
`volume` and `number`. These are fixable, but a reviewer following the README
will presently fail before reproducing a figure.

## P2: code robustness and clarity

- `normal_total_variation` is accurate on ordinary inputs, but equal means with
  variances differing by roughly machine epsilon trigger division by zero at
  `src/cslm/gaussian.py:153` and a runtime warning. Handle the equal-mean/
  near-equal-variance case analytically and validate all parameters for
  finiteness. `normal_wasserstein_1` likewise accepts NaNs.
- The MMD API calls \(\kappa\) `kernel_bound`, whereas the theory calls
  \(K=\kappa^2\) the diagonal bound. The docstring is correct, but use one
  notation across code, theorem, and plots to prevent a square-root error by
  callers.
- MMD being characteristic does not make a fixed-bandwidth numerical value a
  strong finite-sample proxy for TV or credible-set coverage. Report bandwidth
  sensitivity only through preregistered kernels/error allocation, and avoid
  “distribution-level” wording that readers may interpret as uniform event
  control.
- Keep the exact distinction between the finite empirical average of exact
  components and the finite empirical average of Laplace components. The query
  code uses the former in Hoeffding and the observed average Laplace error
  pathwise; this is valid but should be shown explicitly in the algorithm proof.

## Constant-by-constant audit

| Item | Verdict | Required qualification |
|---|---|---|
| Scalar two-sided Hoeffding radius in `certificate.py` | Correct | iid conditional on fixed provider state; fixed bounded query; alpha allocated to this event. |
| Polynomial spending \(6\alpha/(\pi^2j^2)\) | Correct | checkpoint/look index must not be retroactively chosen. Spending at every \(M\) is conservative and valid. |
| MMD finite-mixture radius \(\kappa[1+\sqrt{2\log(1/\delta)}]/\sqrt M\) | Correct | \(k(x,x)\leq\kappa^2\), iid random component measures. |
| Provider MMD sampling radius with leading \(2\kappa\) | Correct | For the provider-model mean difference; add the analyst-target gap. |
| TV-to-query conversion \((b-a)\mathrm{TV}\) | Correct | Uses the stated \(\mathrm{TV}=\sup_A=\frac12L^1\) convention. |
| W1-to-query conversion \(\operatorname{Lip}(f)W_1\) | Correct | Finite first moments and a globally Lipschitz query. |
| TV-to-MMD conversion \(2\kappa\mathrm{TV}\) | Correct | Unit RKHS ball and diagonal bound above. |
| W1-to-RBF-MMD conversion \(W_1/\ell\) | Correct | Unit-amplitude Gaussian RBF with fixed length scale \(\ell\). |
| KGB TV affine rescaling | Correct | TV is invariant under the invertible \(\sqrt N\) affine map. |
| KGB W1 rescaling by \(1/\sqrt N\) | Correct | The official paper explicitly states this conversion for posterior means. |
| Logistic \(L_3=N\sqrt3/18\) | Correct | Scalar intercept-logistic likelihood; augmented bound sums observed and shifted-synthetic contributions. |
| Logistic W1 diagnostic \(\sqrt3L_3/(2\alpha H)\) | Correct | Separate LSI/transport result, not KGB; requires global \(V''\geq\alpha>0\). |
| Gaussian TV envelope and McDiarmid term | Correct | Envelope is a property of the full pre-stopping mixing law, not an estimate from observed components. |
| Provider scalar tower identity | Conditionally correct | Requires one coherent provider joint model; full analyst certificate additionally needs target congeniality/gap. |

## Checks performed

- `PYTHONPATH=src pytest -q`: 23 tests passed.
- Official JMLR metadata and the relevant Condition 7/Theorems 9 and 13, KGB
  Theorems 17 and 18, computability caveat, and original-scale W1 conversion were
  checked in the publisher PDFs.
- The shifted and unshifted logistic predictive laws satisfy the provider tower
  identity to about \(3\times10^{-16}\), with predictive mass error below
  \(9\times10^{-15}\) in the tested configurations.
- Direct numerical integration matched the scalar Gaussian envelope to about
  \(2\times10^{-16}\). Random ordinary-parameter checks of the closed-form
  Gaussian TV routine matched numerical integration to roughly \(10^{-10}\) or
  better; the near-equal-variance warning described above was reproduced.

The project should not claim a flawless end-to-end finite-sample KGB/synthetic-
mixture certificate until P0 items 1--3 are resolved. After those fixes, the
mathematical core can support a careful claim of a **conditional** certificate
and abstaining adaptive protocol; it cannot support assumption-free
certification of synthesizer compatibility, privacy, or arbitrary posterior
functionals.
