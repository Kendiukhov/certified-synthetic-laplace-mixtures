# Model-specific KGB Theorem 17 implementation

This note maps `src/cslm/kgb.py` to Kasprzak, Giordano, and Broderick (JMLR
2025), Theorem 17. The implementation was checked against the typeset theorem
and definitions in Sections 2.1--2.5 of the official JMLR PDF, not against OCR
alone.

## Model and notation

For `n=sample_size`, `k=successes`, and scalar parameter `theta`, the code uses

\[
L_n(\theta)=k\theta-n\log(1+e^\theta),\qquad
\pi(\theta)=\mathcal N(\mu_0,\sigma_0^2).
\]

The paper's quantities become:

- `mle` is \(\hat\theta_n=\log\{k/(n-k)\}\), which is finite and unique only
  when \(0<k<n\).
- `map` is \(\bar\theta_n\), the unique root of
  \(n\sigma(\theta)+(\theta-\mu_0)/\sigma_0^2-k=0\).
- `j_hat` is \(\hat J_n(\hat\theta_n)=\hat p(1-\hat p)\).
- `j_bar` is
  \(\bar J_n(\bar\theta_n)=\bar p(1-\bar p)+1/(n\sigma_0^2)\).
- `LOGISTIC_THIRD_DERIVATIVE_MAX` is both \(M_2\) and \(\bar M_2\):
  \(\sup_p|p(1-p)(1-2p)|=\sqrt 3/18\). The Normal log-prior has zero third
  derivative.
- `log_m_hat_1` is \(\log\hat M_1\). For a Normal prior, the maximum of
  \(1/\pi(\theta)\) on the MLE ball occurs at its endpoint farthest from
  \(\mu_0\), so no numerical maximization is used.
- `j_hat_p` is
  \(\hat J_n^p(\hat\theta_n,\delta)=\hat J_n+\delta M_2/3\).
- `d_bar` and `d_hat_p` are, respectively,
  \(\bar{\mathscr D}(n,\bar\delta)\) and
  \(\hat{\mathscr D}^{p}(n,\delta)\) from Section 2.5.

## Assumptions 1--6

Every Cartesian-product pair from the declared finite `delta_grid` and
`delta_bar_grid` receives six explicit checks. Strict inequalities remain
strict in code; no numerical tolerance is used to turn a failed assumption
into a pass.

1. Interior counts give the unique finite MLE; the global third-derivative
   constant above applies on every MLE ball.
2. Positivity of the Normal density and the analytic endpoint formula give
   \(\hat M_1\).
3. The Normal-prior posterior is strictly log-concave, hence has a unique MAP;
   its normalized third derivative has the same global bound.
4. The two scalar concentration inequalities are evaluated directly:
   \(\max\{|\hat\theta_n-\bar\theta_n|,(n\bar J_n)^{-1/2}\}<\bar\delta\)
   and \((n\hat J_n^p)^{-1/2}<\delta\).
5. The code checks \(\bar J_n>\bar\delta\bar M_2\).
6. Set \(r=\bar\delta-|\hat\theta_n-\bar\theta_n|\). On
   \([\hat\theta_n-r,\hat\theta_n+r]\), the normalized negative
   log-likelihood has curvature \(\sigma(\theta)(1-\sigma(\theta))\). Its
   minimum is attained at an endpoint. Taylor's theorem inside the interval
   and monotonicity outside it therefore certify
   \[
   \bar\kappa={1\over2}r^2
   \min_{s\in\{-1,1\}}\sigma(\hat\theta_n+sr)
                         \{1-\sigma(\hat\theta_n+sr)\}>0.
   \]
   This is a conservative analytic lower bound for the global separation in
   Assumption 6, not the output of a local or global numerical optimizer.

All-success and all-failure datasets return named failures because the
unregularized binomial-logistic MLE is not finite. A failed assumption returns
only the trivial TV bound one; it is never represented as a successful
Theorem 17 diagnostic.

## Bound and scale

For dimension one, the three logged terms are exactly

\[
{\sqrt{3\bar J_n^{-1}}\bar M_2
 \over4\sqrt{(\bar J_n-\bar\delta\bar M_2)
 (1-\bar{\mathscr D})}\sqrt n},\qquad
2\bar{\mathscr D},\qquad
{2\sqrt{\hat J_n^p}\hat M_1
 \over\sqrt{2\pi}(1-\hat{\mathscr D}^p)}
\sqrt n e^{-n\bar\kappa}.
\]

The returned certificate is their sum capped at one. Although Theorem 17 is
written for the standardized posterior, TV invariance under a common affine
map makes the same bound valid for the original posterior versus
\(\mathcal N(\bar\theta_n,1/(n\bar J_n))\).

## Numerical scope and formula audit

The implementation uses log-space arithmetic for the potentially enormous
prior and likelihood-tail constants, and it rejects non-finite intermediate
quantities. `tests/test_kgb.py` compares every selected bound to high-accuracy
quadrature over balanced, imbalanced, weak-prior, and shifted-prior settings.

There is no unresolved formula ambiguity in the implemented TV result. In
particular, inspection of the typeset Theorem 17 confirms that the numerator is
\(\sqrt{3\operatorname{Tr}(\bar J_n^{-1})}\bar M_2\), and that both
\(\bar J_n-\bar\delta\bar M_2\) and \(1-\bar{\mathscr D}\) lie under the
denominator's square root. OCR extraction obscures both radical scopes. The
computations are auditable floating-point evaluations, not formal
interval-arithmetic proofs; claims in the paper should preserve that
distinction.
