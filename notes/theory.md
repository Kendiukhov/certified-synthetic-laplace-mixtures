# Theory note: finite-sample certification of synthetic-data Laplace mixtures

Status: internal theory lead note, 2026-08-10. The purpose of this document is to separate the theorem that can be proved from the theorem one might wish were true. In this note, a **Laplace mixture** means a finite mixture of Gaussian Laplace approximations; it does not mean a mixture of double-exponential distributions.

## 1. Executive conclusion

There is a clean deterministic decomposition. Conditional on the released observation $Z$, let $X_1,\ldots,X_M$ be independent synthetic data sets of size $N$, let $\Pi_x$ be the exact downstream posterior given synthetic data $x$, and let $G_x$ be its Gaussian Laplace approximation. Define

\[
\bar\Pi_N=\mathbb E(\Pi_X\mid Z),\qquad
\widehat\Pi_{N,M}=M^{-1}\sum_{i=1}^M\Pi_{X_i},\qquad
\widehat G_{N,M}=M^{-1}\sum_{i=1}^M G_{X_i}.
\]

For total variation (TV),

\[
\operatorname{TV}(\Pi_Z,\widehat G_{N,M})
\leq
\underbrace{\operatorname{TV}(\Pi_Z,\bar\Pi_N)}_{\text{synthetic-data bias}}
+\underbrace{\operatorname{TV}(\bar\Pi_N,\widehat\Pi_{N,M})}_{\text{finite-mixture error}}
+\underbrace{\frac1M\sum_{i=1}^M\operatorname{TV}(\Pi_{X_i},G_{X_i})}_{\text{observed component Laplace error}}. \tag{1}
\]

The same decomposition holds for any norm-based integral probability metric, including maximum mean discrepancy (MMD), with the corresponding component metric. Equation (1) is finite-sample and exact up to the triangle inequalities.

The difficult term is the first one. The synthetic-data paper proves that it vanishes asymptotically under congeniality and a Bernstein-von Mises condition. It does **not** give a finite-$N$, computable upper bound. Its stronger rate condition is uniform integrability, not a diagnostic that can be checked on an observed problem. Therefore:

* A nontrivial finite-sample certificate does not follow by merely putting the two 2025 JMLR theorems next to each other.
* A valid paper must add a quantitative finite-$N$ assumption or a provider-side bias witness. Exact congeniality is a structural assumption, not a statistic that can be validated using the synthetic data.
* Conditional on such a witness, the observed component error is bounded pathwise by the computable Kasprzak-Giordano-Broderick (KGB) diagnostics, and only the finite-mixture and bias-audit terms need confidence sequences. This yields a rigorous adaptive rule for $M$.
* A bounded-kernel MMD certificate is distribution-free for the finite-mixture term. A TV certificate is stronger, but it needs an explicit density-envelope constant. In the conjugate Gaussian case that constant is analytic and displays the expected requirement $M\gg N^{d/2}$.

The honest headline is therefore **"a computable finite-sample certificate conditional on explicit compatibility and envelope assumptions"**, not "an assumption-free certificate from synthetic data alone."

## 2. Audited source facts

The following facts were checked against the official papers and their linked code, not secondary summaries.

### 2.1 Synthetic-data paper

Source: Ossi Räisä, Joonas Jälkö, and Antti Honkela, ["On Consistent Bayesian Inference from Synthetic Data"](https://www.jmlr.org/papers/v26/23-1428.html), JMLR 26(74):1-65, 2025; [official PDF](https://www.jmlr.org/papers/volume26/23-1428/23-1428.pdf); [official linked code](https://github.com/DPBayes/NAPSU-MQ-bayesian-downstream-experiments), inspected at commit `b37db18e8a6ab4179669b8b2859dcdf061dd7cb1`.

Relevant results:

1. Their target is $p(Q\mid Z,I_A)$, where $Z=X$ without privacy and $Z=\widetilde s$ for a noisy differentially private release.
2. Their ideal synthetic mixture is
   \[
   \bar p_N(Q)=\int p(Q\mid X_N^*)p(X_N^*\mid Z)\,dX_N^*.
   \]
3. Definition 5 requires exact congeniality of the provider and analyst posteriors both given $Z$ and given every $X^*$. This is stronger than ordinary model adequacy.
4. Condition 7 requires $p(Q\mid Z,X_N^*)$ and $p(Q\mid X_N^*)$ to converge in TV, in probability, to a common random distribution. Theorem 9 then proves only
   $\operatorname{TV}(p(Q\mid Z),\bar p_N)\to0$
   as $N\to\infty$.
5. Theorem 13 gives an $O(R_N)$ rate only under Condition 11, a uniform-integrability assumption on the rescaled TV errors. The paper explicitly says it is unclear in what settings this condition holds, beyond their Gaussian demonstration with $R_N=N^{-1/2}$.
6. Section 3.4 proves an almost-sure $M\to\infty$ limit for fixed $N$, under continuity, domination, and compact-set arguments. It gives no finite-$M$ concentration bound. It also warns that taking $N\to\infty$ first at fixed $M$ produces increasingly narrow, spiky components and need not converge to the target in TV.
7. The released code uses fixed grids such as $M\in\{25,50,100,200,400\}$ and synthetic-size multipliers $N/n\in\{1,2,5,10,20\}$; it does not contain an adaptive certification rule.

### 2.2 Laplace-diagnostic paper

Source: Mikolaj J. Kasprzak, Ryan Giordano, and Tamara Broderick, ["How good is your Laplace approximation of the Bayesian posterior? Finite-sample computable error bounds for a variety of useful divergences"](https://www.jmlr.org/papers/v26/24-0619.html), JMLR 26(87):1-81, 2025; [official PDF](https://jmlr.org/papers/volume26/24-0619/24-0619.pdf); [official linked code](https://github.com/mikkasprzak/laplace_approximation), inspected at commit `2bfc458defe41f69eb9c4fbb371c3be29a99b4d6`.

Relevant results:

1. Theorem 17 is a finite-sample, data-dependent TV upper bound for the MAP-centered Gaussian Laplace approximation.
2. Theorem 18 bounds 1-Wasserstein distance and therefore posterior mean error.
3. Theorem 20 controls a quadratic integral probability metric and, together with Theorem 18, covariance error.
4. Theorems 22, 23, and 25 give MLE-centered analogues.
5. These are deterministic conditional-on-the-data results, provided all local derivative, curvature, prior, radius, and global separation assumptions are genuinely verified.
6. The authors explicitly warn that an ordinary numerical optimizer can underestimate a global supremum. Such an output is not a certificate. Rigorous analytic bounds, interval arithmetic, or another verified global method are required.
7. The constants can be large at small and moderate sample sizes; the authors themselves describe them as suboptimal. A value above the metric diameter is valid but vacuous.

## 3. Formal setup and the joint-model issue

All probabilities below are conditional on the actually released $Z=z$. This conditioning must be stated in the paper because the high-probability statement is over repeated generation of synthetic data, not over repeated collection of the original confidential data.

Let:

* $\Pi_z^A$ be the analyst's desired posterior on $q\in\mathbb R^d$.
* $S_N(\cdot\mid z)$ be the provider's posterior-predictive law for a synthetic data set $X$ of size $N$.
* $\Pi_{z,x}^S=p_S(q\mid z,x)$ be the provider-joint-model posterior after augmenting $z$ with a hypothetical $x$.
* $\Pi_x^A=p_A(q\mid x)$ be the analyst's ordinary downstream posterior from $x$.
* $G_x=\mathcal N(\mu_x,\Sigma_x)$ be the Gaussian Laplace approximation to $\Pi_x^A$, normally with $\mu_x$ the MAP and $\Sigma_x=(-\nabla^2\log p_A(q\mid x)|_{\mu_x})^{-1}$.

The provider identity

\[
\Pi_z^S=\int \Pi_{z,x}^S\,S_N(dx\mid z) \tag{2}
\]

is a tower-property statement inside **one joint target/synthesis model**. It is not true merely because a data generator emits plausible synthetic records. Introduce the finite-sample target-congeniality gap

\[
g_z:=\operatorname{TV}(\Pi_z^A,\Pi_z^S). \tag{3}
\]

Exact target congeniality sets $g_z=0$. Otherwise a declared bound $g_z\leq \bar g_z$ must enter every certificate. No amount of increasing $M$ estimates or removes this gap.

The required sampling assumption is:

> **IID-SYN.** Conditional on the fixed $Z=z$, $X_1,X_2,\ldots$ are independent and have the same exact law $S_N(\cdot\mid z)$. The decision to stop may depend on past synthetic data sets, but the generator law itself may not be retuned along the run.

Approximate MCMC draws, a shared latent parameter draw reused for every data set, common random numbers, or adaptively changing the synthesizer violate IID-SYN. They require a separate dependence or generator-approximation term.

## 4. The deterministic three-term theorem

We use the convention

\[
\operatorname{TV}(P,Q)=\sup_A|P(A)-Q(A)|=\tfrac12\int|p-q|
\]

when densities exist.

### Lemma 1 (mixture contraction)

If $P_x,Q_x$ are probability kernels and $S$ is a common mixing law, then

\[
\operatorname{TV}\left(\int P_xS(dx),\int Q_xS(dx)\right)
\leq\int \operatorname{TV}(P_x,Q_x)S(dx). \tag{4}
\]

The same result holds for an MMD or any integral probability metric defined as a supremum over a fixed function class.

**Proof.** For every measurable $A$, move the absolute value inside the integral and then take the supremum. For a norm-based MMD, use linearity of kernel mean embeddings and Jensen's inequality. $\square$

### Theorem 2 (canonical finite-sample decomposition)

Define

\[
\bar\Pi_N=\int\Pi_x^A S_N(dx\mid z),\qquad
\widehat\Pi_{N,M}=M^{-1}\sum_{i=1}^M\Pi_{X_i}^A,\qquad
\widehat G_{N,M}=M^{-1}\sum_{i=1}^M G_{X_i}.
\]

Then, for every $N,M\geq1$,

\[
\operatorname{TV}(\Pi_z^A,\widehat G_{N,M})
\leq \beta_N(z)+\mathcal C_{N,M}(z)+\widehat\lambda_{N,M}(z), \tag{5}
\]

where

\[
\begin{aligned}
\beta_N(z)&:=\operatorname{TV}(\Pi_z^A,\bar\Pi_N),\\
\mathcal C_{N,M}(z)&:=\operatorname{TV}(\bar\Pi_N,\widehat\Pi_{N,M}),\\
\widehat\lambda_{N,M}(z)&:=\frac1M\sum_{i=1}^M
\operatorname{TV}(\Pi_{X_i}^A,G_{X_i}).
\end{aligned} \tag{6}
\]

Moreover,

\[
\beta_N(z)
\leq g_z+\mathbb E_{S_N}\!\left[\operatorname{TV}(\Pi_{z,X}^S,\Pi_X^A)\mid z\right]. \tag{7}
\]

**Proof.** Insert the empirical exact-posterior mixture $\widehat\Pi_{N,M}$ and use the triangle inequality. Lemma 1 for the common empirical mixing measure gives
$\operatorname{TV}(\widehat\Pi_{N,M},\widehat G_{N,M})
\leq M^{-1}\sum_i\operatorname{TV}(\Pi_{X_i}^A,G_{X_i})$.
For (7), insert $\Pi_z^S$, apply (2), and then apply Lemma 1. $\square$

Equation (7) is where congeniality belongs. It also shows why a provider-joint-model identity is necessary. If only asymptotic congeniality is assumed, $g_z$ and the component discrepancy in (7) are finite-$N$ unknowns; convergence with no rate is not a numerical certificate.

## 5. Componentwise KGB diagnostics

For one synthetic data set $x$ of size $N$, write the generalized log-likelihood as $L_x(q)$, the log posterior as $\bar L_x(q)=L_x(q)+\log\pi(q)$, the MLE and MAP as $\widehat q_x$ and $\bar q_x$, and

\[
\widehat J_x=-N^{-1}L_x''(\widehat q_x),\qquad
\bar J_x=-N^{-1}\bar L_x''(\bar q_x).
\]

KGB Assumptions 1-6 collectively require, in abbreviated but operational form:

1. unique MLE and MAP;
2. three derivatives in certified balls of radii $\delta,\bar\delta$;
3. certified normalized third-derivative bounds $M_2,\bar M_2$;
4. a positive lower bound on the prior in the MLE ball;
5. their explicit radius/sample-size geometry inequalities;
6. local positive curvature, including $\bar\lambda_{\min}>\bar\delta\bar M_2$; and
7. a certified global log-likelihood separation $\bar\kappa>0$ outside the local basin.

Under these assumptions, KGB Theorem 17 gives

\[
\epsilon_x^{\mathrm{TV}}
:=\min\left\{1,
A_{1,x}N^{-1/2}
+2\bar{\mathcal D}_x(N,\bar\delta)
+A_{2,x}N^{d/2}e^{-N\bar\kappa_x}
\right\} \tag{8}
\]

with

\[
\operatorname{TV}(\Pi_x^A,G_x)\leq\epsilon_x^{\mathrm{TV}},\qquad
G_x=\mathcal N\!\left(\bar q_x,(N\bar J_x)^{-1}\right). \tag{9}
\]

The published constants are

\[
A_{1,x}=
\frac{\sqrt{3\operatorname{Tr}(\bar J_x^{-1})}\,\bar M_{2,x}}
{4\sqrt{(\bar\lambda_{\min,x}-\bar\delta\bar M_{2,x})(1-\bar{\mathcal D}_x)}}
\]

and

\[
A_{2,x}=
\frac{2|\det(\widehat J_x^p)|^{1/2}\widehat M_{1,x}}
{(2\pi)^{d/2}(1-\widehat{\mathcal D}_x^p)}.
\]

Here $\widehat J_x^p=\widehat J_x+(\delta M_{2,x}/3)I$, and the script-$\mathcal D$ terms are the explicit Gaussian concentration terms in KGB Section 2.5. Implementations should reproduce the paper's expressions directly rather than transcribing them from this note.

TV is invariant under invertible affine transformations. Therefore the KGB bound on the law of $\sqrt N(q-\bar q_x)$ is numerically the same bound in (9) for the posterior on the original $q$-scale.

By contrast, 1-Wasserstein distance is not scale invariant. If KGB Theorem 18 returns

\[
W_1\!\left(\mathcal L(\sqrt N(q-\bar q_x)),\mathcal N(0,\bar J_x^{-1})\right)\leq B_x,
\]

then the correct original-scale component bound is

\[
W_1(\Pi_x^A,G_x)\leq B_x/\sqrt N. \tag{10}
\]

Similarly, their scaled covariance statement must be divided by $N$ when reported for $q$. Omitting this KGB rescaling would make the units and constants wrong.

### Diagnostic failure policy

The code must never silently drop a component for which a KGB assumption cannot be verified.

* For TV, set $\epsilon_x^{\mathrm{TV}}=1$, the metric diameter, or abstain immediately.
* For bounded-kernel MMD, the fallback diameter is $2\sqrt K$.
* For $W_1$ on an unbounded parameter space there is no finite universal diameter. Abstain unless a separate compact-support or moment bound supplies one.
* A floating-point optimizer that merely reports a candidate maximum has not verified a derivative supremum or global separation condition. Underestimation invalidates coverage.

## 6. Making the synthetic-data bias finite-sample and computable

At least one of the following additional devices is necessary. None is implied by the two source papers alone.

### 6.1 Local likelihood-tilt witness

Assume the analyst and provider specify a common conditional model such that, for every synthetic $x$,

\[
\Pi_{z,x}^S(dq)=\frac{w_z(q)\Pi_x^A(dq)}{\int w_z(u)\Pi_x^A(du)},\qquad w_z(q)>0. \tag{11}
\]

In the standard conditionally independent construction, $w_z(q)\propto p(z\mid q)$. Assumption (11) is stronger than the posterior-only definition of congeniality in the synthetic-data paper and must be stated explicitly.

#### Lemma 3 (localized tilt bound)

Let $P^w(dq)=w(q)P(dq)/P(w)$, where $P(w)=\int w\,dP$. Suppose for a measurable set $A$,

\[
P(A^c)\leq\tau<1,\qquad 0<a\leq w(q)\leq b\ \text{on }A,
\qquad 0\leq w(q)\leq W\ \text{globally}.
\]

Then

\[
\operatorname{TV}(P,P^w)
\leq
\min\left\{1,
\tau+
\min\left(1,\frac{W\tau}{a(1-\tau)}\right)
+\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}
\right\}. \tag{12}
\]

The last term is equivalently

\[
\tanh\left(\frac{\sup_A\log w-\inf_A\log w}{4}\right). \tag{13}
\]

**Proof sketch.** Condition both $P$ and $P^w$ on $A$. The tight worst-case TV change from tilting a probability by a weight in $[a,b]$ is $(\sqrt b-\sqrt a)/(\sqrt b+\sqrt a)$; the extremizer puts weight only at the two endpoints. Also,

\[
P^w(A^c)\leq \frac{W P(A^c)}{aP(A)}\leq\frac{W\tau}{a(1-\tau)}.
\]

Finally insert the two conditional laws and use the triangle inequality, paying $P(A^c)+P^w(A^c)$. $\square$

For a computable witness, choose the Laplace ellipsoid

\[
A_x(R)=\{q:(q-\mu_x)^T\Sigma_x^{-1}(q-\mu_x)\leq R^2\}.
\]

By (9),

\[
\Pi_x^A(A_x(R)^c)
\leq \Pr(\chi_d^2>R^2)+\epsilon_x^{\mathrm{TV}}
=:\tau_x(R). \tag{14}
\]

Certified optimization of $w_z$ gives $a_x=\inf_{A_x}w_z$, $b_x^{\max}=\sup_{A_x}w_z$, and $W=\sup_qw_z$. Plugging these into (12) gives a computable number $b_N(x)\in[0,1]$ satisfying

\[
\operatorname{TV}(\Pi_{z,x}^S,\Pi_x^A)\leq b_N(x). \tag{15}
\]

This witness can shrink with $N$: the Laplace ellipsoid radius in the original parameter scale is typically $O(N^{-1/2})$, so the local oscillation of $\log w_z$ shrinks even though its global oscillation may be infinite. If $W=\infty$, $a_x=0$, or $\tau_x\geq1$, the witness is vacuous and the implementation must return $b_N(x)=1$ or abstain.

### 6.2 Paired augmented-posterior witness

If the provider can evaluate the augmented posterior $\Pi_{z,x}^S$, run a verified Laplace diagnostic on both posteriors. If

\[
\operatorname{TV}(\Pi_{z,x}^S,G_{z,x}^+)\leq\epsilon_{z,x}^+,
\qquad
\operatorname{TV}(\Pi_x^A,G_x)\leq\epsilon_x,
\]

then

\[
b_N(x)=\min\{1,\epsilon_{z,x}^++h_x+\epsilon_x\},\qquad
h_x\geq\operatorname{TV}(G_{z,x}^+,G_x), \tag{16}
\]

is valid. A closed-form computable choice is Pinsker's bound

\[
h_x=\min\left\{1,
\sqrt{\tfrac12\min\{\operatorname{KL}(G_{z,x}^+\|G_x),
\operatorname{KL}(G_x\|G_{z,x}^+)\}}
\right\}, \tag{17}
\]

using the standard exact Gaussian KL formula. This route is general but can double count $\epsilon_x$ when (16) is inserted into the canonical decomposition (5). The bound remains valid; the paper should report the looseness.

There is a sharper MLE-centered observation when (11) holds. The two posteriors use the same synthetic likelihood but different priors $\pi(q)$ and $\pi_z(q)\propto w_z(q)\pi(q)$. KGB Theorem 22 approximates both by the same likelihood-only Gaussian

\[
G_x^{\mathrm{MLE}}=\mathcal N(\widehat q_x,(N\widehat J_x)^{-1}).
\]

Hence

\[
\operatorname{TV}(\Pi_{z,x}^S,\Pi_x^A)
\leq
\epsilon_x^{\mathrm{MLE}}(\pi_z)+\epsilon_x^{\mathrm{MLE}}(\pi). \tag{18}
\]

This is a finite-sample analogue of the common-limit Condition 7. It is only computable if all KGB prior constants for the normalized $\pi_z$ are certified; an unknown normalizing constant cannot be ignored.

### 6.3 Provider-supplied deterministic budget

The simplest interface is a provider-supplied, audited value

\[
\beta_N(z)\leq \bar\beta_N(z). \tag{19}
\]

The analyst can then omit estimation of $b_N(X)$. This is the right interface when $Z$ is confidential. The provider must disclose the assumptions and method used to obtain (19); differential privacy by itself does not imply a small $\bar\beta_N$.
In the confidence sequences below, replace the combined term
$\bar g_z+u_b(j)$ by $\bar\beta_N(z)$, omit $\alpha_b$, and allocate the
remaining failure probability to the exact-mixture Monte Carlo term in the
primary MMD certificate. In the optional population-Laplace TV route, allocate
it between the population-component UCB and finite-mixture terms.

## 7. An anytime-valid, fully computable MMD certificate

This is the broadest finite-mixture result because it does not require bounded component means or covariances.

Choose a positive-definite kernel $k$ before drawing the adaptive sequence and assume

\[
\sup_q k(q,q)\leq K<\infty. \tag{20}
\]

Let $d_k$ be MMD. A Gaussian radial-basis-function kernel has $K=1$ and is characteristic, meaning $d_k(P,Q)=0$ only when $P=Q$. Since every unit-RKHS function is bounded by $\sqrt K$,

\[
d_k(P,Q)\leq2\sqrt K\operatorname{TV}(P,Q). \tag{21}
\]

For Gaussian components and the kernel $k_\ell(q,q')=\exp(-\|q-q'\|^2/(2\ell^2))$, all component inner products are analytic:

\[
\begin{split}
&\mathbb E_{U\sim\mathcal N(\mu,\Sigma),V\sim\mathcal N(\nu,\Lambda)}k_\ell(U,V)\\
&\quad=|I+(\Sigma+\Lambda)/\ell^2|^{-1/2}
\exp\left[-\tfrac12(\mu-\nu)^T(\ell^2I+\Sigma+\Lambda)^{-1}(\mu-\nu)\right]. \tag{22}
\end{split}
\]

Thus the reported mixture and any pairwise MMD diagnostic can be evaluated without posterior Monte Carlo.

### Checkpoint schedule

Use checkpoints $m_j$, for example $m_j=2^j$, $j=0,1,2,\ldots$, and weights

\[
\omega_j=\frac{6}{\pi^2(j+1)^2},\qquad \sum_{j\geq0}\omega_j=1. \tag{23}
\]

Split the desired conditional failure probability as

\[
\alpha_b+\alpha_M=\alpha. \tag{24}
\]

For observed valid witnesses $b_i=b_N(X_i)\in[0,1]$ and component bounds $e_i=\epsilon_{X_i}^{\mathrm{TV}}\in[0,1]$, define at checkpoint $m=m_j$

\[
\begin{aligned}
r_b(j)&=\sqrt{\frac{\log(1/(\alpha_b\omega_j))}{2m}},
&u_b(j)&=\min\{1,\bar b_m+r_b(j)\},\\
\bar e_m&=\frac1m\sum_{i=1}^m e_i,\\
c_k(j)&=\sqrt{\frac K m}+\sqrt{\frac{2K\log(1/(\alpha_M\omega_j))}{m}}.
\end{aligned} \tag{25}
\]

### Theorem 4 (simultaneous MMD certificate)

Assume (2), IID-SYN, a declared $g_z\leq\bar g_z$, valid $b_i$'s, and valid KGB component diagnostics. Then, conditional on $Z=z$, with probability at least $1-\alpha$, simultaneously at every checkpoint,

\[
d_k(\Pi_z^A,\widehat G_{N,m_j})
\leq U_k(j), \tag{26}
\]

where

\[
U_k(j)=\min\left\{2\sqrt K,
2\sqrt K\,[\bar g_z+u_b(j)+\bar e_{m_j}]+c_k(j)
\right\}. \tag{27}
\]

The inner sum can also be capped at one before multiplication by $2\sqrt K$.

**Proof sketch.** One-sided Hoeffding bounds and the allocation $\alpha_b\omega_j$ imply $\mathbb E b_N(X)\leq u_b(j)$ simultaneously over $j$. No probability budget is needed for $\bar e_m$: once the data sets are observed, each valid $e_i$ bounds its component deterministically. For the exact-posterior finite-mixture term, let
$\xi_X=\mathbb E_{\Pi_X^A}k(Q,\cdot)$ be the exact component kernel mean.
Then $\|\xi_X\|\leq\sqrt K$,

\[
\mathbb E\left\|m^{-1}\sum_{i=1}^m\xi_{X_i}-\mathbb E\xi_X\right\|\leq\sqrt{K/m},
\]

and changing one $X_i$ changes this norm by at most $2\sqrt K/m$. McDiarmid's inequality gives the second term in $c_k(j)$. Finally,
$d_k(\widehat\Pi_{N,m},\widehat G_{N,m})
\leq2\sqrt K\,m^{-1}\sum_i e_i$ pathwise. Union bound with
(23)-(24), then use (5), (7), and (21). $\square$

### Adaptive stopping rule

For a predeclared tolerance $\eta$, stop at

\[
\tau=\inf\{m_j:U_k(j)\leq\eta\}. \tag{28}
\]

Because (26) holds simultaneously over all checkpoints, it also holds at the random stopping time $\tau$. This is optional-stopping validity by a simple summable union bound; no asymptotic argument is involved.

If $U_k(j)>\eta$ up to a predeclared computational cap, return **not certified**. Increasing $M$ shrinks the explicit confidence radius and finite-mixture term. The newly observed component average can move in either direction; its typical scale is governed by $N$ and the downstream model, not by averaging alone. Under IID-SYN, the strong law gives, before metric-diameter capping,

\[
2\sqrt K\,[\bar g_z+u_b(j)+\bar e_{m_j}]+c_k(j)
\longrightarrow
2\sqrt K\,[\bar g_z+\mathbb E b_N(X)+\mathbb E e_X]
\]

almost surely along the checkpoints. If this limiting floor exceeds $\eta$, the correct action is to increase $N$, improve the component approximation, revise the joint model, or report failure - not to generate synthetic data forever.

### Kernel and query selection

The kernel, including its bandwidth, must be fixed before observing the adaptive sequence. Alternatively, register a finite family $k_1,\ldots,k_J$ and allocate failure probability across all $J$ certificates. Choosing the best-looking bandwidth from the same sequence without a union bound invalidates (26).

The same rule applies to query-specific guarantees. A query selected after looking at the mixture is not covered by a pointwise Hoeffding bound. Use the TV certificate below, sample splitting, or a predeclared finite query family with a union bound.

MMD controls a smooth function class and is not a TV or credible-set-coverage guarantee. A fixed broad kernel can miss narrow local discrepancies that TV detects. The paper should report this difference rather than treating the metrics as interchangeable.

## 8. A stronger TV confidence sequence under a density envelope

MMD is always available for bounded kernels. TV needs more structure because
there is no distribution-free TV concentration bound for the empirical mixture
of arbitrary exact posteriors. For this optional route, return to the
population-Laplace decomposition

\[
\bar G_N=\mathbb E[G_X\mid z],\qquad
\lambda_N=\mathbb E[\operatorname{TV}(\Pi_X^A,G_X)\mid z],
\]

\[
\operatorname{TV}(\Pi_z^A,\widehat G_{N,M})
\leq \beta_N(z)+\lambda_N(z)
+\operatorname{TV}(\bar G_N,\widehat G_{N,M}). \tag{28a}
\]

Unlike the primary sample-path MMD certificate, (28a) contains the population
mean component error. Choose
$\alpha_b+\alpha_L+\alpha_M=\alpha$ and, at checkpoint $m=m_j$, define

\[
r_L(j)=\sqrt{\frac{\log(1/(\alpha_L\omega_j))}{2m}},
\qquad
u_L(j)=\min\{1,\bar e_m+r_L(j)\}. \tag{28b}
\]

Since $\operatorname{TV}(\Pi_X^A,G_X)\leq e_X$, one-sided Hoeffding gives
$\lambda_N\leq\mathbb E e_X\leq u_L(j)$ simultaneously over checkpoints
with failure probability at most $\alpha_L$. If a
provider-supplied deterministic $\bar\beta_N$ is used, replace
$\bar g_z+u_b(j)$ below by $\bar\beta_N$ and omit $\alpha_b$.

Let $g_X(q)$ be the density of $G_X$, and suppose a deterministic, pre-stopping constant $\mathcal A_N(z)<\infty$ satisfies

\[
\int\sqrt{\mathbb E[g_X(q)^2\mid z]}\,dq\leq\mathcal A_N(z). \tag{29}
\]

This is an $L^1$ second-moment envelope for the random component density. It is a property of the full posterior-predictive mixing law, not merely the already observed components.

### Theorem 5 (simultaneous TV finite-mixture bound)

At every checkpoint $m=m_j$, define

\[
c_{\mathrm{TV}}(j)=
\frac{\mathcal A_N(z)}{2\sqrt m}
+\sqrt{\frac{\log(1/(\alpha_M\omega_j))}{2m}}. \tag{30}
\]

Under IID-SYN, with probability at least $1-\alpha_M$, simultaneously for all checkpoints,

\[
\operatorname{TV}(\bar G_N,\widehat G_{N,m_j})\leq c_{\mathrm{TV}}(j). \tag{31}
\]

Consequently, with the bias UCB from (25) and the optional population-component
UCB in (28b),

\[
\operatorname{TV}(\Pi_z^A,\widehat G_{N,m_j})
\leq
U_{\mathrm{TV}}(j)
:=\min\{1,\bar g_z+u_b(j)+u_L(j)+c_{\mathrm{TV}}(j)\} \tag{32}
\]

simultaneously with total failure probability $\alpha_b+\alpha_L+\alpha_M$. The stopping rule is the analogue of (28) with $U_{\mathrm{TV}}$.

**Proof.** Let $\bar g=\mathbb E g_X$ and $\widehat g_m=m^{-1}\sum_i g_{X_i}$. Jensen and Cauchy-Schwarz give

\[
\mathbb E\operatorname{TV}(\bar G_N,\widehat G_{N,m})
\leq\frac{1}{2\sqrt m}\int\sqrt{\operatorname{Var}(g_X(q))}\,dq
\leq\frac{\mathcal A_N}{2\sqrt m}.
\]

Replacing one component changes TV by at most $1/m$. McDiarmid's inequality gives the second term of (30), and (23) makes the result simultaneous. $\square$

### Exact Gaussian envelope and the $M$-versus-$N$ scaling

Suppose in one dimension

\[
G_X=\mathcal N(m_X,v),\qquad m_X\mid z\sim\mathcal N(\mu,a^2), \tag{33}
\]

with fixed component variance $v>0$. Direct Gaussian integration gives the exact envelope

\[
\mathcal A_N
=\int\sqrt{\mathbb E[g_{m_X}(q)^2]}\,dq
=\left(\frac{v+2a^2}{v}\right)^{1/4}
=\left(\frac{2(a^2+v/2)}{v}\right)^{1/4}. \tag{34}
\]

Indeed,

\[
\mathbb E[g_{m_X}(q)^2]
=\frac{1}{2\pi v}\left(\frac{v}{v+2a^2}\right)^{1/2}
\exp\left[-\frac{(q-\mu)^2}{v+2a^2}\right],
\]

and integrating its square root gives (34). Thus the constant
$\{2(a^2+v/2)/v\}^{1/4}$ is correct for (29), not merely an upper bound.

In $d$ dimensions, if

\[
G_X=\mathcal N(m_X,V),\qquad m_X\sim\mathcal N(\mu,A),
\]

with fixed positive-definite $V$, then

\[
\mathcal A_N=\det(I+2V^{-1/2}AV^{-1/2})^{1/4}. \tag{35}
\]

For regular Laplace components $V\asymp N^{-1}I_d$ while the between-component spread $A\asymp I_d$. Hence $\mathcal A_N\asymp N^{d/4}$, and the sufficient TV Monte Carlo scaling from (30) is

\[
M\gg N^{d/2} \tag{36}
\]

for the finite-mixture term to vanish. This is a sufficient scaling from this certificate, not a claimed minimax lower bound. It mathematically explains the spikiness and non-commuting limits observed in Section 3.4 of the synthetic-data paper.

For nonconjugate models, (29) may be bounded analytically, by verified quadrature, or by a provider-side theorem. Estimating $\mathcal A_N$ from the same observed components and then treating it as fixed is not valid without another confidence sequence.

An alternative TV route uses a fixed reference density $r$ and a bound on $\int g_X^2/r$. For Gaussian $g=\mathcal N(\mu,\Sigma)$, $r=\mathcal N(m,S)$,

\[
\int\frac{g(q)^2}{r(q)}dq
=\frac{|S|}{\sqrt{|\Sigma|\,|2S-\Sigma|}}
\exp\left((\mu-m)^T(2S-\Sigma)^{-1}(\mu-m)\right), \tag{37}
\]

provided $2S-\Sigma\succ0$. This is useful if a deterministic compact envelope for all future component parameters is available, but (29) is cleaner in the Gaussian hierarchical example.

## 9. Predeclared posterior queries

For a fixed bounded query $f$, $|f|\leq F$, Equation (5) and TV duality give
the sample-path decomposition

\[
\begin{split}
&\left|\mathbb E_{\Pi_z^A}f
-\frac1M\sum_{i=1}^M\mathbb E_{G_{X_i}}f\right|\\
&\quad\leq
2F\beta_N
+\left|
\mathbb E_{X\sim S_N}\mathbb E_{\Pi_X^A}f
-\frac1M\sum_{i=1}^M\mathbb E_{\Pi_{X_i}^A}f
\right|
+\frac{2F}{M}\sum_{i=1}^M e_i. \tag{38}
\end{split}
\]

At checkpoint $m_j$, two-sided Hoeffding bounds the middle, exact-posterior
finite-mixture term by

\[
F\sqrt{\frac{2\log(2/(\alpha_f\omega_j))}{m_j}}. \tag{39}
\]

The exact posterior expectations in that middle term need not be evaluated:
the radius follows solely from their deterministic range $[-F,F]$.
Thus, with the bias audit and $\alpha_b+\alpha_f=\alpha$, the computable
query certificate is

\[
2F[\bar g_z+u_b(j)+\bar e_{m_j}]
+F\sqrt{\frac{2\log(2/(\alpha_f\omega_j))}{m_j}}.
\]

No $\alpha_L$ term is needed: $\bar e_{m_j}$ is the observed average of
deterministic component bounds. This result is useful for a predeclared list
of event probabilities, including fixed credible-set candidates. Allocate
$\alpha_f$ across a finite list. A credible region optimized after seeing the
same mixture is not a predeclared query; use TV (which is uniform over all
measurable sets) or sample splitting.

Unbounded posterior means are not covered by (38). For means, use KGB's 1-Wasserstein bound with the $N^{-1/2}$ rescaling in (10), plus an explicit sub-Gaussian or bounded-diameter concentration result for the random Gaussian component means.

## 10. Impossibility and non-identifiability statements

### Proposition 6 (no data-only finite-sample bias certificate without a bridge assumption)

Consider any procedure whose observable transcript consists only of synthetic data, downstream fits, and their diagnostics. Suppose a model class contains two worlds with the same law for that transcript but with synthetic-data biases zero and one. Any upper confidence bound $U\in[0,1]$ that covers the bias with probability at least $1-\alpha$ uniformly over both worlds must satisfy

\[
\Pr(U=1)\geq1-\alpha
\]

under their common transcript law.

**Proof.** In the second world, coverage requires $U\geq1$ with probability $1-\alpha$. Since $U\leq1$ and the transcript distribution is identical, the same statement holds in the first world. $\square$

The two-world construction is immediate when provider/analyst congeniality is unrestricted: hold the synthetic generator and downstream analysis fixed, and change the inaccessible target posterior. Exact joint-model congeniality excludes that second world, but it is an assumption, not something learned from the transcript.

Likewise, asymptotic congeniality alone cannot yield a finite-$N$ number. The mathematical statement $a_N\to0$ places no nontrivial upper bound on a specified finite $a_{N_0}$; a sequence may equal one at $N_0$ and zero thereafter. A finite-sample paper needs a rate, a witness such as (12) or (16), or the declared budget (19).

## 11. Assumptions and failure modes that must be visible in the manuscript

1. **Joint model and target.** State precisely which joint law makes (2) true. Add $g_z$ if provider and analyst targets differ. Do not write $g_z=0$ as though it were empirically verified.
2. **Conditional iid generation.** The probability $1-\alpha$ is conditional on fixed $Z=z$. All synthetic data sets must be iid from one fixed posterior predictive. Approximate or correlated generation needs an added term.
3. **Synthetic size versus mixture size.** $N$ reduces deletion/prior influence and usually Laplace error; $M$ reduces only Monte Carlo and estimation error. Increasing $N$ can make fixed-$M$ TV error worse because components narrow.
4. **Verified global constants.** KGB's third-derivative and global-separation constants need genuine upper/lower certification. A local mode optimizer or random grid is not enough.
5. **Mode uniqueness.** The published KGB result assumes unique MLE/MAP. Label switching or multimodal posteriors do not satisfy the theorem just because a Hessian exists at one mode.
6. **Diagnostic failure.** Use diameter fallback or abstention as specified above. Never drop failed components, since selection changes the mixing law.
7. **Metric choice.** MMD is bounded and adaptive-friendly but weaker than TV. TV needs (29) or another envelope. $W_1$ needs moments and the KGB scale conversion.
8. **Kernel/query registration.** Fix kernels, bandwidths, queries, tolerance $\eta$, checkpoint grid, and error allocation before adaptive sampling; or union-bound over a finite registered family.
9. **Numerical Gaussian mixture.** The certificate concerns the analytic finite Gaussian mixture. If the code releases only a finite number of draws from that mixture, add a fourth sampling-error term.
10. **Generator approximation.** If the actual synthetic law is $\widetilde S_N$ rather than $S_N$, add a term such as $\operatorname{TV}(\widetilde S_N,S_N)$ by Markov-kernel contraction, and revisit iid concentration.
11. **Privacy accounting.** Additional draws that are pure post-processing of one already released DP summary do not consume more privacy. Re-accessing confidential data or rerunning a private mechanism does; the adaptive rule itself does not waive composition.
12. **Coordinate dependence.** TV is invariant to a bijective reparameterization, but Laplace construction, derivative constants, $W_1$, and an RBF-kernel MMD are coordinate dependent. Fix and report the parameterization.

## 12. Novelty audit and claims discipline

### Claims supported by the derivations

* A three-term finite-sample decomposition such as (5) is correct.
* KGB component diagnostics compose through mixtures by (4).
* Conditional on a computable bias witness and iid synthetic generation, (26) and (32) are finite-sample, high-probability, and optional-stopping valid.
* The local tilt lemma (12) turns posterior concentration plus local likelihood oscillation into a finite-$N$ deletion-bias witness.
* The shared MLE Gaussian in (18) is a direct finite-sample bridge between the common-limit idea of Condition 7 and KGB's MLE-centered theorem.
* In the Gaussian hierarchical example, the exact envelope is (34), and the resulting sufficient TV scaling is $M\gg N^{d/2}$.

### Claims that cannot honestly be made on current evidence

* **Not:** "The assumptions of the two JMLR papers imply a computable finite-sample certificate." They do not; the missing finite-$N$ bias rate is essential.
* **Not:** "The method certifies congeniality from synthetic data." Proposition 6 rules out such a generic claim.
* **Not:** "The MMD certificate certifies credible-set coverage." It controls only its registered RKHS unless supplemented by TV or smoothing/anti-concentration arguments.
* **Not:** "The adaptive $M$ rule is optimal." The summable union bound is deliberately simple and conservative.
* **Not:** "$M\gg N^{d/2}$ is necessary in every model." It is a sufficient scaling under the stated Gaussian/envelope calculation; a minimax lower bound would be separate work.
* **Not:** "All numerical KGB diagnostics are rigorous." They are rigorous only when every optimization bound is verified.
* **Not yet:** "This is the first adaptive certificate for synthetic-data posterior mixtures." The official source papers and linked repositories do not contain one, and a targeted search did not reveal the same combination, but a defensible priority claim requires a systematic literature review across multiple imputation, kernel mean confidence sequences, and sequential Monte Carlo.

### Plausible paper-level contribution

The strongest defensible contribution is not the triangle inequality by itself. It is the end-to-end protocol:

1. expose the otherwise hidden congeniality/bias budget;
2. compute per-component finite-sample Laplace diagnostics;
3. certify the synthetic deletion step by a local tilt or paired diagnostic;
4. combine the terms with a simultaneous MMD or TV confidence sequence; and
5. stop generating synthetic data exactly when the declared total tolerance is certified, otherwise abstain.

That contribution is useful even if every individual inequality is elementary, because neither source paper supplies the missing interface, finite-$M$ guarantee, or optional-stopping rule.

## 13. Recommended theorem/algorithm presentation in the manuscript

The main theorem should be Theorem 4 (bounded-kernel certificate), because its Monte Carlo guarantee is assumption-light and always finite. Present Theorem 5 as the stronger TV result under an explicit envelope. Put the KGB constants and local tilt optimization details in an appendix, while keeping the three displayed error terms and the stopping rule in the main text.

Every experiment should plot, against $M$:

* the total upper bound;
* the structural/target gap budget $\bar g_z$;
* the UCB for synthetic-data bias;
* the observed mean of the certified component bounds (plus its optional population UCB only for the TV route);
* the finite-mixture confidence radius; and
* an explicit horizontal tolerance line.

If the bound is vacuous, show that result. A research-grade certificate is valuable partly because it says when the approximation has **not** been certified.
