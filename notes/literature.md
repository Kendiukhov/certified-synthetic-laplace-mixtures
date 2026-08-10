# Literature and citation audit

Checked: **2026-08-10**. The companion file `paper/references.bib` contains 68 unique records. Metadata was checked against a publisher, learned-society, official proceedings, official journal, or author/institutional record. When a final journal or proceedings version exists, it is used instead of its arXiv version.

## Bottom line

The most defensible contribution is not any one of the three ingredients in isolation. The literature already contains:

1. asymptotic consistency of posterior mixtures formed from posterior-predictive synthetic data (`raisa2025consistent`);
2. finite-sample, data-computable diagnostics for individual Laplace approximations (`kasprzak2025laplace`, with precursors `dehaene2019deterministic`, `helin2022nonasymptotic`, and `schillings2020convergence`);
3. classical and modern rules for selecting a number of imputations or bootstrap posteriors (`reiter2008selecting`, `graham2007imputations`, `vonhippel2020imputations`, `basak2025comparison`, `huggins2023modelselection`, `huggins2024parameter`); and
4. fixed-sample and anytime-valid concentration tools (`hoeffding1963probability`, `howard2020chernoff`, `howard2021confidence`, `waudbysmith2024betting`).

The open, publishable gap is an **end-to-end finite-sample certificate for a finite mixture of Laplace components generated from synthetic datasets**, with a transparent separation between what is observed, what is computably bounded, and what must be assumed about the synthesizer. The adaptive choice of the number of synthetic datasets is a consequence of that certificate. It should not be advertised as the first adaptive imputation rule.

## The error decomposition reviewers will expect

Let \(\Pi_X\) be the desired posterior given the confidential data. Let \(Z\) be a synthetic dataset drawn according to the provider's conditional synthesis law, \(\Pi_Z\) the exact downstream posterior, and \(L_Z\) its Laplace approximation. Define

\[
  \bar\Pi = \mathbb E[\Pi_Z\mid X],\qquad
  \bar\Pi_M = \frac1M\sum_{m=1}^M \Pi_{Z_m},\qquad
  \widetilde\Pi_M = \frac1M\sum_{m=1}^M L_{Z_m}.
\]

For a genuine metric \(d\), the intended decomposition is

\[
 d(\Pi_X,\widetilde\Pi_M)
 \le
 \underbrace{d(\Pi_X,\bar\Pi)}_{\text{synthetic-data bias}}
 +\underbrace{d(\bar\Pi,\bar\Pi_M)}_{\text{finite-mixture error}}
 +\underbrace{d(\bar\Pi_M,\widetilde\Pi_M)}_{\text{componentwise Laplace error}}.
\]

For an integral probability metric (IPM), the last term is at most the average of the componentwise IPM errors. The same simple averaging holds for total variation. For \(p\)-Wasserstein distance, a common-weight mixture coupling gives

\[
 W_p(\bar\Pi_M,\widetilde\Pi_M)
 \le \left\{M^{-1}\sum_{m=1}^M W_p^p(\Pi_{Z_m},L_{Z_m})\right\}^{1/p},
\]

not the arithmetic mean when \(p>1\). Kullback--Leibler divergence is not a metric and does not support the displayed triangle decomposition. A paper that casually adds KL terms will be rejected.

The first term is the conceptual bottleneck. `raisa2025consistent` is an asymptotic theorem under provider--analyst compatibility and sufficiently large synthetic datasets; it does not make finite-sample synthesis bias observable to an analyst who sees only synthetic data. A valid theorem must do one of the following:

- assume and expose a provider-supplied finite-sample bound \(B_{\rm syn}\);
- let the provider compute a confidential-data-side certificate and release only that bound under an explicit privacy analysis;
- prove a model-specific bound from public regularity constants; or
- state clearly that it certifies approximation to the *ideal synthetic posterior mixture* \(\bar\Pi\), not to \(\Pi_X\).

Calling an assumed or asymptotic synthesis term “computed” would be a substantive error.

## Reviewer-critical design constraints

### Metric choice

- A root-\(M\) finite-mixture rate is defensible for finitely many bounded functionals, bounded-kernel maximum mean discrepancy (MMD), or another bounded Donsker/IPM class under stated assumptions. `gretton2012kernel`, `sriperumbudur2012empirical`, and `tolstikhin2017minimax` support the kernel-mean route.
- General Wasserstein empirical-measure convergence is dimension- and moment-dependent; it is not uniformly \(M^{-1/2}\). `fournier2015rate`, `weed2019sharp`, `boissard2014mean`, and `bolley2007concentration` make this explicit.
- Total variation between a continuous mixing law and its discrete empirical mixing measure does not converge. Total variation can become viable only after the component kernel smooths the mixing measure and suitable domination/smoothness is proved.
- The metric certified for the outer mixture must match the componentwise quantity delivered by the Laplace diagnostic, or the paper must prove a conversion inequality with all constants exposed (`gibbs2002metrics`, `talagrand1996transportation`, `otto2000generalization`).

### Adaptive stopping

- Reusing a fixed-\(M\) confidence bound after looking repeatedly is invalid. Stop only on a time-uniform confidence sequence (`howard2021confidence`, `waudbysmith2024betting`) or on a deterministic checkpoint schedule with an explicit error-spending/union-bound allocation.
- A fixed-sample MMD concentration inequality is not automatically an anytime-valid Hilbert-space confidence sequence. A conservative, easy-to-audit construction is to evaluate only at predetermined \(M_k\) and assign failure probabilities \(\alpha_k\) with \(\sum_k\alpha_k\le\alpha\).
- Allocate the global failure probability across the synthesis bound, outer-mixture bound, and all random componentwise certificates. If the Laplace diagnostic is deterministic conditional on a component, say so and do not waste probability mass on it.
- State the maximum budget and the outcome when no stopping threshold is reached. “No certificate” is scientifically preferable to silently returning the last mixture.

### Dependence and privacy

- The outer concentration argument needs i.i.d. synthetic datasets conditional on the confidential data and provider state, or a theorem for the actual dependence structure. Shared fitted-generator randomness should be conditioned on explicitly.
- If a single differentially private fitted generator is released, arbitrarily many samples from it are post-processing and do not incur additional differential-privacy loss (`dwork2006calibrating`, `dwork2014algorithmic`). If each dataset entails fresh private fitting or queries, composition applies. The manuscript must distinguish these cases.
- The confidentiality observation in `basak2025comparison` is not itself a differential-privacy composition theorem. Do not conflate empirical disclosure risk with formal differential privacy.

### Laplace components

- A component can be multimodal, singular, boundary-constrained, or so weakly identified that a one-mode Gaussian approximation is inappropriate. The algorithm must fail loudly when the diagnostic assumptions fail or the bound is vacuous.
- The proposed average component bound should include every generated component, including bad ones; rejecting components after seeing their diagnostics changes the mixing law unless the target and selection correction are redefined.
- Report bound tightness, not only validity. A theorem with certificates always above the diameter of the parameter space has no practical value.

## Novelty threats and how to distinguish the paper

| Prior work | Why a reviewer will cite it | Required distinction |
|---|---|---|
| `raisa2025consistent` | It already proposes mixing downstream posteriors from multiple large posterior-predictive synthetic datasets and proves convergence. | Finite-sample, computable decomposition; separate synthetic sample size from number of datasets; quantify rather than merely assert convergence. |
| `kasprzak2025laplace` | It already supplies computable finite-sample Laplace error bounds, including moment control. | Lift component certificates to a random finite mixture and combine them with synthesis and outer Monte Carlo errors. |
| `dehaene2019deterministic` | Direct computable Bernstein--von Mises/Laplace precursor. | Cite as a preprint and explain why the selected JMLR bounds are usable componentwise. |
| `reiter2008selecting`, `graham2007imputations`, `vonhippel2020imputations` | These explicitly ask how many imputations are needed; von Hippel gives a two-stage rule. | Target a posterior-distribution distance with finite-sample simultaneous validity, not relative efficiency or standard-error replicability. |
| `jackson2022integrating` | It treats the number of categorical synthetic datasets as a tuning parameter in an analytic disclosure-risk--utility tradeoff. | Target conditional posterior error and optional-stopping-valid certification rather than optimizing the categorical risk--utility criterion. |
| `basak2025comparison` | It chooses sample size and number of imputations to attain desired local power in a posterior-predictive normal-mean model. | General posterior-mixture certificate, not a model-specific testing design. Its publisher metadata and scope were checked carefully below. |
| `klein2019finite` | Exact finite-sample inference from multiply imputed synthetic data already exists in linear regression. | Distribution-level approximation certificate across general regular models, while acknowledging model-specific exact methods can be stronger. |
| `huggins2023modelselection`, `huggins2024parameter` | BayesBag is also an average of posteriors over resampled datasets and studies robustness/reproducibility. | Synthetic-provider sampling rather than bootstrap resampling; certified finite mixture plus certified Laplace components. Do not claim posterior averaging is new. |
| `howard2021confidence`, `waudbysmith2024betting` | They provide the time-uniform machinery underlying an adaptive rule. | The contribution is the error-budget composition and application, not a new confidence-sequence foundation unless one is actually proved. |
| `fournier2015rate`, `weed2019sharp` | They contradict dimension-free Wasserstein Monte Carlo claims. | Use a bounded-kernel/functional metric, or state the dimensional and moment dependence honestly. |
| `katsevich2025improved` | Very recent explicit nonasymptotic total-variation Laplace bound with improved \(n\)-versus-\(d\) scaling. | Compare assumptions and constants; do not imply Kasprzak et al. is the only modern finite-sample Laplace bound. |

## Experiments necessary to survive review

1. **Oracle decomposition.** On models where high-accuracy MCMC or quadrature is possible, measure all three true terms separately and compare each with its certificate.
2. **Frequentist certificate coverage.** Repeat the full synthetic-generation-and-stopping pipeline enough times to estimate the probability that the certified upper bound contains the realized target error. Include binomial uncertainty on the estimated coverage.
3. **Adaptive versus fixed budgets.** Compare stopping cost and final error against fixed \(M\), the Reiter/von-Hippel-style rules, and an oracle smallest \(M\).
4. **Synthetic sample size versus mixture size.** Vary the observations per synthetic dataset \(n_{\rm syn}\) and the number of datasets \(M\) independently. The anchor consistency result says these solve different problems.
5. **Compatibility stress test.** Include a provider--analyst mismatch where the synthesis term remains nonzero. The method should not pretend that more mixture components remove this bias.
6. **Laplace stress test.** Include skewness, weak identification, and multimodality. Show either a useful certificate or an explicit abstention.
7. **Dimension scaling.** Plot actual and certified errors against parameter dimension, with the relevant theoretical rate and constants.
8. **Wall-clock accounting.** Report fitting, Hessian/third-derivative diagnostics, and sampling costs separately. Parallel speedups should not be confused with reduced total compute.

## Verified source map

Exact author order, title, venue, volume, issue, pages, DOI, and URL are in `paper/references.bib`. Each row below records the claim for which the source is safe to cite.

### Synthetic data, multiple imputation, and privacy

| Key | Primary record | Supported use in this paper |
|---|---|---|
| `raisa2025consistent` | [JMLR 26(74), 2025](https://www.jmlr.org/papers/v26/23-1428.html) | Posterior-mixture consistency under compatibility; failures under mismatch or insufficient synthetic sample size. |
| `rubin1993disclosure` | [Official Statistics Sweden PDF](https://www.scb.se/contentassets/ca21efb41fee47d293bbee5bf7be7fb3/discussion-statistical-disclosure-limitation2.pdf) | Early proposal of synthetic data for statistical disclosure limitation. |
| `raghunathan2003multiple` | [Official Statistics Sweden PDF](https://www.scb.se/contentassets/ca21efb41fee47d293bbee5bf7be7fb3/multiple-imputation-for-statistical-disclosure-limitation.pdf) | Multiple posterior-predictive synthesis and combining-rule foundation. |
| `reiter2002satisfying` | [Duke institutional record](https://scholars.duke.edu/publication/689860) | Fully synthetic public-use datasets and disclosure constraints. |
| `reiter2003partially` | [Statistics Canada](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/2003002/article/6785-eng.pdf) | Inference for partially synthetic microdata. |
| `reiter2005releasing` | [Wiley DOI](https://doi.org/10.1111/j.1467-985X.2004.00343.x) | Multiply imputed synthetic releases and empirical combining-rule behavior. |
| `reiter2008selecting` | [Elsevier DOI](https://doi.org/10.1016/j.spl.2007.04.020) | Explicit selection of numbers of imputations for missingness and disclosure limitation. |
| `raab2018practical` | [Journal of Privacy and Confidentiality](https://journalprivacyconfidentiality.org/index.php/jpc/article/view/407) | Large-sample synthesis and single-versus-multiple synthesis variance issues. |
| `wilde2021foundations` | [PMLR 130](https://proceedings.mlr.press/v130/wilde21a.html) | Bayesian learning and bias mechanisms under synthetic data. |
| `raisa2023noise` | [PMLR 206](https://proceedings.mlr.press/v206/raisa23a.html) | Noise-aware inference from differentially private synthetic data. |
| `ghalebikesabi2022mitigating` | [PMLR 180](https://proceedings.mlr.press/v180/ghalebikesabi22a.html) | Statistical-bias mitigation for differentially private synthesis. |
| `vanbreugel2023errors` | [PMLR 202](https://proceedings.mlr.press/v202/van-breugel23a.html) | Empirical warning that naive use/publication of synthetic data can yield invalid analyses. |
| `vanbreugel2023membership` | [PMLR 206](https://proceedings.mlr.press/v206/breugel23a.html) | Synthetic data can retain membership-inference risk through overfitting. |
| `meng1994uncongenial` | [Project Euclid DOI record](https://projecteuclid.org/euclid.ss/1177010269) | Formal origin of imputer--analyst uncongeniality as an inferential failure mode. |
| `xie2017dissecting` | [Statistica Sinica](https://www3.stat.sinica.edu.tw/statistica/j27n4/J27N41/J27N41-10.html) | Multi-phase account of uncongenial imputer and analyst models. |
| `rubin1987multiple` | [Wiley book record](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316696) | Canonical multiple-imputation framework and combining rules. |
| `raghunathan2021synthetic` | [Annual Reviews](https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-040720-031848) | Authoritative review of full/partial synthesis, inference, and privacy. |
| `liu2022model` | [Transactions on Data Privacy](https://www.tdp.cat/issues21/tdp.a428a21.pdf) | Model-based differentially private synthesis with multiple synthetic datasets. |
| `jalko2021privacy` | [Patterns DOI](https://doi.org/10.1016/j.patter.2021.100271) | Probabilistic-model-based private data sharing. |
| `savitsky2022pseudo` | [JMLR 23(55)](https://www.jmlr.org/papers/v23/21-0936.html) | Bayesian pseudo-posterior mechanism under asymptotic differential privacy. |
| `dimitrakakis2017posterior` | [JMLR 18(11)](https://www.jmlr.org/papers/v18/15-257.html) | Privacy properties of posterior sampling. |
| `dwork2006calibrating` | [Springer DOI](https://doi.org/10.1007/11681878_14) | Foundational sensitivity calibration and differential-privacy definition. |
| `dwork2014algorithmic` | [Publisher DOI](https://doi.org/10.1561/0400000042) | Differential-privacy post-processing and composition facts. |
| `abadi2016deep` | [ACM DOI](https://doi.org/10.1145/2976749.2978318) | DP-SGD and privacy accounting for learned generators when relevant. |
| `klein2019finite` | [SAGE DOI](https://doi.org/10.1177/0008068318803814) | Exact finite-sample inference for multiply imputed synthetic linear-regression data. |
| `basak2025comparison` | [SAGE publisher record](https://journals.sagepub.com/doi/abs/10.1177/00080683241282534) | Normal-mean tests/intervals; joint choice of sample size and imputation count for local power; empirical disclosure tradeoff. |
| `graham2007imputations` | [Springer DOI](https://doi.org/10.1007/s11121-007-0070-9) | Classical practical number-of-imputations guidance. |
| `vonhippel2020imputations` | [SAGE DOI](https://doi.org/10.1177/0049124117747303) | Two-stage adaptive calculation of the number of imputations. |
| `jackson2022integrating` | [Springer DOI](https://doi.org/10.1007/978-3-031-13945-1_15) | Number of categorical synthetic datasets as an a-priori risk--utility tuning parameter; not a posterior-distance certificate. |
| `huggins2023modelselection` | [IMS DOI](https://doi.org/10.1214/21-BA1301) | Bagged posterior model selection and posterior averaging over bootstrap datasets. |
| `huggins2024parameter` | [EJS DOI](https://doi.org/10.1214/24-EJS2237) | BayesBag parameter inference, reproducibility, misspecification, and a bagged-posterior BvM theorem. |
| `gelman2013bayesian` | [CRC publisher catalog](https://www.routledge.com/9781439840955) | Standard posterior, posterior predictive, and Bayesian computation background. |

### Laplace approximation, BvM theory, diagnostics, and probability metrics

| Key | Primary record | Supported use in this paper |
|---|---|---|
| `kasprzak2025laplace` | [JMLR 26(87), 2025](https://www.jmlr.org/papers/v26/24-0619.html) | Computable finite-sample Laplace error bounds controlling posterior moments under checkable conditions. |
| `tierney1986accurate` | [JASA DOI](https://doi.org/10.1080/01621459.1986.10478240) | Classical Laplace approximations for posterior moments and marginals. |
| `rue2009inla` | [Wiley DOI](https://doi.org/10.1111/j.1467-9868.2008.00700.x) | Practical importance of Laplace methods in latent Gaussian models. |
| `dehaene2019deterministic` | [arXiv 1904.02505](https://arxiv.org/abs/1904.02505) | Deterministic computable BvM/Laplace bounds; preprint-only precursor. |
| `helin2022nonasymptotic` | [Springer DOI](https://doi.org/10.1007/s00211-021-01266-9) | Nonasymptotic Laplace errors for Bayesian inverse problems. |
| `schillings2020convergence` | [Springer DOI](https://doi.org/10.1007/s00211-020-01131-1) | Laplace convergence and noise-robust Laplace-based Monte Carlo in inverse problems. |
| `lu2017gaussian` | [SIAM DOI](https://doi.org/10.1137/16M1105384) | Variational/Gaussian approximation of probability measures. |
| `katsevich2025improved` | [Oxford Academic](https://academic.oup.com/imaiai/article/doi/10.1093/imaiai/iaaf020/8209723) | Explicit nonasymptotic TV Laplace bound and improved high-dimensional BvM scaling for GLMs/multinomials. |
| `spokoiny2012parametric` | [IMS DOI](https://doi.org/10.1214/12-AOS1054) | Finite-sample parametric likelihood theory underlying nonasymptotic Gaussian approximations. |
| `panov2015semiparametric` | [IMS DOI](https://doi.org/10.1214/14-BA926) | Finite-sample semiparametric BvM theory. |
| `kleijn2012misspecification` | [EJS DOI](https://doi.org/10.1214/12-EJS675) | BvM under model misspecification and pseudo-true targets. |
| `vandervaart1998asymptotic` | [Cambridge University Press](https://www.cambridge.org/core/books/asymptotic-statistics/A3C7DAD3F7E66A1FA60E9C8FE132EE1D) | Standard asymptotic-statistics and BvM background; not a finite-sample certificate. |
| `huggins2020validated` | [PMLR 108](https://proceedings.mlr.press/v108/huggins20a.html) | Practical posterior error bounds as validation of an approximate inference method. |
| `gorham2017kernels` | [PMLR 70](https://proceedings.mlr.press/v70/gorham17a.html) | Kernelized Stein discrepancy as a computable sample-quality diagnostic. |
| `gelbrich1990formula` | [Wiley DOI](https://doi.org/10.1002/mana.19901470121) | Closed-form Gaussian lower bound/formula relevant to Wasserstein comparisons. |
| `gibbs2002metrics` | [Wiley DOI](https://doi.org/10.1111/j.1751-5823.2002.tb00178.x) | Relations and non-equivalences among probability metrics. |
| `talagrand1996transportation` | [Springer DOI](https://doi.org/10.1007/BF02249265) | Gaussian transportation-cost inequality. |
| `otto2000generalization` | [Elsevier DOI](https://doi.org/10.1006/jfan.1999.3557) | Transport/log-Sobolev conversion under curvature assumptions. |

### Finite-mixture Monte Carlo and adaptive stopping

| Key | Primary record | Supported use in this paper |
|---|---|---|
| `fournier2015rate` | [Springer DOI](https://doi.org/10.1007/s00440-014-0583-7) | Sharp nonasymptotic empirical Wasserstein rates and concentration with dimension/moment dependence. |
| `weed2019sharp` | [Bernoulli DOI](https://doi.org/10.3150/18-BEJ1065) | Sharp finite-sample/asymptotic empirical Wasserstein rates. |
| `boissard2014mean` | [Numdam/IMS](https://www.numdam.org/item/10.1214/12-AIHP517/) | Mean convergence speed of empirical measures in Wasserstein distance. |
| `bolley2007concentration` | [Springer DOI](https://doi.org/10.1007/s00440-006-0004-7) | Concentration of empirical measures on noncompact spaces. |
| `sriperumbudur2012empirical` | [EJS DOI](https://doi.org/10.1214/12-EJS722) | Empirical estimation rates for integral probability metrics. |
| `gretton2012kernel` | [JMLR 13](https://www.jmlr.org/papers/v13/gretton12a.html) | MMD estimators and bounded-kernel concentration for two-sample testing. |
| `tolstikhin2017minimax` | [JMLR 18(86)](https://www.jmlr.org/papers/v18/17-032.html) | Root-sample-size minimax estimation of kernel mean embeddings in RKHS norm. |
| `hoeffding1963probability` | [JASA DOI](https://doi.org/10.1080/01621459.1963.10500830) | Fixed-sample concentration for bounded scalar functionals. |
| `wilson1927probable` | [JASA DOI](https://doi.org/10.1080/01621459.1927.10502953) | Original score-interval construction used to report Monte Carlo uncertainty in empirical coverage. |
| `howard2021confidence` | [IMS DOI](https://doi.org/10.1214/20-AOS1991) | Nonparametric, nonasymptotic confidence sequences valid uniformly over time. |
| `howard2020chernoff` | [Probability Surveys DOI](https://doi.org/10.1214/18-PS321) | Supermartingale construction of time-uniform Chernoff bounds. |
| `waudbysmith2024betting` | [Oxford DOI](https://doi.org/10.1093/jrsssb/qkad009) | Betting confidence sequences for bounded means. |
| `darling1967confidence` | [PNAS DOI](https://doi.org/10.1073/pnas.58.1.66) | Classical confidence-sequence foundation. |
| `chow1965fixedwidth` | [IMS DOI](https://doi.org/10.1214/aoms/1177700156) | Fixed-width sequential confidence intervals for a mean. |
| `glynn1992stopping` | [IMS DOI](https://doi.org/10.1214/aoap/1177005777) | Validity conditions for sequential stopping rules in simulation. |
| `jones2006fixedwidth` | [JASA DOI](https://doi.org/10.1198/016214506000000492) | Fixed-width output analysis for dependent MCMC; useful comparator, not an i.i.d. synthetic-mixture theorem. |
| `johari2022always` | [INFORMS DOI](https://doi.org/10.1287/opre.2021.2135) | Optional-stopping-safe continuous monitoring in applied inference. |
| `robbins1970lil` | [IMS DOI](https://doi.org/10.1214/aoms/1177696786) | Law-of-the-iterated-logarithm basis for sequential boundaries. |

## Metadata, duplicate, and status audit

- **Final-version deduplication.** The arXiv versions of `raisa2025consistent`, `kasprzak2025laplace`, `katsevich2025improved`, `helin2022nonasymptotic`, `schillings2020convergence`, and all PMLR papers are omitted. Cite the final records in the BibTeX file.
- **BayesBag.** The 2020 manuscript *Robust Inference and Model Criticism Using Bagged Posteriors* (arXiv:1912.07104) is marked by the authors as superseded by their 2023 model-selection and 2024 parameter-inference articles. The final two are included; the superseded preprint is not a separate bibliography entry.
- **Liu title.** The final Transactions on Data Privacy title is *Model-Based Differentially Private Data Synthesis and Statistical Inference in Multiple Synthetic Datasets*. Do not use the older arXiv title.
- **Raab publication date.** The journal's “How to Cite” block gives 2018, volume 7(3), pages 67--97, although the issue is labelled 2016. The BibTeX follows the publisher-supplied citation.
- **Basak pagination.** The SAGE abstract/citation page gives volume 77(1), pages 23--56, 2025. One rendered PDF header is inconsistent (21--54), while another header in the same PDF and the publisher citation say 23--56. The BibTeX follows the publisher citation. The paper was first posted online 2024-12-26 and assigned to the May 2025 issue.
- **Katsevich recency.** Oxford Academic gives volume 14(3), September 2025, article iaaf020, DOI `10.1093/imaiai/iaaf020`, published online 2025-07-21. This is a final journal article, not merely an arXiv preprint.
- **Schillings pagination.** Springer gives 915--971. Some secondary bibliographies start at 917; use the publisher record.
- **Otto--Villani DOI.** The publisher DOI is `10.1006/jfan.1999.3557`; do not silently “correct” the year embedded in the DOI to 2000.
- **Dehaene status.** `dehaene2019deterministic` is a preprint. Label it as such in prose.
- **Older JOS records.** Several Journal of Official Statistics articles lack DOIs. Official Statistics Sweden PDFs or author-institutional records are used instead.
- **Retraction/correction check.** No checked primary page displayed a retraction or correction notice as of 2026-08-10. This is a publisher-page audit, not a claim that every source was independently screened in all retraction databases.

## A defensible core citation set

At minimum, the manuscript should actually cite (not merely list) the two anchors plus the following 33 records where relevant:

`rubin1993disclosure`, `raghunathan2003multiple`, `reiter2003partially`, `reiter2005releasing`, `reiter2008selecting`, `wilde2021foundations`, `raisa2023noise`, `meng1994uncongenial`, `xie2017dissecting`, `rubin1987multiple`, `raghunathan2021synthetic`, `basak2025comparison`, `vonhippel2020imputations`, `huggins2024parameter`, `tierney1986accurate`, `dehaene2019deterministic`, `helin2022nonasymptotic`, `schillings2020convergence`, `katsevich2025improved`, `kleijn2012misspecification`, `vandervaart1998asymptotic`, `gibbs2002metrics`, `fournier2015rate`, `weed2019sharp`, `sriperumbudur2012empirical`, `gretton2012kernel`, `tolstikhin2017minimax`, `hoeffding1963probability`, `howard2021confidence`, `howard2020chernoff`, `waudbysmith2024betting`, `glynn1992stopping`, and `dwork2014algorithmic`.

That set gives 35 sources including the anchors and covers historical provenance, the exact novelty boundary, metric/concentration facts, optional stopping, incompatibility, privacy, and recent competing work.
