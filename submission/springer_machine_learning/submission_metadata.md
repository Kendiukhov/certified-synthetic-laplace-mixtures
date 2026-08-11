# Submission metadata

**Journal:** *Machine Learning* (Springer Nature)

**Article type:** Original Paper
**Title:** When Are Enough Synthetic Datasets Enough? Finite-Sample
Certification for Laplace Posterior Mixtures

**Author and corresponding author:** Ihor Kendiukhov

**Email:** kenduhov.ig@gmail.com
**Affiliation:** Institute of Medical Genetics and Applied Genomics,
University of Tübingen, Tübingen, Germany

**Keywords:** Synthetic data; Bayesian inference; Laplace approximation;
finite-sample certification; adaptive stopping; posterior mixtures

## Abstract (214 words)

Generating another synthetic dataset reduces sampling noise, but it cannot
repair a biased synthesis model or an inaccurate posterior approximation.
We make this distinction operational by certifying a finite mixture of Gaussian
Laplace approximations. For a predeclared bounded posterior quantity, the
certificate adds three interpretable terms: synthesis bias, finite-mixture
error, and average certified component-approximation bound. A simultaneous concentration
bound controls every registered checkpoint, thereby validating the first
checkpoint that meets a chosen tolerance. We give an analogous result for
bounded-kernel maximum mean discrepancy, a distance between distributions,
and a stronger but dimension-sensitive Gaussian total-variation bound.

The method deliberately refuses to infer synthesis bias from synthetic
releases: that term must be supplied externally or bounded through a paired
provider audit that allows for mismatch between the provider's and
analyst's posterior targets. Component checks also fail safely when their
assumptions cannot be verified. Across 8,000 trials in eight controlled
Gaussian and scalar logistic scenarios, both certification routes covered
every realized query error; each scenario's 1,000/1,000 successes correspond to a
two-sided 95% confidence interval of [0.9962, 1]. The external-bias rule
stopped in well-behaved benchmarks, whereas incompatible synthesis and weak
curvature caused non-certification. These experiments validate the
finite-sample mechanism, not arbitrary production synthesis; validity still
requires independent synthetic draws and verified component bounds.

## Repository

<https://github.com/Kendiukhov/certified-synthetic-laplace-mixtures>

## Portal-ready declarations

**Funding:** No funding was received for this work.

**Competing interests:** The author has no relevant financial or non-financial
interests to disclose.

**Ethics approval:** Not applicable. This computational study used only
simulated data and involved no human participants, human tissue, animals, or
clinical records.

**Consent to participate:** Not applicable.

**Consent for publication:** Not applicable.

**Author contributions:** Ihor Kendiukhov---conceptualization, methodology,
software, validation, formal analysis, investigation, data curation,
visualization, writing--original draft, and writing--review and editing.

**Previous publication and concurrent submission:** No part of this work has
appeared in a peer-reviewed journal or conference proceedings, and the
manuscript is not under consideration elsewhere. The public pre-submission
manuscript, code, and result artifacts are disclosed through the repository
above.

**Acknowledgements:** None.

**Use of generative artificial intelligence:** OpenAI Codex assisted with
literature retrieval and metadata checks, mathematical derivations, software
development, experiment execution and analysis, figure generation, and
drafting and editing the manuscript. The author reviewed, validated, and
revised all mathematical claims, source metadata, code, numerical results,
figures, and text, and accepts full responsibility for the article.
