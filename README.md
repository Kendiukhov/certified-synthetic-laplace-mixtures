# Finite-sample certification for synthetic-data Laplace mixtures

This repository accompanies Ihor Kendiukhov's manuscript *When Are Enough
Synthetic Datasets Enough? Finite-Sample Certification for Laplace Posterior
Mixtures*. It studies a common downstream Bayesian workflow: generate several
posterior-predictive synthetic datasets, fit the downstream model to each
dataset, approximate each posterior by a Laplace Gaussian, and mix the
Gaussians.

The code reports three errors separately:

1. **synthetic-data bias** between the target posterior and the infinite
   mixture of exact synthetic-data posteriors;
2. **finite-mixture error** from using only finitely many synthetic datasets;
3. **component Laplace error** from replacing every exact component posterior
   by a Gaussian.

Only the second term is guaranteed to shrink merely by generating more
datasets. The adaptive rule therefore stops at the first sample count whose
time-uniform certificate meets a requested tolerance, or explicitly reports
that the requested tolerance was not reached.

## What is and is not certified

The main implementation certifies expectations of a declared bounded
posterior observable. The theory also gives a distribution-level certificate
in bounded-kernel maximum mean discrepancy. Per-component total-variation or
1-Wasserstein bounds, including the computable Laplace diagnostics of
Kasprzak, Giordano, and Broderick (JMLR, 2025), translate directly into these
guarantees. The repository implements a fail-closed specialization of their
Theorem 17 for scalar binomial-logistic components with a Normal prior. Every
radius pair is checked against the theorem assumptions using analytic
constants; an ineligible component returns the TV diameter and a named
failure.

A nontrivial finite-sample synthetic-bias term cannot be inferred from the
synthetic releases alone. It must be supplied by a quantitative modeling
assumption or audited by the provider using the augmented posterior. Releasing
the audit incurs no additional differential-privacy loss only when it is
post-processing of the same already-private state used for synthesis; an audit
that touches raw confidential data requires separate privacy accounting.

## Reproduce

Python 3.11 or newer is required by the pinned environment.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
pytest
python scripts/run_all_experiments.py
python scripts/build_figures.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The full experiment command runs 1,000 fixed-seed replications per scenario
and writes tidy CSV/JSON results plus the exact logical command, source commit
and pre-run dirty state, platform/BLAS metadata, package versions, lockfile
hash, and output SHA-256 hashes in `artifacts/results/run_manifest.json`. For a
smaller check, pass `--trials 10`; all command-line options are listed by
`python scripts/run_all_experiments.py --help`.

## Repository layout

- `src/cslm/`: certificate, adaptive rule, analytic Gaussian model,
  quadrature-checked logistic model, and the scalar KGB diagnostic.
- `tests/`: mathematical identities, numerical convergence, and API
  regression tests.
- `scripts/`: deterministic experiment and figure builders.
- `artifacts/`: curated raw experiment outputs and run manifest.
- `paper/`: research LaTeX manuscript, verified bibliography, tables, and
  vector figures.
- `submission/springer_machine_learning/`: identified Springer *Machine
  Learning* manuscript, mandatory contribution sheet, cover letter, flat source
  archive, and author-confirmation checklist.
- `notes/literature.md`: primary-source audit used to verify every cited
  reference.
- `output/pdf/`: final manuscript after rendered-page inspection.
- `notes/`: derivations, literature map, claims, and adversarial review log.

## License

The code is released under the MIT License. Correspondence about the research
may be addressed to Ihor Kendiukhov at `kenduhov.ig@gmail.com`.
