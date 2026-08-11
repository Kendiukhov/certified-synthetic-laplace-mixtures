# Springer *Machine Learning* submission checklist

Checked against the official journal instructions and Springer Nature LaTeX
support pages on 10 August 2026.

## Author confirmations

Confirmed by Ihor Kendiukhov on 11 August 2026:

- [x] no funding or grant support;
- [x] no relevant financial or non-financial competing interests;
- [x] no previous peer-reviewed journal or conference publication and no
  concurrent submission; the public pre-submission manuscript and repository
  are disclosed;
- [x] review and validation of the AI-assisted theory, citations, code,
  experiments, figures, and prose, plus acceptance of full responsibility;
- [x] institutional authority to submit;
- [x] no human, animal, clinical, patient, or third-party confidential data;
- [x] the stated author-contribution roles;
- [x] no acknowledgements.

The supplied author name, email, and affiliation are already incorporated.
An ORCID may be added if desired, but it is optional and does not block
submission.

## Required files

- [x] `manuscript.tex`: identified, single-file Springer Nature source.
- [x] `manuscript.pdf`: compiled review PDF.
- [x] `MLJ_contribution_information_sheet.pdf`: mandatory 1–2 page sheet.
- [x] `cover_letter.pdf`: one-page letter.
- [x] `springer_source_package.zip`: flat editable source package.
- [x] Four vector figures, named `Fig1.pdf` through `Fig4.pdf`.
- [x] `references.bib`, `sn-jnl.cls`, and `sn-apacite.bst`.

## Manuscript checks

- [x] Abstract is 150–250 words and has no citations or undefined
  abbreviations.
- [x] Six keywords are supplied.
- [x] Author name, affiliation, corresponding email, and PDF metadata are
  identified.
- [x] Author–year APA bibliography style is used.
- [x] Statements and Declarations precede the references.
- [x] Data and code availability link to the public repository.
- [x] The generative-AI disclosure describes substantive use, not merely
  copyediting.
- [x] Heading depth is at most three levels.
- [x] Figures use hatching, markers, or line styles in addition to color.
- [x] The upload source is flat: no `\input`, no subfolders, no absolute paths.
- [x] The source archive contains no LaTeX build products.
- [ ] Replace the mutable GitHub data link with a versioned release or Zenodo
  DOI if one is created before submission.
- [ ] Enter the same funding and conflict statements in the submission portal.

## Build and verify

From the repository root:

```bash
python scripts/build_springer_submission.py
cd submission/springer_machine_learning
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error MLJ_contribution_information_sheet.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error cover_letter.tex
```

For a clean upload-compiler check, extract `springer_source_package.zip` into
an empty directory and compile `manuscript.tex` there. Upload the source ZIP,
the compiled manuscript PDF, the contribution sheet PDF, and the cover letter
PDF as distinct items in the submission system.

## Official instructions

- Journal instructions: <https://link.springer.com/journal/10994/submission-guidelines>
- Journal homepage: <https://link.springer.com/journal/10994>
- Springer Nature LaTeX support: <https://www.springernature.com/gp/authors/campaigns/latex-author-support>
