import importlib.util
from pathlib import Path
import re


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "build_springer_submission.py"
)
SPEC = importlib.util.spec_from_file_location("build_springer_submission", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def test_section_transform_flattens_assets_and_heading_depth() -> None:
    method = SCRIPT._transform_section(
        "method.tex",
        "\\paragraph{Audit.}\n"
        "\\includegraphics{figures/certificate_trajectories.pdf}\n",
    )
    related = SCRIPT._transform_section(
        "related_work.tex",
        "\\paragraph{Synthetic data.}\n",
    )

    assert "\\subsubsection{Audit.}" in method
    assert "\\subsection{Synthetic data.}" in related
    assert "{Fig1.pdf}" in method
    assert "figures/" not in method


def test_generated_manuscript_satisfies_machine_learning_front_matter() -> None:
    manuscript = SCRIPT._assemble_manuscript(
        {name: f"% {name}\n" for name in SCRIPT.SECTION_ORDER}
    )

    assert "\\documentclass[pdflatex,sn-apa]{sn-jnl}" in manuscript
    assert "\\fnm{Ihor} \\sur{Kendiukhov}" in manuscript
    assert "kenduhov.ig@gmail.com" in manuscript
    assert "\\keywords{" in manuscript
    assert "\\section*{Statements and Declarations}" in manuscript
    assert "\\input{" not in manuscript
    assert 150 <= SCRIPT._abstract_word_count(manuscript) <= 250


def test_final_submission_contains_no_provisional_author_markers() -> None:
    manuscript = SCRIPT._assemble_manuscript(
        {name: f"% {name}\n" for name in SCRIPT.SECTION_ORDER}
    )
    support_files = (
        "MLJ_contribution_information_sheet.tex",
        "cover_letter.tex",
        "SUBMISSION_CHECKLIST.md",
        "submission_metadata.md",
    )
    submission_directory = (
        SCRIPT.REPOSITORY_ROOT / "submission" / "springer_machine_learning"
    )

    texts = [manuscript]
    texts.extend(
        (submission_directory / filename).read_text(encoding="utf-8")
        for filename in support_files
    )
    for text in texts:
        assert "Author confirmation required" not in text
        assert "Provisional" not in text

    assert "No funding was received for this work." in manuscript
    assert "no relevant financial or non-financial interests" in manuscript
    assert re.search(
        r"accepts full\s+responsibility for the content of the article",
        manuscript,
    )
    cover_letter = (submission_directory / "cover_letter.tex").read_text(
        encoding="utf-8"
    )
    assert "No funding was received for this work" in cover_letter
    assert "no specific funding" not in cover_letter


def test_upload_manifest_is_flat_and_excludes_build_products() -> None:
    assert all("/" not in name for name in SCRIPT.SOURCE_PACKAGE_FILES)
    assert "manuscript.tex" in SCRIPT.SOURCE_PACKAGE_FILES
    assert "manuscript.pdf" not in SCRIPT.SOURCE_PACKAGE_FILES
    assert not any(name.endswith((".aux", ".log", ".out")) for name in SCRIPT.SOURCE_PACKAGE_FILES)


def test_builder_populates_an_empty_output_directory(tmp_path: Path) -> None:
    manuscript, archive = SCRIPT.build_submission(tmp_path)

    assert manuscript.is_file()
    assert archive.is_file()
    assert all((tmp_path / filename).is_file() for filename in SCRIPT.SOURCE_PACKAGE_FILES)


def test_submission_bibliography_deduplicates_doi_urls() -> None:
    source = """@article{example,
  doi = {10.1000/example_1},
  url = {https://doi.org/10.1000/example_1}
}
"""

    prepared = SCRIPT._prepare_references(source)

    assert "doi = {10.1000/example_1}" in prepared
    assert "url = {https://doi.org/10.1000/example_1}" not in prepared


def test_every_generated_figure_and_table_has_a_prose_citation() -> None:
    paper_directory = SCRIPT.REPOSITORY_ROOT / "paper" / "sections"
    sections = {
        name: SCRIPT._transform_section(
            name, (paper_directory / name).read_text(encoding="utf-8")
        )
        for name in SCRIPT.SECTION_ORDER
    }
    manuscript = SCRIPT._assemble_manuscript(sections)

    float_labels = re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", manuscript)
    for label in float_labels:
        citation = re.compile(rf"\\[Cc]ref\{{[^}}]*\b{re.escape(label)}\b[^}}]*\}}")
        assert citation.search(manuscript), f"uncited float: {label}"

    assert r"\renewcommand{\thetable}{\arabic{table}}" in manuscript
    assert r"\setcounter{table}{3}" in manuscript
