from cslm.experiments import (
    default_gaussian_scenarios,
    default_logistic_scenarios,
    run_gaussian_trials,
    run_logistic_trials,
    write_experiment_outputs,
)
from cslm.figures import build_all_figures


def test_figure_builder_writes_pdf_and_png_from_raw_outputs(tmp_path) -> None:
    results_directory = tmp_path / "results"
    figure_directory = tmp_path / "figures"
    gaussian_scenarios = {"nominal": default_gaussian_scenarios()["nominal"]}
    logistic_scenarios = {"nominal": default_logistic_scenarios()["nominal"]}
    gaussian = run_gaussian_trials(
        gaussian_scenarios,
        trials=1,
        max_components=64,
        tolerance=0.8,
        seed=1,
    )
    logistic = run_logistic_trials(
        logistic_scenarios,
        trials=1,
        max_components=64,
        tolerance=0.8,
        seed=2,
    )
    write_experiment_outputs(gaussian, results_directory, prefix="gaussian")
    write_experiment_outputs(logistic, results_directory, prefix="logistic")
    outputs = build_all_figures(results_directory, figure_directory)
    assert len(outputs) == 4
    for paths in outputs.values():
        assert paths["pdf"].read_bytes().startswith(b"%PDF")
        assert paths["png"].read_bytes().startswith(b"\x89PNG")
