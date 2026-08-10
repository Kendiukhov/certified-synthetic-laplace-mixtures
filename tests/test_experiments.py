import csv
import json

import pytest

from cslm.experiments import (
    default_gaussian_scenarios,
    default_logistic_scenarios,
    run_gaussian_trials,
    run_logistic_trials,
    wilson_interval,
    write_experiment_outputs,
)


def test_gaussian_experiment_is_seed_deterministic() -> None:
    scenarios = {"nominal": default_gaussian_scenarios()["nominal"]}
    first = run_gaussian_trials(
        scenarios, trials=3, max_components=100, tolerance=0.5, seed=91
    )
    second = run_gaussian_trials(
        scenarios, trials=3, max_components=100, tolerance=0.5, seed=91
    )
    for left, right in zip(first.trials, second.trials, strict=True):
        assert left == right
    convergence = first.reference_metrics["nominal"][
        "gauss_hermite_expectation_convergence"
    ]
    assert convergence["checked_component_count"] > 0
    assert convergence["comparison_reference_order"] == 2 * convergence[
        "default_reference_order"
    ]
    assert convergence["comparison_component_order"] == 2 * convergence[
        "default_component_order"
    ]


def test_logistic_smoke_run_and_raw_outputs(tmp_path) -> None:
    scenarios = {"nominal": default_logistic_scenarios()["nominal"]}
    result = run_logistic_trials(
        scenarios,
        trials=2,
        max_components=80,
        tolerance=0.6,
        seed=8,
    )
    assert len(result.trials) == 2
    assert all(record["covered"] for record in result.trials)
    paths = write_experiment_outputs(result, tmp_path, prefix="logistic_test")
    assert b"\r\n" not in paths["trials_csv"].read_bytes()
    assert b"\r\n" not in paths["trajectories_csv"].read_bytes()
    with paths["trials_csv"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with paths["summary_json"].open() as handle:
        summary = json.load(handle)
    assert len(rows) == 2
    assert summary["experiment"] == "logistic"
    assert summary["scenarios"]["nominal"]["trial_count"] == 2
    assert "coverage_wilson_95" in summary["scenarios"]["nominal"]
    reference_metrics = summary["reference_metrics"]["nominal"]
    failure_masses = reference_metrics["predictive_kgb_failure_state_masses"]
    assert set(failure_masses) == {
        "all_failures_no_finite_mle",
        "all_successes_no_finite_mle",
        "map_solve_failed",
        "no_valid_radius_pair",
    }
    assert sum(failure_masses.values()) + reference_metrics[
        "predictive_kgb_applied_probability"
    ] == pytest.approx(1.0)
    quadrature = reference_metrics[
        "gauss_hermite_laplace_expectation_convergence"
    ]
    assert quadrature["comparison_order"] == 2 * quadrature["default_order"]
    assert quadrature["maximum_absolute_delta"] >= 0.0


def test_logistic_defaults_include_informative_prior_without_reseeding_old_cases(
) -> None:
    scenarios = default_logistic_scenarios()

    assert list(scenarios) == [
        "nominal",
        "too_small_synthetic_n",
        "incompatible_generator",
        "weak_curvature",
        "informative_prior",
    ]
    informative = scenarios["informative_prior"]
    assert informative.observed_sample_size == 30
    assert informative.observed_successes == 20
    assert informative.synthetic_sample_size == 40
    assert informative.prior_sd == 0.5


def test_informative_prior_provider_rule_reaches_declared_tolerance() -> None:
    scenarios = {
        "informative_prior": default_logistic_scenarios()["informative_prior"]
    }
    result = run_logistic_trials(
        scenarios,
        trials=1,
        max_components=5_000,
        tolerance=0.2,
        alpha=0.05,
        seed=17,
    )

    [record] = result.trials
    assert record["provider_stopped"]
    assert record["provider_certificate"] <= 0.2


def test_gaussian_distribution_run_records_repeated_mmd_coverage() -> None:
    scenarios = {"nominal": default_gaussian_scenarios()["nominal"]}
    result = run_gaussian_trials(
        scenarios,
        trials=3,
        max_components=64,
        tolerance=0.5,
        seed=19,
        compute_distribution_metrics=True,
    )
    assert all(record["mmd_covered"] for record in result.trials)
    assert all(record["mmd_audit_sample_count"] == 64 for record in result.trials)
    assert all(record["tv_covered_grid"] for record in result.trials)
    assert all(record["tv_audit_sample_count"] == 64 for record in result.trials)


def test_wilson_interval_has_nontrivial_lower_endpoint_at_full_coverage() -> None:
    lower, upper = wilson_interval(200, 200)
    assert lower == pytest.approx(0.9811546736, rel=1e-8)
    assert upper == pytest.approx(1.0)
