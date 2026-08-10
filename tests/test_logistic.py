import numpy as np
import pytest

from cslm.logistic import (
    LogisticExperimentConfig,
    build_logistic_reference,
    logistic_component_diagnostic,
    logistic_distribution_metrics,
    logistic_laplace_expectation_convergence_metrics,
)


def test_predictive_count_weights_are_a_probability_distribution() -> None:
    reference = build_logistic_reference(
        LogisticExperimentConfig(
            observed_sample_size=20,
            observed_successes=13,
            synthetic_sample_size=12,
            prior_sd=2.0,
        )
    )
    assert np.all(reference.predictive_count_weights > 0.0)
    assert np.sum(reference.predictive_count_weights) == pytest.approx(1.0, abs=1e-11)
    assert len(reference.component_summaries) == 13
    assert max(
        summary.normalizer_quadrature_error
        for summary in (reference.target, *reference.component_summaries)
    ) < 1e-9
    assert max(
        summary.observable_quadrature_error
        for summary in (reference.target, *reference.component_summaries)
    ) < 1e-9
    augmented_values = np.asarray(
        [summary.exact_observable for summary in reference.augmented_summaries]
    )
    downstream_values = np.asarray(
        [summary.exact_observable for summary in reference.component_summaries]
    )
    assert np.dot(reference.predictive_count_weights, augmented_values) == pytest.approx(
        reference.target.exact_observable, abs=2e-10
    )
    assert np.dot(
        reference.predictive_count_weights, augmented_values - downstream_values
    ) == pytest.approx(
        reference.target.exact_observable - reference.ideal_exact_observable,
        abs=2e-10,
    )


def test_symmetric_posterior_has_half_predictive_probability() -> None:
    reference = build_logistic_reference(
        LogisticExperimentConfig(
            observed_sample_size=10,
            observed_successes=5,
            synthetic_sample_size=8,
            prior_mean=0.0,
        )
    )
    assert reference.target.exact_observable == pytest.approx(0.5, abs=1e-10)
    assert reference.ideal_exact_observable == pytest.approx(0.5, abs=1e-10)


def test_component_diagnostic_dominates_actual_sigmoid_error() -> None:
    config = LogisticExperimentConfig(
        observed_sample_size=24,
        observed_successes=15,
        synthetic_sample_size=18,
        prior_sd=2.0,
    )
    reference = build_logistic_reference(config)
    for component in reference.component_summaries:
        assert component.observable_diagnostic + 1e-10 >= abs(
            component.exact_observable - component.laplace_observable
        )
        assert component.observable_diagnostic == min(
            component.transport_observable_diagnostic,
            component.kgb_total_variation_diagnostic,
        )


def test_standard_component_records_verified_kgb_diagnostic() -> None:
    reference = build_logistic_reference(
        LogisticExperimentConfig(
            observed_sample_size=30,
            observed_successes=20,
            synthetic_sample_size=40,
            prior_sd=1.0,
        )
    )
    central = reference.component_summaries[20]
    assert central.kgb_theorem17_applied
    assert central.kgb_total_variation_diagnostic < 1.0
    assert central.kgb_failure_reasons == ()
    assert central.kgb_mode_error < 1e-10
    assert central.kgb_variance_error < 1e-10
    assert central.observable_diagnostic == pytest.approx(
        central.kgb_total_variation_diagnostic
    )
    assert (
        central.kgb_total_variation_diagnostic
        < central.transport_observable_diagnostic
    )
    assert reference.predictive_kgb_applied_probability > 0.99
    assert reference.predictive_kgb_nontrivial_probability > 0.70


def test_kgb_failure_is_explicit_and_transport_remains_available() -> None:
    reference = build_logistic_reference(
        LogisticExperimentConfig(
            observed_sample_size=10,
            observed_successes=5,
            synthetic_sample_size=4,
            prior_sd=1.0,
        )
    )
    all_failures = reference.component_summaries[0]
    assert not all_failures.kgb_theorem17_applied
    assert all_failures.kgb_total_variation_diagnostic == 1.0
    assert all_failures.kgb_failure_reasons == ("all_failures_no_finite_mle",)
    assert all_failures.observable_diagnostic == pytest.approx(
        all_failures.transport_observable_diagnostic
    )


def test_unshifted_augmented_components_use_kgb_but_shifted_ones_do_not() -> None:
    unshifted = build_logistic_reference(
        LogisticExperimentConfig(20, 13, 20, prior_sd=0.75)
    )
    shifted = build_logistic_reference(
        LogisticExperimentConfig(
            20, 13, 20, prior_sd=0.75, generator_logit_shift=0.5
        )
    )
    assert any(
        summary.kgb_theorem17_applied for summary in unshifted.augmented_summaries
    )
    assert all(
        not summary.kgb_theorem17_applied for summary in shifted.augmented_summaries
    )


def test_weak_curvature_laplace_expectations_report_node_doubling_delta() -> None:
    reference = build_logistic_reference(
        LogisticExperimentConfig(6, 3, 6, prior_sd=10.0)
    )
    metrics = logistic_laplace_expectation_convergence_metrics(reference)

    assert metrics["default_order"] == 64
    assert metrics["comparison_order"] == 128
    assert metrics["maximum_absolute_delta"] == max(
        metrics["target_absolute_delta"],
        metrics["maximum_component_absolute_delta"],
        metrics["maximum_augmented_component_absolute_delta"],
    )
    assert 1e-7 < metrics["maximum_absolute_delta"] < 1e-4


def test_weak_prior_curvature_makes_diagnostic_less_informative() -> None:
    regular = logistic_component_diagnostic(
        sample_size=10,
        successes=5,
        prior_mean=0.0,
        prior_sd=1.0,
    )
    weak = logistic_component_diagnostic(
        sample_size=10,
        successes=5,
        prior_mean=0.0,
        prior_sd=10.0,
    )
    assert weak.wasserstein_1_bound > 20.0 * regular.wasserstein_1_bound
    assert weak.observable_bound >= regular.observable_bound


def test_shifted_generator_exposes_nonvanishing_incompatibility_bias() -> None:
    compatible = build_logistic_reference(
        LogisticExperimentConfig(30, 20, 80, generator_logit_shift=0.0)
    )
    incompatible = build_logistic_reference(
        LogisticExperimentConfig(30, 20, 80, generator_logit_shift=1.0)
    )
    assert incompatible.synthetic_observable_bias > compatible.synthetic_observable_bias
    assert incompatible.synthetic_observable_bias > 0.05


def test_distribution_grid_reports_negligible_truncation_error() -> None:
    config = LogisticExperimentConfig(20, 13, 12, prior_sd=1.0)
    metrics = logistic_distribution_metrics(config, grid_size=1025)
    assert metrics["maximum_exact_grid_mass_error"] < 1e-8
    assert metrics["maximum_laplace_grid_mass_error"] < 1e-8
