import numpy as np
import pytest
import warnings

from cslm.gaussian import (
    GaussianExperimentConfig,
    build_gaussian_reference,
    gaussian_expectation_convergence_metrics,
    normal_total_variation,
    normal_wasserstein_1,
    sample_gaussian_components,
)
from cslm.mmd import gaussian_location_tv_mixture_radius


def test_conjugate_target_and_ideal_mixture_are_analytic() -> None:
    config = GaussianExperimentConfig(
        observed_sample_size=20,
        observed_sample_mean=0.7,
        synthetic_sample_size=20,
        prior_mean=0.0,
        prior_sd=2.0,
        observation_sd=1.0,
    )
    reference = build_gaussian_reference(config)
    expected_target_variance = 1.0 / (1.0 / 4.0 + 20.0)
    expected_target_mean = expected_target_variance * 20.0 * 0.7
    assert reference.target.variance == pytest.approx(expected_target_variance)
    assert reference.target.mean == pytest.approx(expected_target_mean)
    assert reference.component_variance > 0.0
    assert reference.ideal.variance > reference.component_variance
    assert reference.component_observable_bound == 0.0


def test_sampled_component_mean_distribution_matches_reference() -> None:
    config = GaussianExperimentConfig(
        observed_sample_size=30,
        observed_sample_mean=-0.3,
        synthetic_sample_size=12,
    )
    reference = build_gaussian_reference(config)
    draws = sample_gaussian_components(config, 100_000, np.random.default_rng(17))
    assert np.mean(draws.component_means) == pytest.approx(
        reference.component_mean_distribution.mean, abs=0.01
    )
    assert np.var(draws.component_means) == pytest.approx(
        reference.component_mean_distribution.variance, rel=0.03
    )
    assert np.array_equal(draws.exact_observable_values, draws.laplace_observable_values)
    assert np.mean(draws.augmented_exact_observable_values) == pytest.approx(
        reference.target_observable, abs=0.002
    )


def test_gauss_hermite_expectations_are_stable_when_node_counts_double() -> None:
    config = GaussianExperimentConfig(
        observed_sample_size=30,
        observed_sample_mean=-0.3,
        synthetic_sample_size=12,
    )
    draws = sample_gaussian_components(config, 200, np.random.default_rng(17))
    metrics = gaussian_expectation_convergence_metrics(
        config,
        draws.component_means,
        draws.augmented_component_means,
    )

    assert metrics["default_reference_order"] == 64
    assert metrics["comparison_reference_order"] == 128
    assert metrics["default_component_order"] == 24
    assert metrics["comparison_component_order"] == 48
    assert metrics["checked_component_count"] == 200
    assert metrics["maximum_absolute_delta"] < 1e-12


def test_small_synthetic_sample_and_incompatibility_have_visible_bias() -> None:
    small = build_gaussian_reference(
        GaussianExperimentConfig(
            observed_sample_size=40,
            observed_sample_mean=0.8,
            synthetic_sample_size=3,
        )
    )
    large = build_gaussian_reference(
        GaussianExperimentConfig(
            observed_sample_size=40,
            observed_sample_mean=0.8,
            synthetic_sample_size=300,
        )
    )
    incompatible = build_gaussian_reference(
        GaussianExperimentConfig(
            observed_sample_size=40,
            observed_sample_mean=0.8,
            synthetic_sample_size=300,
            generator_location_shift=0.6,
        )
    )
    assert small.synthetic_observable_bias > large.synthetic_observable_bias
    assert incompatible.synthetic_observable_bias > 10.0 * large.synthetic_observable_bias
    assert incompatible.synthetic_wasserstein_1 > 0.4


def test_normal_wasserstein_is_symmetric_and_zero_on_the_diagonal() -> None:
    assert normal_wasserstein_1(1.0, 0.4, 1.0, 0.4) == pytest.approx(0.0)
    forward = normal_wasserstein_1(-0.5, 0.4, 1.2, 2.1)
    backward = normal_wasserstein_1(1.2, 2.1, -0.5, 0.4)
    assert forward == pytest.approx(backward)


def test_equal_variance_normal_total_variation_matches_closed_form() -> None:
    expected = 2.0 * 0.6914624612740131 - 1.0  # 2 Phi(0.5) - 1.
    assert normal_total_variation(0.0, 1.0, 1.0, 1.0) == pytest.approx(expected)
    assert normal_total_variation(0.0, 1.0, 0.0, 1.0) == pytest.approx(0.0)


def test_normal_distances_handle_nearly_identical_parameters() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        distance = normal_total_variation(
            0.0, 1.0, 0.0, np.nextafter(1.0, 2.0)
        )
    assert np.isfinite(distance)
    assert 0.0 <= distance <= 1.0
    with pytest.raises(ValueError):
        normal_wasserstein_1(np.nan, 1.0, 0.0, 1.0)


def test_gaussian_tv_radius_uses_l2_envelope_and_detects_narrow_components() -> None:
    sample_count = 400
    alpha = 0.05
    component_variance = 0.25
    mean_variance = 0.5
    envelope = (2.0 * (mean_variance + component_variance / 2.0) / component_variance) ** 0.25
    expected = envelope / (2.0 * np.sqrt(sample_count)) + np.sqrt(
        np.log(1.0 / alpha) / (2.0 * sample_count)
    )
    assert gaussian_location_tv_mixture_radius(
        sample_count,
        component_variance=component_variance,
        mean_variance=mean_variance,
        alpha=alpha,
        adaptive=False,
    ) == pytest.approx(expected)
    narrow = gaussian_location_tv_mixture_radius(
        sample_count,
        component_variance=0.01,
        mean_variance=mean_variance,
        alpha=alpha,
        adaptive=False,
    )
    assert narrow > expected
