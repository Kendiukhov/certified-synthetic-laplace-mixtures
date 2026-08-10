import numpy as np
import pytest

from cslm.mmd import (
    component_mmd_bound,
    gaussian_location_tv_mixture_radius,
    mmd_mixture_radius,
    provider_mmd_bias_bound,
    rbf_mmd_between_scalar_gaussian_mixtures,
    rbf_expectation_between_gaussians,
    rbf_mmd_between_gaussian_mixtures,
)


def test_rbf_gaussian_expectation_matches_scalar_closed_form() -> None:
    value = rbf_expectation_between_gaussians(
        [1.0], 0.4, [-0.5], 0.6, bandwidth=2.0
    )
    expected = (1.0 + (0.4 + 0.6) / 4.0) ** -0.5 * np.exp(
        -0.5 * (1.5**2 / 4.0) / (1.0 + 1.0 / 4.0)
    )
    assert value == pytest.approx(expected)


def test_rbf_mmd_is_zero_for_identical_gaussian_mixtures() -> None:
    weights = np.array([0.25, 0.75])
    means = [[-1.0], [2.0]]
    covariances = [0.5, 1.5]
    distance = rbf_mmd_between_gaussian_mixtures(
        weights,
        means,
        covariances,
        weights,
        means,
        covariances,
        bandwidth=1.3,
    )
    assert distance == pytest.approx(0.0, abs=1e-12)


def test_rbf_mmd_detects_a_shift() -> None:
    distance = rbf_mmd_between_gaussian_mixtures(
        [1.0], [[0.0]], [1.0], [1.0], [[1.0]], [1.0], bandwidth=1.0
    )
    assert 0.0 < distance < 2.0


def test_vectorized_scalar_mmd_matches_generic_implementation() -> None:
    weights_a = np.array([0.2, 0.8])
    means_a = np.array([-1.0, 0.7])
    variances_a = np.array([0.3, 0.6])
    weights_b = np.array([0.4, 0.1, 0.5])
    means_b = np.array([-0.2, 1.3, 2.0])
    variances_b = np.array([0.2, 0.5, 0.9])
    generic = rbf_mmd_between_gaussian_mixtures(
        weights_a,
        means_a[:, None],
        variances_a,
        weights_b,
        means_b[:, None],
        variances_b,
        bandwidth=1.1,
    )
    vectorized = rbf_mmd_between_scalar_gaussian_mixtures(
        weights_a,
        means_a,
        variances_a,
        weights_b,
        means_b,
        variances_b,
        bandwidth=1.1,
    )
    assert vectorized == pytest.approx(generic, abs=1e-12)


def test_mmd_radius_is_anytime_and_eventually_decreases() -> None:
    fixed = mmd_mixture_radius(10_000, alpha=0.05, adaptive=False)
    anytime = mmd_mixture_radius(10_000, alpha=0.05, adaptive=True)
    later = mmd_mixture_radius(20_000, alpha=0.05, adaptive=True)
    assert 0.0 < fixed < anytime < 2.0
    assert later < anytime


def test_component_mmd_uses_best_available_diagnostic() -> None:
    bound = component_mmd_bound(
        kernel_bound=1.0,
        kernel_lipschitz=0.5,
        total_variation_bound=0.2,
        wasserstein_1_bound=0.3,
    )
    assert bound == pytest.approx(0.15)


def test_provider_mmd_bias_bound_includes_both_component_sides() -> None:
    base = provider_mmd_bias_bound(
        empirical_augmented_to_downstream_mmd=0.05,
        average_augmented_component_bound=0.01,
        average_downstream_component_bound=0.02,
        target_gap_bound=0.0,
        sample_count=100_000,
        alpha=0.05,
        adaptive=False,
    )
    without_components = provider_mmd_bias_bound(
        empirical_augmented_to_downstream_mmd=0.05,
        average_augmented_component_bound=0.0,
        average_downstream_component_bound=0.0,
        target_gap_bound=0.0,
        sample_count=100_000,
        alpha=0.05,
        adaptive=False,
    )
    assert base - without_components == pytest.approx(0.03)


def test_provider_mmd_bias_bound_includes_target_gap() -> None:
    without_gap = provider_mmd_bias_bound(
        empirical_augmented_to_downstream_mmd=0.0,
        average_augmented_component_bound=0.0,
        average_downstream_component_bound=0.0,
        target_gap_bound=0.0,
        sample_count=100_000,
        alpha=0.05,
        adaptive=False,
    )
    with_gap = provider_mmd_bias_bound(
        empirical_augmented_to_downstream_mmd=0.0,
        average_augmented_component_bound=0.0,
        average_downstream_component_bound=0.0,
        target_gap_bound=0.4,
        sample_count=100_000,
        alpha=0.05,
        adaptive=False,
    )
    assert with_gap - without_gap == pytest.approx(0.4)


def test_gaussian_tv_radius_matches_derived_envelope() -> None:
    sample_count = 400
    component_variance = 0.25
    mean_variance = 1.5
    alpha = 0.1
    value = gaussian_location_tv_mixture_radius(
        sample_count,
        component_variance=component_variance,
        mean_variance=mean_variance,
        alpha=alpha,
        adaptive=False,
    )
    envelope = ((component_variance + 2.0 * mean_variance) / component_variance) ** 0.25
    expected = envelope / (2.0 * np.sqrt(sample_count)) + np.sqrt(
        np.log(1.0 / alpha) / (2.0 * sample_count)
    )
    assert value == pytest.approx(expected)


def test_gaussian_tv_radius_exposes_dimension_scaling() -> None:
    one_dimensional = gaussian_location_tv_mixture_radius(
        1_000,
        component_variance=0.2,
        mean_variance=0.5,
        dimension=1,
        adaptive=False,
    )
    ten_dimensional = gaussian_location_tv_mixture_radius(
        1_000,
        component_variance=0.2,
        mean_variance=0.5,
        dimension=10,
        adaptive=False,
    )
    assert ten_dimensional > one_dimensional
