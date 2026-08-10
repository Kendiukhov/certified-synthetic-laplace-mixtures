"""Analytically tractable Gaussian synthetic-data benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, ndtr

from ._numerics import (
    grid_probability_distances,
    normal_density,
    normal_expectation,
)


_REFERENCE_QUADRATURE_ORDER = 64
_COMPONENT_QUADRATURE_ORDER = 24


@dataclass(frozen=True)
class GaussianExperimentConfig:
    """Sufficient statistics and mechanism for the scalar Gaussian benchmark.

    Synthetic data are generated hierarchically as
    ``theta_s ~ p(theta | observed)`` and
    ``ybar_s | theta_s ~ N(theta_s + generator_location_shift, sigma^2 / m)``.
    The downstream analyst deliberately fits the unshifted model.  A nonzero
    shift is therefore a controlled incompatibility stress test.
    """

    observed_sample_size: int = 40
    observed_sample_mean: float = 0.7
    synthetic_sample_size: int = 40
    prior_mean: float = 0.0
    prior_sd: float = 2.0
    observation_sd: float = 1.0
    generator_location_shift: float = 0.0

    def __post_init__(self) -> None:
        if self.observed_sample_size < 1 or self.synthetic_sample_size < 1:
            raise ValueError("sample sizes must be positive")
        positive = (self.prior_sd, self.observation_sd)
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("standard deviations must be finite and positive")
        scalars = (
            self.observed_sample_mean,
            self.prior_mean,
            self.generator_location_shift,
        )
        if any(not np.isfinite(value) for value in scalars):
            raise ValueError("location parameters must be finite")


@dataclass(frozen=True)
class NormalParameters:
    mean: float
    variance: float


@dataclass(frozen=True)
class GaussianReference:
    target: NormalParameters
    component_mean_distribution: NormalParameters
    component_variance: float
    augmented_component_variance: float
    ideal: NormalParameters
    target_observable: float
    ideal_exact_observable: float
    synthetic_observable_bias: float
    synthetic_wasserstein_1: float
    synthetic_total_variation: float
    component_observable_bound: float = 0.0


@dataclass(frozen=True)
class GaussianComponentDraws:
    synthetic_sample_means: NDArray[np.float64]
    component_means: NDArray[np.float64]
    augmented_component_means: NDArray[np.float64]
    exact_observable_values: NDArray[np.float64]
    laplace_observable_values: NDArray[np.float64]
    augmented_exact_observable_values: NDArray[np.float64]
    augmented_laplace_observable_values: NDArray[np.float64]
    component_observable_bounds: NDArray[np.float64]
    augmented_observable_bounds: NDArray[np.float64]
    component_variance: float
    augmented_component_variance: float


def _posterior_parameters(
    sample_size: int,
    sample_mean: float,
    prior_mean: float,
    prior_variance: float,
    observation_variance: float,
) -> NormalParameters:
    precision = 1.0 / prior_variance + sample_size / observation_variance
    variance = 1.0 / precision
    mean = variance * (
        prior_mean / prior_variance
        + sample_size * sample_mean / observation_variance
    )
    return NormalParameters(mean=float(mean), variance=float(variance))


def _normal_sigmoid_expectations(
    means: NDArray[np.float64],
    variance: float,
    quadrature_order: int = _COMPONENT_QUADRATURE_ORDER,
) -> NDArray[np.float64]:
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    locations = means[:, None] + np.sqrt(2.0 * variance) * nodes[None, :]
    return np.asarray(expit(locations) @ weights / np.sqrt(np.pi), dtype=float)


def normal_wasserstein_1(
    first_mean: float,
    first_variance: float,
    second_mean: float,
    second_variance: float,
) -> float:
    """Exact W1 distance between scalar normal distributions."""
    if any(
        not np.isfinite(value)
        for value in (
            first_mean,
            first_variance,
            second_mean,
            second_variance,
        )
    ):
        raise ValueError("normal parameters must be finite")
    if first_variance < 0.0 or second_variance < 0.0:
        raise ValueError("variances must be nonnegative")
    location_difference = abs(first_mean - second_mean)
    scale_difference = abs(np.sqrt(first_variance) - np.sqrt(second_variance))
    if scale_difference == 0.0:
        return float(location_difference)
    ratio = location_difference / scale_difference
    folded_mean = (
        scale_difference * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * ratio**2)
        + location_difference * (2.0 * ndtr(ratio) - 1.0)
    )
    return float(folded_mean)


def normal_total_variation(
    first_mean: float,
    first_variance: float,
    second_mean: float,
    second_variance: float,
) -> float:
    """Exact total variation distance between two scalar normal laws."""
    if any(
        not np.isfinite(value)
        for value in (
            first_mean,
            first_variance,
            second_mean,
            second_variance,
        )
    ):
        raise ValueError("normal parameters must be finite")
    if first_variance <= 0.0 or second_variance <= 0.0:
        raise ValueError("variances must be positive")
    if first_mean == second_mean and first_variance == second_variance:
        return 0.0

    relative_variance_tolerance = 32.0 * np.finfo(float).eps
    if np.isclose(
        first_variance,
        second_variance,
        rtol=relative_variance_tolerance,
        atol=0.0,
    ):
        shared_variance = 0.5 * (first_variance + second_variance)
        standardized_half_shift = abs(first_mean - second_mean) / (
            2.0 * np.sqrt(shared_variance)
        )
        return float(2.0 * ndtr(standardized_half_shift) - 1.0)

    if first_mean == second_mean:
        variance_difference = second_variance - first_variance
        log_ratio = np.log(second_variance / first_variance)
        radius_squared = (
            first_variance
            * second_variance
            * log_ratio
            / variance_difference
        )
        radius = np.sqrt(max(0.0, radius_squared))
        intersections = [first_mean - radius, first_mean + radius]
    else:
        quadratic = 0.5 / second_variance - 0.5 / first_variance
        linear = first_mean / first_variance - second_mean / second_variance
        constant = (
            -0.5 * first_mean**2 / first_variance
            + 0.5 * second_mean**2 / second_variance
            + 0.5 * np.log(second_variance / first_variance)
        )
        coefficient_scale = max(abs(quadratic), abs(linear), abs(constant))
        roots = np.roots(
            [
                quadratic / coefficient_scale,
                linear / coefficient_scale,
                constant / coefficient_scale,
            ]
        )
        intersections = sorted(
            float(root.real) for root in roots if abs(root.imag) < 1e-8
        )
        if len(intersections) != 2:
            raise RuntimeError("failed to locate both Gaussian density intersections")
    boundaries = [-np.inf, *intersections, np.inf]
    first_sd = np.sqrt(first_variance)
    second_sd = np.sqrt(second_variance)

    def cdf(value: float, mean: float, sd: float) -> float:
        if value == -np.inf:
            return 0.0
        if value == np.inf:
            return 1.0
        return float(ndtr((value - mean) / sd))

    absolute_mass_difference = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        first_mass = cdf(upper, first_mean, first_sd) - cdf(
            lower, first_mean, first_sd
        )
        second_mass = cdf(upper, second_mean, second_sd) - cdf(
            lower, second_mean, second_sd
        )
        absolute_mass_difference += abs(first_mass - second_mass)
    return float(min(1.0, max(0.0, 0.5 * absolute_mass_difference)))


def build_gaussian_reference(config: GaussianExperimentConfig) -> GaussianReference:
    """Return the exact target and infinite synthetic-mixture distributions."""
    prior_variance = config.prior_sd**2
    observation_variance = config.observation_sd**2
    target = _posterior_parameters(
        config.observed_sample_size,
        config.observed_sample_mean,
        config.prior_mean,
        prior_variance,
        observation_variance,
    )
    component = _posterior_parameters(
        config.synthetic_sample_size,
        target.mean + config.generator_location_shift,
        config.prior_mean,
        prior_variance,
        observation_variance,
    )
    sample_mean_variance = (
        target.variance + observation_variance / config.synthetic_sample_size
    )
    sample_mean_coefficient = (
        component.variance
        * config.synthetic_sample_size
        / observation_variance
    )
    component_mean_variance = sample_mean_coefficient**2 * sample_mean_variance
    component_mean_distribution = NormalParameters(
        mean=component.mean, variance=float(component_mean_variance)
    )
    ideal = NormalParameters(
        mean=component.mean,
        variance=float(component.variance + component_mean_variance),
    )
    augmented_variance = 1.0 / (
        1.0 / target.variance
        + config.synthetic_sample_size / observation_variance
    )
    target_observable = normal_expectation(
        target.mean,
        target.variance,
        expit,
        quadrature_order=_REFERENCE_QUADRATURE_ORDER,
    )
    ideal_observable = normal_expectation(
        ideal.mean,
        ideal.variance,
        expit,
        quadrature_order=_REFERENCE_QUADRATURE_ORDER,
    )
    return GaussianReference(
        target=target,
        component_mean_distribution=component_mean_distribution,
        component_variance=component.variance,
        augmented_component_variance=float(augmented_variance),
        ideal=ideal,
        target_observable=target_observable,
        ideal_exact_observable=ideal_observable,
        synthetic_observable_bias=abs(target_observable - ideal_observable),
        synthetic_wasserstein_1=normal_wasserstein_1(
            target.mean, target.variance, ideal.mean, ideal.variance
        ),
        synthetic_total_variation=normal_total_variation(
            target.mean, target.variance, ideal.mean, ideal.variance
        ),
    )


def sample_gaussian_components(
    config: GaussianExperimentConfig,
    component_count: int,
    rng: np.random.Generator,
) -> GaussianComponentDraws:
    """Draw paired downstream and provider-augmented posterior components."""
    if component_count < 1:
        raise ValueError("component_count must be positive")
    reference = build_gaussian_reference(config)
    observation_variance = config.observation_sd**2
    prior_variance = config.prior_sd**2
    latent_parameters = rng.normal(
        reference.target.mean, np.sqrt(reference.target.variance), component_count
    )
    synthetic_sample_means = rng.normal(
        latent_parameters + config.generator_location_shift,
        config.observation_sd / np.sqrt(config.synthetic_sample_size),
    )

    downstream_variance = reference.component_variance
    downstream_means = downstream_variance * (
        config.prior_mean / prior_variance
        + config.synthetic_sample_size
        * synthetic_sample_means
        / observation_variance
    )
    augmented_variance = reference.augmented_component_variance
    augmented_means = augmented_variance * (
        reference.target.mean / reference.target.variance
        + config.synthetic_sample_size
        * (synthetic_sample_means - config.generator_location_shift)
        / observation_variance
    )
    downstream_observable = _normal_sigmoid_expectations(
        downstream_means, downstream_variance
    )
    augmented_observable = _normal_sigmoid_expectations(
        augmented_means, augmented_variance
    )
    zeros = np.zeros(component_count, dtype=float)
    return GaussianComponentDraws(
        synthetic_sample_means=np.asarray(synthetic_sample_means, dtype=float),
        component_means=np.asarray(downstream_means, dtype=float),
        augmented_component_means=np.asarray(augmented_means, dtype=float),
        exact_observable_values=downstream_observable,
        laplace_observable_values=downstream_observable.copy(),
        augmented_exact_observable_values=augmented_observable,
        augmented_laplace_observable_values=augmented_observable.copy(),
        component_observable_bounds=zeros,
        augmented_observable_bounds=zeros.copy(),
        component_variance=downstream_variance,
        augmented_component_variance=augmented_variance,
    )


def gaussian_expectation_convergence_metrics(
    config: GaussianExperimentConfig,
    component_means: NDArray[np.float64],
    augmented_component_means: NDArray[np.float64],
) -> dict[str, float | int]:
    """Compare every Gaussian sigmoid expectation with doubled-node quadrature.

    The benchmark evaluates the two analytic reference laws with 64-node
    Gauss--Hermite quadrature and each realized component with 24 nodes.  This
    diagnostic recomputes the same expectations with 128 and 48 nodes,
    respectively.  Its deltas are numerical convergence checks, not certified
    integration-error bounds.
    """
    component_means = np.asarray(component_means, dtype=float)
    augmented_component_means = np.asarray(augmented_component_means, dtype=float)
    if (
        component_means.ndim != 1
        or augmented_component_means.shape != component_means.shape
        or len(component_means) == 0
        or not np.all(np.isfinite(component_means))
        or not np.all(np.isfinite(augmented_component_means))
    ):
        raise ValueError("component mean arrays must be matching finite vectors")

    reference = build_gaussian_reference(config)
    comparison_reference_order = 2 * _REFERENCE_QUADRATURE_ORDER
    target_comparison = normal_expectation(
        reference.target.mean,
        reference.target.variance,
        expit,
        quadrature_order=comparison_reference_order,
    )
    ideal_comparison = normal_expectation(
        reference.ideal.mean,
        reference.ideal.variance,
        expit,
        quadrature_order=comparison_reference_order,
    )

    comparison_component_order = 2 * _COMPONENT_QUADRATURE_ORDER
    downstream_default = _normal_sigmoid_expectations(
        component_means,
        reference.component_variance,
        _COMPONENT_QUADRATURE_ORDER,
    )
    downstream_comparison = _normal_sigmoid_expectations(
        component_means,
        reference.component_variance,
        comparison_component_order,
    )
    augmented_default = _normal_sigmoid_expectations(
        augmented_component_means,
        reference.augmented_component_variance,
        _COMPONENT_QUADRATURE_ORDER,
    )
    augmented_comparison = _normal_sigmoid_expectations(
        augmented_component_means,
        reference.augmented_component_variance,
        comparison_component_order,
    )
    target_delta = abs(reference.target_observable - target_comparison)
    ideal_delta = abs(reference.ideal_exact_observable - ideal_comparison)
    downstream_delta = float(
        np.max(np.abs(downstream_default - downstream_comparison))
    )
    augmented_delta = float(
        np.max(np.abs(augmented_default - augmented_comparison))
    )
    return {
        "default_reference_order": _REFERENCE_QUADRATURE_ORDER,
        "comparison_reference_order": comparison_reference_order,
        "target_observable_absolute_delta": target_delta,
        "ideal_observable_absolute_delta": ideal_delta,
        "default_component_order": _COMPONENT_QUADRATURE_ORDER,
        "comparison_component_order": comparison_component_order,
        "checked_component_count": len(component_means),
        "maximum_downstream_component_absolute_delta": downstream_delta,
        "maximum_augmented_component_absolute_delta": augmented_delta,
        "maximum_absolute_delta": max(
            target_delta,
            ideal_delta,
            downstream_delta,
            augmented_delta,
        ),
    }


def _normal_mixture_density(
    grid: NDArray[np.float64],
    means: NDArray[np.float64],
    variance: float,
    *,
    chunk_size: int = 256,
) -> NDArray[np.float64]:
    density = np.zeros_like(grid)
    normaliser = np.sqrt(2.0 * np.pi * variance)
    for start in range(0, len(means), chunk_size):
        chunk = means[start : start + chunk_size]
        standardised = (grid[:, None] - chunk[None, :]) / np.sqrt(variance)
        density += np.sum(np.exp(-0.5 * standardised**2) / normaliser, axis=1)
    return density / len(means)


def gaussian_distribution_metrics(
    config: GaussianExperimentConfig,
    component_means: NDArray[np.float64] | None = None,
    *,
    grid_size: int = 4097,
) -> dict[str, float]:
    """Return grid-checked W1/TV reference comparisons.

    These are numerical evaluation metrics.  They are not substituted for the
    finite-sample observable certificate.
    """
    if grid_size < 257:
        raise ValueError("grid_size must be at least 257")
    reference = build_gaussian_reference(config)
    means = [reference.target.mean, reference.ideal.mean]
    variances = [reference.target.variance, reference.ideal.variance]
    if component_means is not None:
        component_means = np.asarray(component_means, dtype=float)
        if component_means.ndim != 1 or len(component_means) == 0:
            raise ValueError("component_means must be a nonempty vector")
        means.extend([float(np.min(component_means)), float(np.max(component_means))])
        variances.append(reference.component_variance)
    largest_sd = np.sqrt(max(variances))
    lower = min(means) - 9.0 * largest_sd
    upper = max(means) + 9.0 * largest_sd
    grid = np.linspace(lower, upper, grid_size)
    target_density = normal_density(
        grid, reference.target.mean, reference.target.variance
    )
    ideal_density = normal_density(grid, reference.ideal.mean, reference.ideal.variance)
    synthetic = grid_probability_distances(grid, target_density, ideal_density)
    metrics = {
        "grid_lower": float(lower),
        "grid_upper": float(upper),
        "grid_size": float(grid_size),
        "synthetic_wasserstein_1_grid": synthetic["wasserstein_1"],
        "synthetic_wasserstein_1_exact": reference.synthetic_wasserstein_1,
        "synthetic_total_variation_grid": synthetic["total_variation"],
        "synthetic_total_variation_exact": reference.synthetic_total_variation,
    }
    if component_means is not None:
        empirical_density = _normal_mixture_density(
            grid, component_means, reference.component_variance
        )
        finite = grid_probability_distances(grid, ideal_density, empirical_density)
        total = grid_probability_distances(grid, target_density, empirical_density)
        metrics.update(
            {
                "finite_mixture_wasserstein_1_grid": finite["wasserstein_1"],
                "finite_mixture_total_variation_grid": finite["total_variation"],
                "component_wasserstein_1_grid": 0.0,
                "component_total_variation_grid": 0.0,
                "total_wasserstein_1_grid": total["wasserstein_1"],
                "total_total_variation_grid": total["total_variation"],
            }
        )
    return metrics
