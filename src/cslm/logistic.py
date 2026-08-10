"""One-dimensional non-Gaussian logistic synthetic-data benchmark."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq
from scipy.special import expit, gammaln, logsumexp

from ._numerics import grid_probability_distances, normal_density, normal_expectation
from .certificate import observable_error_bound
from .kgb import logistic_theorem17_tv_bound


_LOGISTIC_THIRD_DERIVATIVE_MAX = np.sqrt(3.0) / 18.0
_LAPLACE_EXPECTATION_QUADRATURE_ORDER = 64


@dataclass(frozen=True)
class LogisticExperimentConfig:
    """Intercept-only binomial-logistic benchmark configuration."""

    observed_sample_size: int = 30
    observed_successes: int = 20
    synthetic_sample_size: int = 30
    prior_mean: float = 0.0
    prior_sd: float = 2.0
    generator_logit_shift: float = 0.0

    def __post_init__(self) -> None:
        if self.observed_sample_size < 1 or self.synthetic_sample_size < 1:
            raise ValueError("sample sizes must be positive")
        if not 0 <= self.observed_successes <= self.observed_sample_size:
            raise ValueError("observed_successes must lie between zero and sample size")
        if not np.isfinite(self.prior_sd) or self.prior_sd <= 0.0:
            raise ValueError("prior_sd must be finite and positive")
        if not np.isfinite(self.prior_mean) or not np.isfinite(
            self.generator_logit_shift
        ):
            raise ValueError("locations must be finite")


@dataclass(frozen=True)
class LogisticDiagnostic:
    mode: float
    curvature: float
    strong_convexity: float
    third_derivative_bound: float
    wasserstein_1_bound: float
    observable_bound: float


@dataclass(frozen=True)
class LogisticPosteriorSummary:
    sample_size: int
    successes: int
    mode: float
    curvature: float
    log_normalizer: float
    normalizer_quadrature_error: float
    exact_observable: float
    observable_quadrature_error: float
    laplace_observable: float
    wasserstein_1_diagnostic: float
    transport_observable_diagnostic: float
    kgb_total_variation_diagnostic: float
    kgb_theorem17_applied: bool
    kgb_failure_reasons: tuple[str, ...]
    kgb_mode_error: float | None
    kgb_variance_error: float | None
    observable_diagnostic: float


@dataclass(frozen=True)
class LogisticReference:
    target: LogisticPosteriorSummary
    component_summaries: tuple[LogisticPosteriorSummary, ...]
    augmented_summaries: tuple[LogisticPosteriorSummary, ...]
    predictive_count_weights: NDArray[np.float64]
    predictive_mass_error: float
    ideal_exact_observable: float
    ideal_laplace_observable: float
    synthetic_observable_bias: float
    expected_absolute_component_error: float
    expected_transport_component_diagnostic: float
    expected_kgb_total_variation_diagnostic: float
    expected_component_diagnostic: float
    predictive_kgb_applied_probability: float
    predictive_kgb_nontrivial_probability: float


@dataclass(frozen=True)
class LogisticComponentDraws:
    synthetic_successes: NDArray[np.int64]
    exact_observable_values: NDArray[np.float64]
    laplace_observable_values: NDArray[np.float64]
    component_observable_bounds: NDArray[np.float64]
    augmented_exact_observable_values: NDArray[np.float64]
    augmented_laplace_observable_values: NDArray[np.float64]
    augmented_observable_bounds: NDArray[np.float64]


def _standard_log_kernel(
    theta: float | NDArray[np.float64],
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> float | NDArray[np.float64]:
    return (
        -0.5 * ((theta - prior_mean) / prior_sd) ** 2
        + successes * theta
        - sample_size * np.logaddexp(0.0, theta)
    )


def _find_mode(
    potential_gradient: Callable[[float], float],
    *,
    centre: float,
    initial_span: float,
) -> float:
    span = max(1.0, initial_span)
    lower = centre - span
    upper = centre + span
    for _ in range(80):
        if potential_gradient(lower) < 0.0 and potential_gradient(upper) > 0.0:
            return float(brentq(potential_gradient, lower, upper, xtol=1e-13))
        span *= 2.0
        lower = centre - span
        upper = centre + span
    raise RuntimeError("failed to bracket the strictly convex posterior mode")


def _summarise_posterior(
    *,
    sample_size: int,
    successes: int,
    prior_sd: float,
    log_kernel: Callable[[float | NDArray[np.float64]], float | NDArray[np.float64]],
    potential_gradient: Callable[[float], float],
    potential_curvature: Callable[[float], float],
    mode_centre: float,
    third_derivative_bound: float,
) -> LogisticPosteriorSummary:
    mode = _find_mode(
        potential_gradient, centre=mode_centre, initial_span=max(2.0, prior_sd)
    )
    curvature = float(potential_curvature(mode))
    if curvature <= 0.0 or not np.isfinite(curvature):
        raise RuntimeError("posterior curvature is not finite and positive")
    log_at_mode = float(log_kernel(mode))
    scaled_mass, scaled_mass_error = quad(
        lambda theta: float(np.exp(log_kernel(theta) - log_at_mode)),
        -np.inf,
        np.inf,
        epsabs=2e-12,
        epsrel=2e-12,
        limit=250,
    )
    if scaled_mass <= 0.0 or not np.isfinite(scaled_mass):
        raise RuntimeError("posterior quadrature returned invalid mass")
    scaled_observable, scaled_observable_error = quad(
        lambda theta: float(expit(theta) * np.exp(log_kernel(theta) - log_at_mode)),
        -np.inf,
        np.inf,
        epsabs=2e-12,
        epsrel=2e-12,
        limit=250,
    )
    exact_observable = float(scaled_observable / scaled_mass)
    normalizer_quadrature_error = float(scaled_mass_error / scaled_mass)
    observable_quadrature_error = float(
        scaled_observable_error / scaled_mass
        + abs(scaled_observable) * scaled_mass_error / scaled_mass**2
    )
    if (
        not np.isfinite(normalizer_quadrature_error)
        or not np.isfinite(observable_quadrature_error)
        or normalizer_quadrature_error > 1e-9
        or observable_quadrature_error > 1e-9
    ):
        raise RuntimeError("posterior quadrature did not meet the reference tolerance")
    laplace_observable = normal_expectation(
        mode,
        1.0 / curvature,
        expit,
        quadrature_order=_LAPLACE_EXPECTATION_QUADRATURE_ORDER,
    )
    strong_convexity = 1.0 / prior_sd**2
    wasserstein_bound = (
        np.sqrt(3.0)
        * third_derivative_bound
        / (2.0 * strong_convexity * curvature)
    )
    transformed_bound = observable_error_bound(
        lower=0.0,
        upper=1.0,
        lipschitz_constant=0.25,
        wasserstein_1_bound=float(wasserstein_bound),
    )
    return LogisticPosteriorSummary(
        sample_size=sample_size,
        successes=successes,
        mode=mode,
        curvature=curvature,
        log_normalizer=float(log_at_mode + np.log(scaled_mass)),
        normalizer_quadrature_error=normalizer_quadrature_error,
        exact_observable=exact_observable,
        observable_quadrature_error=observable_quadrature_error,
        laplace_observable=laplace_observable,
        wasserstein_1_diagnostic=float(wasserstein_bound),
        transport_observable_diagnostic=transformed_bound,
        kgb_total_variation_diagnostic=1.0,
        kgb_theorem17_applied=False,
        kgb_failure_reasons=("not_applicable",),
        kgb_mode_error=None,
        kgb_variance_error=None,
        observable_diagnostic=transformed_bound,
    )


def _with_kgb_diagnostic(
    summary: LogisticPosteriorSummary,
    *,
    prior_mean: float,
    prior_sd: float,
) -> LogisticPosteriorSummary:
    """Attach the checked KGB Theorem 17 bound to a standard component."""
    kgb = logistic_theorem17_tv_bound(
        sample_size=summary.sample_size,
        successes=summary.successes,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
    )
    mode_error = None if kgb.map is None else abs(summary.mode - kgb.map)
    laplace_variance = 1.0 / summary.curvature
    variance_error = (
        None
        if kgb.laplace_variance is None
        else abs(laplace_variance - kgb.laplace_variance)
    )
    if kgb.theorem17_applied:
        if mode_error is None or variance_error is None:
            raise RuntimeError("applied KGB diagnostic omitted its Laplace parameters")
        parameter_tolerance = 1e-9 * max(1.0, abs(summary.mode), laplace_variance)
        if mode_error > parameter_tolerance or variance_error > parameter_tolerance:
            raise RuntimeError("KGB and experiment Laplace approximations disagree")
    return replace(
        summary,
        kgb_total_variation_diagnostic=kgb.tv_bound,
        kgb_theorem17_applied=kgb.theorem17_applied,
        kgb_failure_reasons=tuple(reason.value for reason in kgb.failure_reasons),
        kgb_mode_error=mode_error,
        kgb_variance_error=variance_error,
        observable_diagnostic=min(
            summary.transport_observable_diagnostic,
            kgb.tv_bound,
        ),
    )


def _standard_posterior_summary(
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> LogisticPosteriorSummary:
    prior_precision = 1.0 / prior_sd**2

    def log_kernel(theta: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        return _standard_log_kernel(
            theta, sample_size, successes, prior_mean, prior_sd
        )

    def gradient(theta: float) -> float:
        return (
            (theta - prior_mean) * prior_precision
            + sample_size * float(expit(theta))
            - successes
        )

    def curvature(theta: float) -> float:
        probability = float(expit(theta))
        return prior_precision + sample_size * probability * (1.0 - probability)

    summary = _summarise_posterior(
        sample_size=sample_size,
        successes=successes,
        prior_sd=prior_sd,
        log_kernel=log_kernel,
        potential_gradient=gradient,
        potential_curvature=curvature,
        mode_centre=prior_mean,
        third_derivative_bound=sample_size * _LOGISTIC_THIRD_DERIVATIVE_MAX,
    )
    return _with_kgb_diagnostic(
        summary,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
    )


def _augmented_posterior_summary(
    config: LogisticExperimentConfig, synthetic_successes: int
) -> LogisticPosteriorSummary:
    if config.generator_logit_shift == 0.0:
        return _standard_posterior_summary(
            config.observed_sample_size + config.synthetic_sample_size,
            config.observed_successes + synthetic_successes,
            config.prior_mean,
            config.prior_sd,
        )
    prior_precision = 1.0 / config.prior_sd**2
    shift = config.generator_logit_shift

    def log_kernel(theta: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        observed = (
            config.observed_successes * theta
            - config.observed_sample_size * np.logaddexp(0.0, theta)
        )
        shifted_theta = theta + shift
        synthetic = (
            synthetic_successes * shifted_theta
            - config.synthetic_sample_size * np.logaddexp(0.0, shifted_theta)
        )
        return (
            -0.5 * ((theta - config.prior_mean) / config.prior_sd) ** 2
            + observed
            + synthetic
        )

    def gradient(theta: float) -> float:
        return (
            (theta - config.prior_mean) * prior_precision
            + config.observed_sample_size * float(expit(theta))
            - config.observed_successes
            + config.synthetic_sample_size * float(expit(theta + shift))
            - synthetic_successes
        )

    def curvature(theta: float) -> float:
        observed_probability = float(expit(theta))
        synthetic_probability = float(expit(theta + shift))
        return (
            prior_precision
            + config.observed_sample_size
            * observed_probability
            * (1.0 - observed_probability)
            + config.synthetic_sample_size
            * synthetic_probability
            * (1.0 - synthetic_probability)
        )

    return _summarise_posterior(
        sample_size=config.observed_sample_size + config.synthetic_sample_size,
        successes=config.observed_successes + synthetic_successes,
        prior_sd=config.prior_sd,
        log_kernel=log_kernel,
        potential_gradient=gradient,
        potential_curvature=curvature,
        mode_centre=config.prior_mean,
        third_derivative_bound=(
            config.observed_sample_size + config.synthetic_sample_size
        )
        * _LOGISTIC_THIRD_DERIVATIVE_MAX,
    )


def logistic_component_diagnostic(
    *,
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> LogisticDiagnostic:
    """Compute the strong-log-concavity/third-derivative Laplace diagnostic.

    If ``V`` is the negative log posterior, ``V'' >= alpha`` and
    ``|V'''| <= L3``, the Gaussian Laplace approximation at the mode with
    curvature ``H`` obeys

    ``W1 <= W2 <= sqrt(3) L3 / (2 alpha H)``.

    The sigmoid observable is 1/4-Lipschitz, so its expectation error is at
    most one quarter of this value (and at most its unit oscillation).
    """
    if sample_size < 0 or not 0 <= successes <= sample_size:
        raise ValueError("invalid binomial sufficient statistics")
    summary = _standard_posterior_summary(
        sample_size, successes, prior_mean, prior_sd
    )
    return LogisticDiagnostic(
        mode=summary.mode,
        curvature=summary.curvature,
        strong_convexity=1.0 / prior_sd**2,
        third_derivative_bound=sample_size * _LOGISTIC_THIRD_DERIVATIVE_MAX,
        wasserstein_1_bound=summary.wasserstein_1_diagnostic,
        observable_bound=summary.transport_observable_diagnostic,
    )


def build_logistic_reference(config: LogisticExperimentConfig) -> LogisticReference:
    """Compute exact one-dimensional posteriors and the ideal count mixture."""
    target = _standard_posterior_summary(
        config.observed_sample_size,
        config.observed_successes,
        config.prior_mean,
        config.prior_sd,
    )
    component_summaries = tuple(
        _standard_posterior_summary(
            config.synthetic_sample_size,
            successes,
            config.prior_mean,
            config.prior_sd,
        )
        for successes in range(config.synthetic_sample_size + 1)
    )
    augmented_summaries = tuple(
        _augmented_posterior_summary(config, successes)
        for successes in range(config.synthetic_sample_size + 1)
    )
    successes = np.arange(config.synthetic_sample_size + 1)
    log_binomial_coefficients = (
        gammaln(config.synthetic_sample_size + 1)
        - gammaln(successes + 1)
        - gammaln(config.synthetic_sample_size - successes + 1)
    )
    log_raw_weights = np.asarray(
        [summary.log_normalizer for summary in augmented_summaries]
    ) - target.log_normalizer + log_binomial_coefficients
    raw_log_mass = float(logsumexp(log_raw_weights))
    predictive_weights = np.exp(log_raw_weights - raw_log_mass)
    exact_values = np.asarray(
        [summary.exact_observable for summary in component_summaries]
    )
    laplace_values = np.asarray(
        [summary.laplace_observable for summary in component_summaries]
    )
    diagnostics = np.asarray(
        [summary.observable_diagnostic for summary in component_summaries]
    )
    transport_diagnostics = np.asarray(
        [summary.transport_observable_diagnostic for summary in component_summaries]
    )
    kgb_diagnostics = np.asarray(
        [summary.kgb_total_variation_diagnostic for summary in component_summaries]
    )
    kgb_applied = np.asarray(
        [summary.kgb_theorem17_applied for summary in component_summaries], dtype=float
    )
    ideal_exact = float(np.dot(predictive_weights, exact_values))
    ideal_laplace = float(np.dot(predictive_weights, laplace_values))
    return LogisticReference(
        target=target,
        component_summaries=component_summaries,
        augmented_summaries=augmented_summaries,
        predictive_count_weights=np.asarray(predictive_weights, dtype=float),
        predictive_mass_error=abs(float(np.exp(raw_log_mass)) - 1.0),
        ideal_exact_observable=ideal_exact,
        ideal_laplace_observable=ideal_laplace,
        synthetic_observable_bias=abs(target.exact_observable - ideal_exact),
        expected_absolute_component_error=float(
            np.dot(predictive_weights, np.abs(exact_values - laplace_values))
        ),
        expected_transport_component_diagnostic=float(
            np.dot(predictive_weights, transport_diagnostics)
        ),
        expected_kgb_total_variation_diagnostic=float(
            np.clip(np.dot(predictive_weights, kgb_diagnostics), 0.0, 1.0)
        ),
        expected_component_diagnostic=float(np.dot(predictive_weights, diagnostics)),
        predictive_kgb_applied_probability=float(
            np.clip(np.dot(predictive_weights, kgb_applied), 0.0, 1.0)
        ),
        predictive_kgb_nontrivial_probability=float(
            np.clip(
                np.dot(predictive_weights, kgb_diagnostics < 1.0), 0.0, 1.0
            )
        ),
    )


def logistic_laplace_expectation_convergence_metrics(
    reference: LogisticReference,
) -> dict[str, float | int]:
    """Compare all Laplace expectations with doubled-node quadrature.

    The experiment uses 64-node Gauss--Hermite quadrature for each Gaussian
    Laplace expectation.  These diagnostics independently recompute the target,
    downstream-component, and augmented-component values with 128 nodes.  The
    absolute deltas are convergence checks, not rigorous quadrature-error
    bounds.
    """
    comparison_order = 2 * _LAPLACE_EXPECTATION_QUADRATURE_ORDER

    def absolute_delta(summary: LogisticPosteriorSummary) -> float:
        comparison = normal_expectation(
            summary.mode,
            1.0 / summary.curvature,
            expit,
            quadrature_order=comparison_order,
        )
        return abs(summary.laplace_observable - comparison)

    target_delta = absolute_delta(reference.target)
    component_delta = max(
        absolute_delta(summary) for summary in reference.component_summaries
    )
    augmented_delta = max(
        absolute_delta(summary) for summary in reference.augmented_summaries
    )
    return {
        "default_order": _LAPLACE_EXPECTATION_QUADRATURE_ORDER,
        "comparison_order": comparison_order,
        "target_absolute_delta": target_delta,
        "maximum_component_absolute_delta": component_delta,
        "maximum_augmented_component_absolute_delta": augmented_delta,
        "maximum_absolute_delta": max(
            target_delta,
            component_delta,
            augmented_delta,
        ),
    }


def sample_logistic_components(
    config: LogisticExperimentConfig,
    component_count: int,
    rng: np.random.Generator,
    *,
    reference: LogisticReference | None = None,
) -> LogisticComponentDraws:
    """Draw posterior components through the finite predictive count law."""
    if component_count < 1:
        raise ValueError("component_count must be positive")
    reference = reference or build_logistic_reference(config)
    counts = rng.choice(
        config.synthetic_sample_size + 1,
        size=component_count,
        p=reference.predictive_count_weights,
    ).astype(np.int64)
    exact = np.asarray(
        [summary.exact_observable for summary in reference.component_summaries]
    )
    laplace = np.asarray(
        [summary.laplace_observable for summary in reference.component_summaries]
    )
    diagnostics = np.asarray(
        [summary.observable_diagnostic for summary in reference.component_summaries]
    )
    augmented_exact = np.asarray(
        [summary.exact_observable for summary in reference.augmented_summaries]
    )
    augmented_laplace = np.asarray(
        [summary.laplace_observable for summary in reference.augmented_summaries]
    )
    augmented_diagnostics = np.asarray(
        [summary.observable_diagnostic for summary in reference.augmented_summaries]
    )
    return LogisticComponentDraws(
        synthetic_successes=counts,
        exact_observable_values=exact[counts],
        laplace_observable_values=laplace[counts],
        component_observable_bounds=diagnostics[counts],
        augmented_exact_observable_values=augmented_exact[counts],
        augmented_laplace_observable_values=augmented_laplace[counts],
        augmented_observable_bounds=augmented_diagnostics[counts],
    )


def _standard_grid_density(
    grid: NDArray[np.float64],
    summary: LogisticPosteriorSummary,
    prior_mean: float,
    prior_sd: float,
) -> NDArray[np.float64]:
    return np.exp(
        _standard_log_kernel(
            grid,
            summary.sample_size,
            summary.successes,
            prior_mean,
            prior_sd,
        )
        - summary.log_normalizer
    )


def logistic_distribution_metrics(
    config: LogisticExperimentConfig,
    synthetic_successes: NDArray[np.int64] | None = None,
    *,
    reference: LogisticReference | None = None,
    grid_size: int = 4097,
) -> dict[str, float]:
    """Return numerical W1/TV comparisons to exact posterior densities."""
    if grid_size < 257:
        raise ValueError("grid_size must be at least 257")
    reference = reference or build_logistic_reference(config)
    all_summaries = (reference.target,) + reference.component_summaries
    minimum_mode = min(summary.mode for summary in all_summaries)
    maximum_mode = max(summary.mode for summary in all_summaries)
    minimum_curvature = min(summary.curvature for summary in all_summaries)
    tail_width = max(10.0 * config.prior_sd, 10.0 / np.sqrt(minimum_curvature))
    lower = min(config.prior_mean - tail_width, minimum_mode - tail_width)
    upper = max(config.prior_mean + tail_width, maximum_mode + tail_width)
    grid = np.linspace(lower, upper, grid_size)
    target_density = _standard_grid_density(
        grid, reference.target, config.prior_mean, config.prior_sd
    )
    exact_component_densities = np.asarray(
        [
            _standard_grid_density(grid, summary, config.prior_mean, config.prior_sd)
            for summary in reference.component_summaries
        ]
    )
    laplace_component_densities = np.asarray(
        [
            normal_density(grid, summary.mode, 1.0 / summary.curvature)
            for summary in reference.component_summaries
        ]
    )
    exact_grid_masses = np.concatenate(
        (
            [float(trapezoid(target_density, grid))],
            trapezoid(exact_component_densities, grid, axis=1),
        )
    )
    laplace_grid_masses = trapezoid(laplace_component_densities, grid, axis=1)
    ideal_exact_density = reference.predictive_count_weights @ exact_component_densities
    ideal_laplace_density = (
        reference.predictive_count_weights @ laplace_component_densities
    )
    synthetic = grid_probability_distances(
        grid, target_density, ideal_exact_density
    )
    ideal_laplace = grid_probability_distances(
        grid, ideal_exact_density, ideal_laplace_density
    )
    metrics = {
        "grid_lower": float(lower),
        "grid_upper": float(upper),
        "grid_size": float(grid_size),
        "maximum_exact_grid_mass_error": float(
            np.max(np.abs(exact_grid_masses - 1.0))
        ),
        "maximum_laplace_grid_mass_error": float(
            np.max(np.abs(laplace_grid_masses - 1.0))
        ),
        "synthetic_wasserstein_1_grid": synthetic["wasserstein_1"],
        "synthetic_total_variation_grid": synthetic["total_variation"],
        "ideal_component_wasserstein_1_grid": ideal_laplace["wasserstein_1"],
        "ideal_component_total_variation_grid": ideal_laplace["total_variation"],
    }
    if synthetic_successes is not None:
        counts = np.asarray(synthetic_successes, dtype=np.int64)
        if counts.ndim != 1 or len(counts) == 0:
            raise ValueError("synthetic_successes must be a nonempty vector")
        if np.any(counts < 0) or np.any(counts > config.synthetic_sample_size):
            raise ValueError("synthetic success count is out of range")
        empirical_weights = np.bincount(
            counts, minlength=config.synthetic_sample_size + 1
        ).astype(float) / len(counts)
        empirical_exact_density = empirical_weights @ exact_component_densities
        empirical_laplace_density = empirical_weights @ laplace_component_densities
        finite = grid_probability_distances(
            grid, ideal_exact_density, empirical_exact_density
        )
        component = grid_probability_distances(
            grid, empirical_exact_density, empirical_laplace_density
        )
        total = grid_probability_distances(
            grid, target_density, empirical_laplace_density
        )
        metrics.update(
            {
                "finite_mixture_wasserstein_1_grid": finite["wasserstein_1"],
                "finite_mixture_total_variation_grid": finite["total_variation"],
                "component_wasserstein_1_grid": component["wasserstein_1"],
                "component_total_variation_grid": component["total_variation"],
                "total_wasserstein_1_grid": total["wasserstein_1"],
                "total_total_variation_grid": total["total_variation"],
                "wasserstein_triangle_slack_grid": (
                    synthetic["wasserstein_1"]
                    + finite["wasserstein_1"]
                    + component["wasserstein_1"]
                    - total["wasserstein_1"]
                ),
                "total_variation_triangle_slack_grid": (
                    synthetic["total_variation"]
                    + finite["total_variation"]
                    + component["total_variation"]
                    - total["total_variation"]
                ),
            }
        )
    return metrics
