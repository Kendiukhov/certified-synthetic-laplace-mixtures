"""Deterministic experiment runners and raw-result writers."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .certificate import (
    CertificateTerms,
    adaptive_certificate_path,
    audit_provider_bias,
    hoeffding_radius,
)
from .gaussian import (
    GaussianExperimentConfig,
    build_gaussian_reference,
    gaussian_distribution_metrics,
    gaussian_expectation_convergence_metrics,
    sample_gaussian_components,
)
from .kgb import KGBFailureReason
from .logistic import (
    LogisticExperimentConfig,
    LogisticReference,
    build_logistic_reference,
    logistic_distribution_metrics,
    logistic_laplace_expectation_convergence_metrics,
    sample_logistic_components,
)
from .mmd import (
    gaussian_location_tv_mixture_radius,
    mmd_mixture_radius,
    rbf_mmd_between_scalar_gaussian_mixtures,
)


@dataclass(frozen=True)
class ExperimentResult:
    experiment: str
    settings: dict[str, Any]
    trials: list[dict[str, Any]]
    trajectories: list[dict[str, Any]]
    reference_metrics: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _ProviderOutcome:
    stopped: bool
    sample_count: int
    estimate: float
    certificate: CertificateTerms
    bias_estimate: float
    bias_sampling_radius: float
    bias_augmented_error: float
    bias_downstream_error: float
    target_gap_bound: float


_PREDICTIVE_KGB_FAILURE_STATES = (
    KGBFailureReason.ALL_FAILURES_NO_FINITE_MLE.value,
    KGBFailureReason.ALL_SUCCESSES_NO_FINITE_MLE.value,
    KGBFailureReason.MAP_SOLVE_FAILED.value,
    KGBFailureReason.NO_VALID_RADIUS_PAIR.value,
)


def _predictive_kgb_failure_state_masses(
    reference: LogisticReference,
) -> dict[str, float]:
    """Aggregate exact predictive mass for each fail-closed KGB outcome."""
    masses = {state: 0.0 for state in _PREDICTIVE_KGB_FAILURE_STATES}
    for weight, summary in zip(
        reference.predictive_count_weights,
        reference.component_summaries,
        strict=True,
    ):
        if summary.kgb_theorem17_applied:
            if summary.kgb_failure_reasons:
                raise RuntimeError("an applied KGB diagnostic has a failure state")
            continue
        if len(summary.kgb_failure_reasons) != 1:
            raise RuntimeError("a failed KGB diagnostic must have one terminal state")
        failure_state = summary.kgb_failure_reasons[0]
        if failure_state not in masses:
            raise RuntimeError(f"unexpected terminal KGB failure state: {failure_state}")
        masses[failure_state] += float(weight)
    return masses


def default_gaussian_scenarios() -> dict[str, GaussianExperimentConfig]:
    """Scenarios separating ordinary, small-sample, and incompatible regimes."""
    shared = {
        "observed_sample_size": 40,
        "observed_sample_mean": 0.8,
        "prior_mean": 0.0,
        "prior_sd": 2.0,
        "observation_sd": 1.0,
    }
    return {
        "nominal": GaussianExperimentConfig(
            **shared, synthetic_sample_size=40
        ),
        "too_small_synthetic_n": GaussianExperimentConfig(
            **shared, synthetic_sample_size=3
        ),
        "incompatible_generator": GaussianExperimentConfig(
            **shared,
            synthetic_sample_size=200,
            generator_location_shift=0.6,
        ),
    }


def default_logistic_scenarios() -> dict[str, LogisticExperimentConfig]:
    """Non-Gaussian nominal and adversarial benchmark scenarios."""
    return {
        "nominal": LogisticExperimentConfig(30, 20, 40, prior_sd=1.0),
        "too_small_synthetic_n": LogisticExperimentConfig(
            30, 20, 4, prior_sd=1.0
        ),
        "incompatible_generator": LogisticExperimentConfig(
            30, 20, 40, prior_sd=1.0, generator_logit_shift=1.6
        ),
        "weak_curvature": LogisticExperimentConfig(
            6, 3, 6, prior_sd=10.0
        ),
        # Keep new scenarios last so existing scenarios retain their deterministic
        # SeedSequence substreams when the benchmark suite grows.
        "informative_prior": LogisticExperimentConfig(
            30, 20, 40, prior_sd=0.5
        ),
    }


def _provider_adaptive_path(
    augmented_values: NDArray[np.float64],
    downstream_values: NDArray[np.float64],
    augmented_bounds: NDArray[np.float64],
    downstream_bounds: NDArray[np.float64],
    *,
    tolerance: float,
    alpha: float,
    minimum_components: int,
    checkpoints: list[int],
    target_gap_bound: float,
) -> _ProviderOutcome:
    """Apply the adaptive rule with a provider-assisted bias audit.

    Half of ``alpha`` is spent on the bias audit and half on the empirical
    mixture term. Both radii are valid simultaneously on the declared checks.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie between zero and one")
    if not np.isfinite(target_gap_bound) or target_gap_bound < 0.0:
        raise ValueError("target_gap_bound must be finite and nonnegative")
    count = len(downstream_values)
    if any(
        len(array) != count
        for array in (augmented_values, augmented_bounds, downstream_bounds)
    ):
        raise ValueError("provider path arrays must have the same length")
    cumulative_difference = np.cumsum(augmented_values - downstream_values)
    cumulative_augmented_bound = np.cumsum(augmented_bounds)
    cumulative_downstream_bound = np.cumsum(downstream_bounds)
    cumulative_estimate = np.cumsum(downstream_values)
    if (
        not checkpoints
        or checkpoints[0] < minimum_components
        or checkpoints[-1] > count
        or any(right <= left for left, right in zip(checkpoints[:-1], checkpoints[1:]))
    ):
        raise ValueError("provider checkpoints must increase inside the supplied path")
    selected_count = checkpoints[-1]
    selected_look_index = len(checkpoints)
    stopped = False
    for look_index, sample_count in enumerate(checkpoints, start=1):
        bias_sampling_radius = hoeffding_radius(
            sample_count,
            lower=-1.0,
            upper=1.0,
            alpha=alpha / 2.0,
            adaptive=True,
            look_index=look_index,
        )
        bias_bound = min(
            1.0,
            target_gap_bound
            + abs(cumulative_difference[sample_count - 1] / sample_count)
            + bias_sampling_radius
            + cumulative_augmented_bound[sample_count - 1] / sample_count
            + cumulative_downstream_bound[sample_count - 1] / sample_count,
        )
        mixture_radius = hoeffding_radius(
            sample_count,
            alpha=alpha / 2.0,
            adaptive=True,
            look_index=look_index,
        )
        final_component_bound = (
            cumulative_downstream_bound[sample_count - 1] / sample_count
        )
        if bias_bound + mixture_radius + final_component_bound <= tolerance:
            selected_count = sample_count
            selected_look_index = look_index
            stopped = True
            break
    audit = audit_provider_bias(
        augmented_values[:selected_count],
        downstream_values[:selected_count],
        augmented_bounds[:selected_count],
        downstream_bounds[:selected_count],
        lower=0.0,
        upper=1.0,
        target_gap_bound=target_gap_bound,
        alpha=alpha / 2.0,
        adaptive=True,
        look_index=selected_look_index,
    )
    mixture_radius = hoeffding_radius(
        selected_count,
        alpha=alpha / 2.0,
        adaptive=True,
        look_index=selected_look_index,
    )
    final_component_bound = float(
        cumulative_downstream_bound[selected_count - 1] / selected_count
    )
    return _ProviderOutcome(
        stopped=stopped,
        sample_count=selected_count,
        estimate=float(cumulative_estimate[selected_count - 1] / selected_count),
        certificate=CertificateTerms(
            synthetic_bias=audit.bound,
            finite_mixture=mixture_radius,
            component_laplace=final_component_bound,
        ),
        bias_estimate=audit.estimated_difference,
        bias_sampling_radius=audit.sampling_radius,
        bias_augmented_error=audit.average_augmented_error,
        bias_downstream_error=audit.average_downstream_error,
        target_gap_bound=target_gap_bound,
    )


def _geometric_adaptive_checkpoints(minimum: int, maximum: int) -> list[int]:
    """Return a prespecified doubling schedule, including the finite horizon."""
    if minimum < 1 or maximum < minimum:
        raise ValueError("invalid adaptive checkpoint range")
    value = 1
    while value < minimum:
        value *= 2
    checkpoints: list[int] = []
    while value <= maximum:
        checkpoints.append(value)
        value *= 2
    if not checkpoints or checkpoints[-1] != maximum:
        checkpoints.append(maximum)
    return checkpoints


def _trajectory_records(
    *,
    scenario: str,
    exact_values: NDArray[np.float64],
    approximate_values: NDArray[np.float64],
    component_bounds: NDArray[np.float64],
    augmented_values: NDArray[np.float64],
    augmented_bounds: NDArray[np.float64],
    target_value: float,
    ideal_value: float,
    synthetic_bias: float,
    alpha: float,
    external_count: int,
    provider_count: int,
    checkpoints: list[int],
    target_gap_bound: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if external_count not in checkpoints or provider_count not in checkpoints:
        raise ValueError("selected counts must belong to the checkpoint schedule")
    for look_index, sample_count in enumerate(checkpoints, start=1):
        exact_mean = float(np.mean(exact_values[:sample_count]))
        approximate_mean = float(np.mean(approximate_values[:sample_count]))
        component_bound = float(np.mean(component_bounds[:sample_count]))
        external_mixture = hoeffding_radius(
            sample_count, alpha=alpha, adaptive=True, look_index=look_index
        )
        audit = audit_provider_bias(
            augmented_values[:sample_count],
            approximate_values[:sample_count],
            augmented_bounds[:sample_count],
            component_bounds[:sample_count],
            lower=0.0,
            upper=1.0,
            target_gap_bound=target_gap_bound,
            alpha=alpha / 2.0,
            adaptive=True,
            look_index=look_index,
        )
        provider_mixture = hoeffding_radius(
            sample_count,
            alpha=alpha / 2.0,
            adaptive=True,
            look_index=look_index,
        )
        records.append(
            {
                "scenario": scenario,
                "trial": 0,
                "sample_count": sample_count,
                "estimate": approximate_mean,
                "actual_total_error": abs(target_value - approximate_mean),
                "actual_finite_mixture_error": abs(ideal_value - exact_mean),
                "external_synthetic_bound": synthetic_bias,
                "external_mixture_bound": external_mixture,
                "component_bound": component_bound,
                "external_certificate": synthetic_bias
                + external_mixture
                + component_bound,
                "provider_synthetic_bound": audit.bound,
                "provider_target_gap_bound": target_gap_bound,
                "provider_mixture_bound": provider_mixture,
                "provider_certificate": audit.bound
                + provider_mixture
                + component_bound,
            }
        )
    return records


def _trial_record(
    *,
    scenario: str,
    trial: int,
    trial_seed: int,
    target_value: float,
    ideal_value: float,
    exact_values: NDArray[np.float64],
    approximate_values: NDArray[np.float64],
    component_bounds: NDArray[np.float64],
    external_outcome: Any,
    provider_outcome: _ProviderOutcome,
    tolerance: float,
    checkpoints: list[int],
) -> dict[str, Any]:
    sample_count = external_outcome.sample_count
    exact_mean = float(np.mean(exact_values[:sample_count]))
    approximate_mean = float(np.mean(approximate_values[:sample_count]))
    actual_synthetic = abs(target_value - ideal_value)
    actual_finite = abs(ideal_value - exact_mean)
    actual_component = abs(exact_mean - approximate_mean)
    average_absolute_component = float(
        np.mean(np.abs(exact_values[:sample_count] - approximate_values[:sample_count]))
    )
    actual_total = abs(target_value - approximate_mean)
    provider_count = provider_outcome.sample_count
    provider_actual_total = abs(
        target_value - float(np.mean(approximate_values[:provider_count]))
    )
    fixed_budget_estimate = float(np.mean(approximate_values))
    fixed_budget_error = abs(target_value - fixed_budget_estimate)
    cumulative_estimates = np.cumsum(approximate_values)
    oracle_count = checkpoints[-1]
    oracle_stopped = False
    for checkpoint in checkpoints:
        checkpoint_error = abs(
            target_value - cumulative_estimates[checkpoint - 1] / checkpoint
        )
        if checkpoint_error <= tolerance:
            oracle_count = checkpoint
            oracle_stopped = True
            break
    oracle_estimate = float(cumulative_estimates[oracle_count - 1] / oracle_count)
    oracle_error = abs(target_value - oracle_estimate)
    return {
        "scenario": scenario,
        "trial": trial,
        "seed": trial_seed,
        "stopped": external_outcome.stopped,
        "sample_count": sample_count,
        "target_observable": target_value,
        "ideal_exact_observable": ideal_value,
        "estimate": approximate_mean,
        "actual_total_error": actual_total,
        "actual_synthetic_bias": actual_synthetic,
        "actual_finite_mixture_error": actual_finite,
        "actual_component_error": actual_component,
        "average_absolute_component_error": average_absolute_component,
        "actual_triangle_upper_bound": (
            actual_synthetic + actual_finite + average_absolute_component
        ),
        "bound_synthetic": external_outcome.certificate.synthetic_bias,
        "bound_finite_mixture": external_outcome.certificate.finite_mixture,
        "bound_component_laplace": external_outcome.certificate.component_laplace,
        "certificate": external_outcome.certificate.total,
        "irreducible_bound_floor": (
            external_outcome.certificate.synthetic_bias
            + external_outcome.certificate.component_laplace
        ),
        "covered": actual_total <= external_outcome.certificate.total + 1e-12,
        "certificate_slack": external_outcome.certificate.total - actual_total,
        "tightness_ratio": external_outcome.certificate.total
        / max(actual_total, 1e-12),
        "fixed_budget_sample_count": len(approximate_values),
        "fixed_budget_estimate": fixed_budget_estimate,
        "fixed_budget_actual_total_error": fixed_budget_error,
        "oracle_stopped": oracle_stopped,
        "oracle_sample_count": oracle_count,
        "oracle_estimate": oracle_estimate,
        "oracle_actual_total_error": oracle_error,
        "adaptive_to_oracle_sample_ratio": sample_count / oracle_count,
        "provider_stopped": provider_outcome.stopped,
        "provider_sample_count": provider_count,
        "provider_estimate": provider_outcome.estimate,
        "provider_actual_total_error": provider_actual_total,
        "provider_bound_synthetic": provider_outcome.certificate.synthetic_bias,
        "provider_bound_finite_mixture": provider_outcome.certificate.finite_mixture,
        "provider_bound_component_laplace": provider_outcome.certificate.component_laplace,
        "provider_certificate": provider_outcome.certificate.total,
        "provider_covered": provider_actual_total
        <= provider_outcome.certificate.total + 1e-12,
        "provider_bias_signed_estimate": provider_outcome.bias_estimate,
        "provider_bias_sampling_radius": provider_outcome.bias_sampling_radius,
        "provider_bias_augmented_laplace_bound": provider_outcome.bias_augmented_error,
        "provider_bias_downstream_laplace_bound": provider_outcome.bias_downstream_error,
        "provider_target_gap_bound": provider_outcome.target_gap_bound,
    }


def _spawn_trial_seeds(seed: int, count: int) -> list[np.random.SeedSequence]:
    if count < 1:
        raise ValueError("at least one trial seed is required")
    return np.random.SeedSequence(seed).spawn(count)


def _gaussian_mmd_audit(
    *,
    target_mean: float,
    target_variance: float,
    ideal_mean: float,
    ideal_variance: float,
    component_means: NDArray[np.float64],
    component_variance: float,
    alpha: float,
    bandwidth: float = 0.5,
    maximum_audit_components: int = 128,
) -> dict[str, float]:
    """Compute an exact RBF-MMD audit on a declared representative prefix."""
    audit_means = np.asarray(component_means[:maximum_audit_components], dtype=float)
    sample_count = len(audit_means)
    target_weights = np.ones(1)
    empirical_weights = np.full(sample_count, 1.0 / sample_count)
    target_means = np.asarray([target_mean])
    ideal_means = np.asarray([ideal_mean])
    empirical_means = audit_means
    target_variances = np.asarray([target_variance])
    ideal_variances = np.asarray([ideal_variance])
    empirical_variances = np.full(sample_count, component_variance)
    synthetic_mmd = rbf_mmd_between_scalar_gaussian_mixtures(
        target_weights,
        target_means,
        target_variances,
        target_weights,
        ideal_means,
        ideal_variances,
        bandwidth=bandwidth,
    )
    finite_mmd = rbf_mmd_between_scalar_gaussian_mixtures(
        target_weights,
        ideal_means,
        ideal_variances,
        empirical_weights,
        empirical_means,
        empirical_variances,
        bandwidth=bandwidth,
    )
    total_mmd = rbf_mmd_between_scalar_gaussian_mixtures(
        target_weights,
        target_means,
        target_variances,
        empirical_weights,
        empirical_means,
        empirical_variances,
        bandwidth=bandwidth,
    )
    finite_radius = mmd_mixture_radius(sample_count, alpha=alpha, adaptive=True)
    certificate = synthetic_mmd + finite_radius
    return {
        "mmd_bandwidth": bandwidth,
        "mmd_audit_sample_count": float(sample_count),
        "mmd_actual_synthetic": synthetic_mmd,
        "mmd_actual_finite_mixture": finite_mmd,
        "mmd_actual_component": 0.0,
        "mmd_actual_total": total_mmd,
        "mmd_bound_synthetic": synthetic_mmd,
        "mmd_bound_finite_mixture": finite_radius,
        "mmd_bound_component": 0.0,
        "mmd_certificate": certificate,
        "mmd_covered": float(total_mmd <= certificate + 1e-12),
        "mmd_triangle_slack": synthetic_mmd + finite_mmd - total_mmd,
    }


def _gaussian_tv_audit(
    *,
    config: GaussianExperimentConfig,
    component_means: NDArray[np.float64],
    alpha: float,
    maximum_audit_components: int = 128,
    grid_size: int = 2_049,
) -> dict[str, float]:
    """Evaluate the analytic TV certificate against a dense-grid reference."""
    audit_means = np.asarray(component_means[:maximum_audit_components], dtype=float)
    reference = build_gaussian_reference(config)
    metrics = gaussian_distribution_metrics(
        config, audit_means, grid_size=grid_size
    )
    finite_bound = gaussian_location_tv_mixture_radius(
        len(audit_means),
        component_variance=reference.component_variance,
        mean_variance=reference.component_mean_distribution.variance,
        alpha=alpha,
        adaptive=True,
    )
    certificate = min(1.0, reference.synthetic_total_variation + finite_bound)
    actual_total = metrics["total_total_variation_grid"]
    return {
        "tv_audit_sample_count": float(len(audit_means)),
        "tv_audit_grid_size": float(grid_size),
        "tv_actual_total_grid": actual_total,
        "tv_bound_synthetic": reference.synthetic_total_variation,
        "tv_bound_finite_mixture": finite_bound,
        "tv_bound_component": 0.0,
        "tv_certificate": certificate,
        "tv_covered_grid": float(actual_total <= certificate + 1e-12),
    }


def run_gaussian_trials(
    scenarios: Mapping[str, GaussianExperimentConfig] | None = None,
    *,
    trials: int = 1_000,
    max_components: int = 5_000,
    tolerance: float = 0.10,
    alpha: float = 0.05,
    minimum_components: int = 20,
    seed: int = 20260810,
    compute_distribution_metrics: bool = False,
) -> ExperimentResult:
    """Run deterministic Gaussian coverage and adaptive-stopping experiments."""
    scenarios = dict(scenarios or default_gaussian_scenarios())
    if trials < 1 or max_components < minimum_components:
        raise ValueError("invalid trial or component counts")
    checkpoints = _geometric_adaptive_checkpoints(
        minimum_components, max_components
    )
    trial_seeds = iter(_spawn_trial_seeds(seed, len(scenarios) * trials))
    records: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    reference_metrics: dict[str, dict[str, Any]] = {}
    for scenario_name, config in scenarios.items():
        reference = build_gaussian_reference(config)
        representative_means: NDArray[np.float64] | None = None
        quadrature_check_means: NDArray[np.float64] | None = None
        quadrature_check_augmented_means: NDArray[np.float64] | None = None
        representative_mmd_audit: dict[str, float] | None = None
        representative_count = max_components
        for trial in range(trials):
            seed_sequence = next(trial_seeds)
            trial_seed = int(seed_sequence.generate_state(1, dtype=np.uint64)[0])
            rng = np.random.default_rng(seed_sequence)
            draws = sample_gaussian_components(config, max_components, rng)
            external = adaptive_certificate_path(
                draws.laplace_observable_values,
                draws.component_observable_bounds,
                synthetic_bias_bound=reference.synthetic_observable_bias,
                tolerance=tolerance,
                alpha=alpha,
                minimum_components=minimum_components,
                checkpoints=checkpoints,
            )
            provider = _provider_adaptive_path(
                draws.augmented_laplace_observable_values,
                draws.laplace_observable_values,
                draws.augmented_observable_bounds,
                draws.component_observable_bounds,
                tolerance=tolerance,
                alpha=alpha,
                minimum_components=minimum_components,
                checkpoints=checkpoints,
                target_gap_bound=0.0,
            )
            record = _trial_record(
                scenario=scenario_name,
                trial=trial,
                trial_seed=trial_seed,
                target_value=reference.target_observable,
                ideal_value=reference.ideal_exact_observable,
                exact_values=draws.exact_observable_values,
                approximate_values=draws.laplace_observable_values,
                component_bounds=draws.component_observable_bounds,
                external_outcome=external,
                provider_outcome=provider,
                tolerance=tolerance,
                checkpoints=checkpoints,
            )
            if compute_distribution_metrics:
                mmd_audit = _gaussian_mmd_audit(
                    target_mean=reference.target.mean,
                    target_variance=reference.target.variance,
                    ideal_mean=reference.ideal.mean,
                    ideal_variance=reference.ideal.variance,
                    component_means=draws.component_means,
                    component_variance=reference.component_variance,
                    alpha=alpha,
                )
                record.update(mmd_audit)
                record.update(
                    _gaussian_tv_audit(
                        config=config,
                        component_means=draws.component_means,
                        alpha=alpha,
                    )
                )
                if trial == 0:
                    representative_mmd_audit = mmd_audit
            records.append(record)
            if trial == 0:
                representative_count = external.sample_count
                representative_means = draws.component_means[:representative_count]
                quadrature_check_means = draws.component_means
                quadrature_check_augmented_means = draws.augmented_component_means
                trajectories.extend(
                    _trajectory_records(
                        scenario=scenario_name,
                        exact_values=draws.exact_observable_values,
                        approximate_values=draws.laplace_observable_values,
                        component_bounds=draws.component_observable_bounds,
                        augmented_values=draws.augmented_laplace_observable_values,
                        augmented_bounds=draws.augmented_observable_bounds,
                        target_value=reference.target_observable,
                        ideal_value=reference.ideal_exact_observable,
                        synthetic_bias=reference.synthetic_observable_bias,
                        alpha=alpha,
                        external_count=external.sample_count,
                        provider_count=provider.sample_count,
                        checkpoints=checkpoints,
                        target_gap_bound=0.0,
                    )
                )
        metrics: dict[str, Any] = {
            "config": asdict(config),
            "target_observable": reference.target_observable,
            "ideal_exact_observable": reference.ideal_exact_observable,
            "synthetic_observable_bias": reference.synthetic_observable_bias,
            "synthetic_wasserstein_1_exact": reference.synthetic_wasserstein_1,
            "synthetic_total_variation_exact": reference.synthetic_total_variation,
            "representative_sample_count": representative_count,
            "representative_tv_finite_mixture_bound": (
                gaussian_location_tv_mixture_radius(
                    representative_count,
                    component_variance=reference.component_variance,
                    mean_variance=reference.component_mean_distribution.variance,
                    alpha=alpha,
                    adaptive=True,
                )
            ),
        }
        assert quadrature_check_means is not None
        assert quadrature_check_augmented_means is not None
        metrics["gauss_hermite_expectation_convergence"] = (
            gaussian_expectation_convergence_metrics(
                config,
                quadrature_check_means,
                quadrature_check_augmented_means,
            )
        )
        if compute_distribution_metrics and representative_means is not None:
            metrics.update(gaussian_distribution_metrics(config, representative_means))
            assert representative_mmd_audit is not None
            metrics.update(representative_mmd_audit)
        reference_metrics[scenario_name] = metrics
    return ExperimentResult(
        experiment="gaussian",
        settings={
            "trials": trials,
            "max_components": max_components,
            "tolerance": tolerance,
            "alpha": alpha,
            "minimum_components": minimum_components,
            "checkpoints": checkpoints,
            "seed": seed,
            "observable": "sigmoid(theta)",
            "observable_range": [0.0, 1.0],
            "observable_lipschitz_constant": 0.25,
            "provider_target_gap_bound": 0.0,
            "provider_target_gap_justification": (
                "provider and analyst share the benchmark joint target model"
            ),
        },
        trials=records,
        trajectories=trajectories,
        reference_metrics=reference_metrics,
    )


def run_logistic_trials(
    scenarios: Mapping[str, LogisticExperimentConfig] | None = None,
    *,
    trials: int = 1_000,
    max_components: int = 5_000,
    tolerance: float = 0.20,
    alpha: float = 0.05,
    minimum_components: int = 20,
    seed: int = 20260810,
    compute_distribution_metrics: bool = False,
) -> ExperimentResult:
    """Run exact-quadrature logistic coverage and failure-mode experiments."""
    scenarios = dict(scenarios or default_logistic_scenarios())
    if trials < 1 or max_components < minimum_components:
        raise ValueError("invalid trial or component counts")
    checkpoints = _geometric_adaptive_checkpoints(
        minimum_components, max_components
    )
    trial_seeds = iter(_spawn_trial_seeds(seed, len(scenarios) * trials))
    records: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    reference_metrics: dict[str, dict[str, Any]] = {}
    for scenario_name, config in scenarios.items():
        reference: LogisticReference = build_logistic_reference(config)
        representative_counts: NDArray[np.int64] | None = None
        representative_count = max_components
        for trial in range(trials):
            seed_sequence = next(trial_seeds)
            trial_seed = int(seed_sequence.generate_state(1, dtype=np.uint64)[0])
            rng = np.random.default_rng(seed_sequence)
            draws = sample_logistic_components(
                config, max_components, rng, reference=reference
            )
            external = adaptive_certificate_path(
                draws.laplace_observable_values,
                draws.component_observable_bounds,
                synthetic_bias_bound=reference.synthetic_observable_bias,
                tolerance=tolerance,
                alpha=alpha,
                minimum_components=minimum_components,
                checkpoints=checkpoints,
            )
            provider = _provider_adaptive_path(
                draws.augmented_laplace_observable_values,
                draws.laplace_observable_values,
                draws.augmented_observable_bounds,
                draws.component_observable_bounds,
                tolerance=tolerance,
                alpha=alpha,
                minimum_components=minimum_components,
                checkpoints=checkpoints,
                target_gap_bound=0.0,
            )
            records.append(
                _trial_record(
                    scenario=scenario_name,
                    trial=trial,
                    trial_seed=trial_seed,
                    target_value=reference.target.exact_observable,
                    ideal_value=reference.ideal_exact_observable,
                    exact_values=draws.exact_observable_values,
                    approximate_values=draws.laplace_observable_values,
                    component_bounds=draws.component_observable_bounds,
                    external_outcome=external,
                    provider_outcome=provider,
                    tolerance=tolerance,
                    checkpoints=checkpoints,
                )
            )
            if trial == 0:
                representative_count = external.sample_count
                representative_counts = draws.synthetic_successes[:representative_count]
                trajectories.extend(
                    _trajectory_records(
                        scenario=scenario_name,
                        exact_values=draws.exact_observable_values,
                        approximate_values=draws.laplace_observable_values,
                        component_bounds=draws.component_observable_bounds,
                        augmented_values=draws.augmented_laplace_observable_values,
                        augmented_bounds=draws.augmented_observable_bounds,
                        target_value=reference.target.exact_observable,
                        ideal_value=reference.ideal_exact_observable,
                        synthetic_bias=reference.synthetic_observable_bias,
                        alpha=alpha,
                        external_count=external.sample_count,
                        provider_count=provider.sample_count,
                        checkpoints=checkpoints,
                        target_gap_bound=0.0,
                    )
                )
        metrics = {
            "config": asdict(config),
            "target_observable": reference.target.exact_observable,
            "ideal_exact_observable": reference.ideal_exact_observable,
            "ideal_laplace_observable": reference.ideal_laplace_observable,
            "synthetic_observable_bias": reference.synthetic_observable_bias,
            "expected_absolute_component_error": reference.expected_absolute_component_error,
            "expected_transport_component_diagnostic": (
                reference.expected_transport_component_diagnostic
            ),
            "expected_kgb_total_variation_diagnostic": (
                reference.expected_kgb_total_variation_diagnostic
            ),
            "expected_component_diagnostic": reference.expected_component_diagnostic,
            "predictive_kgb_applied_probability": (
                reference.predictive_kgb_applied_probability
            ),
            "predictive_kgb_nontrivial_probability": (
                reference.predictive_kgb_nontrivial_probability
            ),
            "predictive_kgb_failure_state_masses": (
                _predictive_kgb_failure_state_masses(reference)
            ),
            "gauss_hermite_laplace_expectation_convergence": (
                logistic_laplace_expectation_convergence_metrics(reference)
            ),
            "predictive_mass_error": reference.predictive_mass_error,
            "maximum_normalizer_quadrature_error": max(
                summary.normalizer_quadrature_error
                for summary in (
                    reference.target,
                    *reference.component_summaries,
                    *reference.augmented_summaries,
                )
            ),
            "maximum_observable_quadrature_error": max(
                summary.observable_quadrature_error
                for summary in (
                    reference.target,
                    *reference.component_summaries,
                    *reference.augmented_summaries,
                )
            ),
            "representative_sample_count": representative_count,
        }
        if compute_distribution_metrics and representative_counts is not None:
            coarse_grid_metrics = logistic_distribution_metrics(
                config,
                representative_counts,
                reference=reference,
                grid_size=4_097,
            )
            fine_grid_metrics = logistic_distribution_metrics(
                config,
                representative_counts,
                reference=reference,
                grid_size=8_193,
            )
            resolution_deltas = {
                f"resolution_delta_{name}": abs(
                    float(fine_grid_metrics[name]) - float(coarse_grid_metrics[name])
                )
                for name in fine_grid_metrics
                if name.endswith("_grid")
            }
            metrics.update(fine_grid_metrics)
            metrics.update(resolution_deltas)
            metrics["maximum_grid_resolution_delta"] = max(
                resolution_deltas.values(), default=0.0
            )
        reference_metrics[scenario_name] = metrics
    return ExperimentResult(
        experiment="logistic",
        settings={
            "trials": trials,
            "max_components": max_components,
            "tolerance": tolerance,
            "alpha": alpha,
            "minimum_components": minimum_components,
            "checkpoints": checkpoints,
            "seed": seed,
            "observable": "sigmoid(theta)",
            "observable_range": [0.0, 1.0],
            "observable_lipschitz_constant": 0.25,
            "provider_target_gap_bound": 0.0,
            "provider_target_gap_justification": (
                "provider and analyst share the benchmark joint target model"
            ),
        },
        trials=records,
        trajectories=trajectories,
        reference_metrics=reference_metrics,
    )


def _percentile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), probability))


def wilson_interval(
    successes: int, trials: int, *, z_value: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial proportion."""
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("successes must lie between zero and a positive trial count")
    if not np.isfinite(z_value) or z_value <= 0.0:
        raise ValueError("z_value must be finite and positive")
    proportion = successes / trials
    denominator = 1.0 + z_value**2 / trials
    centre = (proportion + z_value**2 / (2.0 * trials)) / denominator
    half_width = (
        z_value
        * np.sqrt(
            proportion * (1.0 - proportion) / trials
            + z_value**2 / (4.0 * trials**2)
        )
        / denominator
    )
    return float(max(0.0, centre - half_width)), float(min(1.0, centre + half_width))


def _summarise_trials(result: ExperimentResult) -> dict[str, Any]:
    scenario_summaries: dict[str, dict[str, Any]] = {}
    scenario_names = sorted({str(record["scenario"]) for record in result.trials})
    for scenario in scenario_names:
        records = [record for record in result.trials if record["scenario"] == scenario]
        sample_counts = [float(record["sample_count"]) for record in records]
        tightness = [float(record["tightness_ratio"]) for record in records]
        coverage_successes = sum(bool(record["covered"]) for record in records)
        provider_coverage_successes = sum(
            bool(record["provider_covered"]) for record in records
        )
        coverage_interval = wilson_interval(coverage_successes, len(records))
        provider_coverage_interval = wilson_interval(
            provider_coverage_successes, len(records)
        )
        scenario_summaries[scenario] = {
            "trial_count": len(records),
            "coverage_successes": coverage_successes,
            "coverage_rate": coverage_successes / len(records),
            "coverage_wilson_95": list(coverage_interval),
            "provider_coverage_successes": provider_coverage_successes,
            "provider_coverage_rate": provider_coverage_successes / len(records),
            "provider_coverage_wilson_95": list(provider_coverage_interval),
            "stop_rate": mean(float(record["stopped"]) for record in records),
            "provider_stop_rate": mean(
                float(record["provider_stopped"]) for record in records
            ),
            "provider_mean_sample_count": mean(
                float(record["provider_sample_count"]) for record in records
            ),
            "mean_sample_count": mean(sample_counts),
            "median_sample_count": median(sample_counts),
            "p90_sample_count": _percentile(sample_counts, 0.9),
            "mean_actual_total_error": mean(
                float(record["actual_total_error"]) for record in records
            ),
            "mean_certificate": mean(
                float(record["certificate"]) for record in records
            ),
            "median_tightness_ratio": median(tightness),
            "mean_irreducible_bound_floor": mean(
                float(record["irreducible_bound_floor"]) for record in records
            ),
            "fixed_budget_mean_actual_total_error": mean(
                float(record["fixed_budget_actual_total_error"])
                for record in records
            ),
            "oracle_stop_rate": mean(
                float(record["oracle_stopped"]) for record in records
            ),
            "oracle_mean_sample_count": mean(
                float(record["oracle_sample_count"]) for record in records
            ),
            "mean_adaptive_to_oracle_sample_ratio": mean(
                float(record["adaptive_to_oracle_sample_ratio"])
                for record in records
            ),
        }
        if "mmd_covered" in records[0]:
            mmd_coverage_successes = sum(
                bool(record["mmd_covered"]) for record in records
            )
            scenario_summaries[scenario].update(
                {
                    "mmd_coverage_successes": mmd_coverage_successes,
                    "mmd_coverage_rate": mmd_coverage_successes / len(records),
                    "mmd_coverage_wilson_95": list(
                        wilson_interval(mmd_coverage_successes, len(records))
                    ),
                    "mean_mmd_actual_total": mean(
                        float(record["mmd_actual_total"]) for record in records
                    ),
                    "mean_mmd_certificate": mean(
                        float(record["mmd_certificate"]) for record in records
                    ),
                }
            )
        if "tv_covered_grid" in records[0]:
            tv_coverage_successes = sum(
                bool(record["tv_covered_grid"]) for record in records
            )
            scenario_summaries[scenario].update(
                {
                    "tv_grid_coverage_successes": tv_coverage_successes,
                    "tv_grid_coverage_rate": tv_coverage_successes / len(records),
                    "tv_grid_coverage_wilson_95": list(
                        wilson_interval(tv_coverage_successes, len(records))
                    ),
                    "mean_tv_actual_total_grid": mean(
                        float(record["tv_actual_total_grid"]) for record in records
                    ),
                    "mean_tv_certificate": mean(
                        float(record["tv_certificate"]) for record in records
                    ),
                }
            )
    return {
        "schema_version": 1,
        "experiment": result.experiment,
        "guarantee_scope": (
            "finite-sample high-probability bound for the declared bounded "
            "observable; grid W1/TV values are reference diagnostics"
        ),
        "settings": result.settings,
        "scenarios": scenario_summaries,
        "reference_metrics": result.reference_metrics,
    }


def _fieldnames(records: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for record in records:
        for name in record:
            if name not in names:
                names.append(name)
    return names


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("cannot write an empty raw-result table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=_fieldnames(records),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)


def write_experiment_outputs(
    result: ExperimentResult, output_directory: str | Path, *, prefix: str | None = None
) -> dict[str, Path]:
    """Write raw per-trial CSV, trajectory CSV, and a machine-readable summary."""
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    stem = prefix or result.experiment
    paths = {
        "trials_csv": output_path / f"{stem}_trials.csv",
        "trajectories_csv": output_path / f"{stem}_trajectories.csv",
        "summary_json": output_path / f"{stem}_summary.json",
    }
    _write_csv(paths["trials_csv"], result.trials)
    _write_csv(paths["trajectories_csv"], result.trajectories)
    with paths["summary_json"].open("w", encoding="utf-8") as handle:
        json.dump(_summarise_trials(result), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return paths
