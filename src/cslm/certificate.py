"""Finite-sample certificates for bounded posterior observables.

The central guarantee is intentionally for one declared observable ``f``.  If
``f`` takes values in ``[a, b]``, the empirical mixture term admits an exact
finite-sample Hoeffding bound.  Polynomial alpha spending makes that bound hold
simultaneously at every sample size, so it remains valid at a data-dependent
stopping time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_probability(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")


def allocated_failure_probability(sample_count: int, alpha: float) -> float:
    """Return ``6 alpha / (pi^2 m^2)``, whose sum over ``m`` is ``alpha``."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    _validate_probability(alpha)
    return float(6.0 * alpha / (np.pi**2 * sample_count**2))


def hoeffding_radius(
    sample_count: int,
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    alpha: float = 0.05,
    adaptive: bool = True,
    look_index: int | None = None,
) -> float:
    """Bound the error of a mean of iid variables in ``[lower, upper]``.

    With ``adaptive=True`` the radius is time-uniform by a union bound over the
    polynomial alpha-spending schedule.  The returned radius is capped by the
    deterministic range bound, which cannot weaken coverage.
    """
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    _validate_probability(alpha)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("upper must be finite and strictly larger than lower")
    if look_index is not None and look_index < 1:
        raise ValueError("look_index must be positive when supplied")
    spending_index = sample_count if look_index is None else look_index
    failure_probability = (
        allocated_failure_probability(spending_index, alpha) if adaptive else alpha
    )
    width = upper - lower
    radius = width * np.sqrt(
        np.log(2.0 / failure_probability) / (2.0 * sample_count)
    )
    return float(min(width, radius))


def observable_error_bound(
    *,
    lower: float,
    upper: float,
    lipschitz_constant: float | None = None,
    wasserstein_1_bound: float | None = None,
    total_variation_bound: float | None = None,
) -> float:
    """Convert distributional diagnostics into an error bound for ``E[f]``.

    For ``f in [a,b]`` with Lipschitz constant ``L``, this returns
    ``min(b-a, (b-a) TV, L W1)`` over the diagnostics that are available.  The
    first term is the always-valid trivial bound.
    """
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("upper must be finite and strictly larger than lower")
    candidates = [upper - lower]
    if total_variation_bound is not None:
        if not np.isfinite(total_variation_bound) or total_variation_bound < 0.0:
            raise ValueError("total_variation_bound must be finite and nonnegative")
        candidates.append((upper - lower) * total_variation_bound)
    if wasserstein_1_bound is not None:
        if not np.isfinite(wasserstein_1_bound) or wasserstein_1_bound < 0.0:
            raise ValueError("wasserstein_1_bound must be finite and nonnegative")
        if lipschitz_constant is None:
            raise ValueError("a Lipschitz constant is required with a W1 bound")
        if not np.isfinite(lipschitz_constant) or lipschitz_constant < 0.0:
            raise ValueError("lipschitz_constant must be finite and nonnegative")
        candidates.append(lipschitz_constant * wasserstein_1_bound)
    return float(min(candidates))


@dataclass(frozen=True)
class CertificateTerms:
    """The three nonnegative terms in the observable certificate."""

    synthetic_bias: float
    finite_mixture: float
    component_laplace: float

    def __post_init__(self) -> None:
        values = (self.synthetic_bias, self.finite_mixture, self.component_laplace)
        if any(not np.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("certificate terms must be finite and nonnegative")

    @property
    def total(self) -> float:
        return self.synthetic_bias + self.finite_mixture + self.component_laplace


@dataclass(frozen=True)
class AdaptiveCertificateOutcome:
    """Result of applying the adaptive mixture-size rule."""

    stopped: bool
    sample_count: int
    look_index: int
    estimate: float
    average_component_bound: float
    certificate: CertificateTerms


def adaptive_certificate_path(
    approximate_values: ArrayLike,
    component_observable_bounds: ArrayLike,
    *,
    synthetic_bias_bound: float,
    tolerance: float,
    lower: float = 0.0,
    upper: float = 1.0,
    alpha: float = 0.05,
    minimum_components: int = 1,
    checkpoints: ArrayLike | None = None,
) -> AdaptiveCertificateOutcome:
    """Stop at the first ``m`` whose time-uniform certificate meets tolerance.

    The supplied synthesis and component bounds are treated as simultaneously
    valid deterministic inputs conditional on the released provider state. If
    either comes from a randomized audit, its failure probability must be
    allocated separately; ``alpha`` here is spent entirely on mixture error.
    """
    values = np.asarray(approximate_values, dtype=float)
    bounds = np.asarray(component_observable_bounds, dtype=float)
    if values.ndim != 1 or bounds.shape != values.shape or len(values) == 0:
        raise ValueError("values and bounds must be matching nonempty vectors")
    if np.any(~np.isfinite(values)) or np.any(values < lower) or np.any(values > upper):
        raise ValueError("approximate values must be finite and in [lower, upper]")
    if np.any(~np.isfinite(bounds)) or np.any(bounds < 0.0):
        raise ValueError("component bounds must be finite and nonnegative")
    if not np.isfinite(synthetic_bias_bound) or synthetic_bias_bound < 0.0:
        raise ValueError("synthetic_bias_bound must be finite and nonnegative")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if minimum_components < 1 or minimum_components > len(values):
        raise ValueError("minimum_components is outside the supplied path")

    if checkpoints is None:
        checked_counts = np.arange(minimum_components, len(values) + 1, dtype=int)
        # With every-m checking, spending at sample count m preserves the
        # historical schedule even when minimum_components is larger than one.
        look_indices = checked_counts.copy()
    else:
        raw_checkpoints = np.asarray(checkpoints)
        if raw_checkpoints.ndim != 1 or len(raw_checkpoints) == 0:
            raise ValueError("checkpoints must be a nonempty vector")
        if np.any(raw_checkpoints != np.floor(raw_checkpoints)):
            raise ValueError("checkpoints must contain integers")
        checked_counts = raw_checkpoints.astype(int)
        if (
            np.any(np.diff(checked_counts) <= 0)
            or checked_counts[0] < minimum_components
            or checked_counts[-1] > len(values)
        ):
            raise ValueError(
                "checkpoints must increase strictly inside the supplied path"
            )
        look_indices = np.arange(1, len(checked_counts) + 1, dtype=int)

    cumulative_values = np.cumsum(values)
    cumulative_bounds = np.cumsum(bounds)
    selected_count = int(checked_counts[-1])
    selected_look_index = int(look_indices[-1])
    stopped = False
    for sample_count, look_index in zip(checked_counts, look_indices, strict=True):
        mixture_radius = hoeffding_radius(
            int(sample_count),
            lower=lower,
            upper=upper,
            alpha=alpha,
            adaptive=True,
            look_index=int(look_index),
        )
        component_bound = float(cumulative_bounds[sample_count - 1] / sample_count)
        if synthetic_bias_bound + mixture_radius + component_bound <= tolerance:
            selected_count = int(sample_count)
            selected_look_index = int(look_index)
            stopped = True
            break

    mixture_radius = hoeffding_radius(
        selected_count,
        lower=lower,
        upper=upper,
        alpha=alpha,
        adaptive=True,
        look_index=selected_look_index,
    )
    average_component_bound = float(
        cumulative_bounds[selected_count - 1] / selected_count
    )
    return AdaptiveCertificateOutcome(
        stopped=stopped,
        sample_count=selected_count,
        look_index=selected_look_index,
        estimate=float(cumulative_values[selected_count - 1] / selected_count),
        average_component_bound=average_component_bound,
        certificate=CertificateTerms(
            synthetic_bias=synthetic_bias_bound,
            finite_mixture=mixture_radius,
            component_laplace=average_component_bound,
        ),
    )


@dataclass(frozen=True)
class ProviderBiasAudit:
    """Provider-assisted upper bound on the synthetic-data bias."""

    target_gap_bound: float
    estimated_difference: float
    sampling_radius: float
    average_augmented_error: float
    average_downstream_error: float
    raw_bound: float
    bound: float


def audit_provider_bias(
    augmented_approximate_values: ArrayLike,
    downstream_approximate_values: ArrayLike,
    augmented_observable_bounds: ArrayLike,
    downstream_observable_bounds: ArrayLike,
    *,
    target_gap_bound: float,
    lower: float,
    upper: float,
    alpha: float = 0.05,
    adaptive: bool = True,
    look_index: int | None = None,
) -> ProviderBiasAudit:
    """Audit synthetic bias using the provider's augmented posterior.

    The provider-model identity ``Pi_Z^S = E[Pi_{Z,S}^S | Z]`` implies

    ``Pi_Z^S f - E[Pi_S^A f] = E[Pi_{Z,S}^S f - Pi_S^A f]``.

    The difference of two ``[lower, upper]`` expectations lies in
    ``[-osc(f), osc(f)]``.  Laplace errors on both sides and a Hoeffding radius
    therefore give a computable high-probability bound on the provider-model
    discrepancy. ``target_gap_bound`` must separately bound
    ``|Pi_Z^A f - Pi_Z^S f|``; exact target congeniality sets it to zero.
    Capping by ``osc(f)`` uses only the deterministic range bound;
    ``raw_bound`` remains available.
    """
    augmented = np.asarray(augmented_approximate_values, dtype=float)
    downstream = np.asarray(downstream_approximate_values, dtype=float)
    augmented_bounds = np.asarray(augmented_observable_bounds, dtype=float)
    downstream_bounds = np.asarray(downstream_observable_bounds, dtype=float)
    arrays: tuple[NDArray[np.float64], ...] = (
        augmented,
        downstream,
        augmented_bounds,
        downstream_bounds,
    )
    if augmented.ndim != 1 or len(augmented) == 0:
        raise ValueError("audit arrays must be nonempty vectors")
    if any(array.shape != augmented.shape for array in arrays[1:]):
        raise ValueError("all audit arrays must have the same shape")
    if np.any(~np.isfinite(augmented)) or np.any(~np.isfinite(downstream)):
        raise ValueError("posterior expectations must be finite")
    if np.any(augmented < lower) or np.any(augmented > upper):
        raise ValueError("augmented expectations lie outside the observable range")
    if np.any(downstream < lower) or np.any(downstream > upper):
        raise ValueError("downstream expectations lie outside the observable range")
    if np.any(~np.isfinite(augmented_bounds)) or np.any(augmented_bounds < 0.0):
        raise ValueError("augmented bounds must be finite and nonnegative")
    if np.any(~np.isfinite(downstream_bounds)) or np.any(downstream_bounds < 0.0):
        raise ValueError("downstream bounds must be finite and nonnegative")
    if not np.isfinite(target_gap_bound) or target_gap_bound < 0.0:
        raise ValueError("target_gap_bound must be finite and nonnegative")

    oscillation = upper - lower
    effective_target_gap = float(min(oscillation, target_gap_bound))
    estimated_difference = float(np.mean(augmented - downstream))
    sampling_radius = hoeffding_radius(
        len(augmented),
        lower=-oscillation,
        upper=oscillation,
        alpha=alpha,
        adaptive=adaptive,
        look_index=look_index,
    )
    average_augmented_error = float(np.mean(augmented_bounds))
    average_downstream_error = float(np.mean(downstream_bounds))
    raw_bound = (
        effective_target_gap
        + abs(estimated_difference)
        + sampling_radius
        + average_augmented_error
        + average_downstream_error
    )
    return ProviderBiasAudit(
        target_gap_bound=effective_target_gap,
        estimated_difference=estimated_difference,
        sampling_radius=sampling_radius,
        average_augmented_error=average_augmented_error,
        average_downstream_error=average_downstream_error,
        raw_bound=raw_bound,
        bound=float(min(oscillation, raw_bound)),
    )
