"""Distribution-level certificates in bounded-kernel maximum mean discrepancy.

The generic finite-mixture radius is deliberately distribution free. Closed
forms for Gaussian RBF-kernel expectations make it possible to audit the bound
without posterior sampling in the conjugate experiments.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_probability(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")


def _failure_probability(sample_count: int, alpha: float, adaptive: bool) -> float:
    _validate_probability(alpha)
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if not adaptive:
        return alpha
    return float(6.0 * alpha / (np.pi**2 * sample_count**2))


def mmd_mixture_radius(
    sample_count: int,
    *,
    kernel_bound: float = 1.0,
    alpha: float = 0.05,
    adaptive: bool = True,
) -> float:
    """Return a high-probability radius for an empirical mixture in MMD.

    Suppose ``k(x,x) <= kernel_bound**2`` and ``P_1, ..., P_M`` are iid random
    probability measures. If ``P_bar = E[P_i]``, then the returned value bounds
    ``MMD_k(P_bar, M^{-1} sum_i P_i)``. With ``adaptive=True`` the bound holds
    simultaneously for every positive integer ``M`` by polynomial alpha
    spending, so it remains valid at the first-passing stopping time.

    The proof combines ``E ||mean(mu_i)-E mu_i|| <= kappa/sqrt(M)`` with
    McDiarmid's inequality. The result is capped by the deterministic MMD
    diameter ``2 * kernel_bound``.
    """
    if not np.isfinite(kernel_bound) or kernel_bound <= 0.0:
        raise ValueError("kernel_bound must be finite and positive")
    failure_probability = _failure_probability(sample_count, alpha, adaptive)
    radius = kernel_bound * (
        1.0 + np.sqrt(2.0 * np.log(1.0 / failure_probability))
    ) / np.sqrt(sample_count)
    return float(min(2.0 * kernel_bound, radius))


def component_mmd_bound(
    *,
    kernel_bound: float = 1.0,
    kernel_lipschitz: float | None = None,
    total_variation_bound: float | None = None,
    wasserstein_1_bound: float | None = None,
) -> float:
    """Translate component TV or W1 diagnostics into a bounded-kernel MMD bound.

    For a unit RKHS ball, point evaluation gives ``|f| <= kernel_bound`` and
    hence ``MMD <= 2 * kernel_bound * TV``. If every unit-ball function is
    ``kernel_lipschitz``-Lipschitz, Kantorovich duality also gives
    ``MMD <= kernel_lipschitz * W1``. For the unit-amplitude Gaussian RBF kernel
    with length scale ``ell``, ``kernel_bound=1`` and
    ``kernel_lipschitz=1/ell``.
    """
    if not np.isfinite(kernel_bound) or kernel_bound <= 0.0:
        raise ValueError("kernel_bound must be finite and positive")
    candidates = [2.0 * kernel_bound]
    if total_variation_bound is not None:
        if not np.isfinite(total_variation_bound) or total_variation_bound < 0.0:
            raise ValueError("total_variation_bound must be finite and nonnegative")
        candidates.append(2.0 * kernel_bound * total_variation_bound)
    if wasserstein_1_bound is not None:
        if not np.isfinite(wasserstein_1_bound) or wasserstein_1_bound < 0.0:
            raise ValueError("wasserstein_1_bound must be finite and nonnegative")
        if kernel_lipschitz is None:
            raise ValueError("kernel_lipschitz is required with a W1 bound")
        if not np.isfinite(kernel_lipschitz) or kernel_lipschitz < 0.0:
            raise ValueError("kernel_lipschitz must be finite and nonnegative")
        candidates.append(kernel_lipschitz * wasserstein_1_bound)
    return float(min(candidates))


def provider_mmd_bias_bound(
    *,
    empirical_augmented_to_downstream_mmd: float,
    average_augmented_component_bound: float,
    average_downstream_component_bound: float,
    target_gap_bound: float,
    sample_count: int,
    kernel_bound: float = 1.0,
    alpha: float = 0.05,
    adaptive: bool = True,
) -> float:
    """Certify the MMD synthetic-bias term with an augmented-posterior audit.

    Let ``z_i`` be the difference between the exact provider-augmented and
    downstream kernel mean embeddings. Under the provider target/synthesis
    identity, ``||E z_i||`` is the provider-model discrepancy. The separately
    required ``target_gap_bound`` controls MMD between the analyst and provider
    targets; exact target congeniality sets it to zero. Each
    ``||z_i|| <= 2*kappa``. The empirical MMD is the norm of the corresponding
    average difference for the Laplace components; the two average component
    bounds account for replacing exact embeddings. A Hilbert-valued
    bounded-difference radius controls the remaining sampling error,
    simultaneously over sample sizes when requested.
    """
    supplied = (
        empirical_augmented_to_downstream_mmd,
        average_augmented_component_bound,
        average_downstream_component_bound,
        target_gap_bound,
    )
    if any(not np.isfinite(value) or value < 0.0 for value in supplied):
        raise ValueError("empirical MMD and component bounds must be nonnegative")
    if not np.isfinite(kernel_bound) or kernel_bound <= 0.0:
        raise ValueError("kernel_bound must be finite and positive")
    failure_probability = _failure_probability(sample_count, alpha, adaptive)
    sampling_radius = 2.0 * kernel_bound * (
        1.0 + np.sqrt(2.0 * np.log(1.0 / failure_probability))
    ) / np.sqrt(sample_count)
    raw_bound = (
        target_gap_bound
        + empirical_augmented_to_downstream_mmd
        + average_augmented_component_bound
        + average_downstream_component_bound
        + sampling_radius
    )
    return float(min(2.0 * kernel_bound, raw_bound))


def _as_mean(mean: ArrayLike) -> NDArray[np.float64]:
    vector = np.atleast_1d(np.asarray(mean, dtype=float))
    if vector.ndim != 1 or np.any(~np.isfinite(vector)):
        raise ValueError("a Gaussian mean must be a finite vector")
    return vector


def _as_covariance(covariance: ArrayLike, dimension: int) -> NDArray[np.float64]:
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim == 0:
        matrix = np.eye(dimension) * float(matrix)
    elif matrix.ndim == 1:
        if len(matrix) != dimension:
            raise ValueError("a diagonal covariance has the wrong dimension")
        matrix = np.diag(matrix)
    if matrix.shape != (dimension, dimension) or np.any(~np.isfinite(matrix)):
        raise ValueError("a covariance must be a finite square matrix")
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
        raise ValueError("a covariance must be symmetric")
    if np.linalg.eigvalsh(matrix)[0] < -1e-12:
        raise ValueError("a covariance must be positive semidefinite")
    return matrix


def rbf_expectation_between_gaussians(
    first_mean: ArrayLike,
    first_covariance: ArrayLike,
    second_mean: ArrayLike,
    second_covariance: ArrayLike,
    *,
    bandwidth: float,
) -> float:
    """Compute ``E exp(-||X-Y||^2 / (2 bandwidth^2))`` exactly."""
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")
    first = _as_mean(first_mean)
    second = _as_mean(second_mean)
    if first.shape != second.shape:
        raise ValueError("Gaussian means must have the same dimension")
    dimension = len(first)
    first_cov = _as_covariance(first_covariance, dimension)
    second_cov = _as_covariance(second_covariance, dimension)
    scaled_sum = (first_cov + second_cov) / bandwidth**2
    system = np.eye(dimension) + scaled_sum
    sign, log_determinant = np.linalg.slogdet(system)
    if sign <= 0.0:
        raise ValueError("the RBF Gaussian expectation system is not positive definite")
    difference = first - second
    quadratic = float(
        difference @ np.linalg.solve(system, difference) / bandwidth**2
    )
    return float(np.exp(-0.5 * (log_determinant + quadratic)))


def rbf_mmd_between_gaussian_mixtures(
    first_weights: ArrayLike,
    first_means: Sequence[ArrayLike],
    first_covariances: Sequence[ArrayLike],
    second_weights: ArrayLike,
    second_means: Sequence[ArrayLike],
    second_covariances: Sequence[ArrayLike],
    *,
    bandwidth: float,
) -> float:
    """Compute RBF MMD between two finite mixtures of Gaussian measures."""
    weights_a = np.asarray(first_weights, dtype=float)
    weights_b = np.asarray(second_weights, dtype=float)
    if weights_a.ndim != 1 or weights_b.ndim != 1:
        raise ValueError("mixture weights must be vectors")
    if len(weights_a) != len(first_means) or len(weights_a) != len(first_covariances):
        raise ValueError("the first mixture arrays have inconsistent lengths")
    if len(weights_b) != len(second_means) or len(weights_b) != len(second_covariances):
        raise ValueError("the second mixture arrays have inconsistent lengths")
    for weights in (weights_a, weights_b):
        if len(weights) == 0 or np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("mixture weights must be finite and nonnegative")
        if not np.isclose(np.sum(weights), 1.0, atol=1e-12, rtol=1e-12):
            raise ValueError("mixture weights must sum to one")

    def gram_sum(
        left_weights: NDArray[np.float64],
        left_means: Sequence[ArrayLike],
        left_covariances: Sequence[ArrayLike],
        right_weights: NDArray[np.float64],
        right_means: Sequence[ArrayLike],
        right_covariances: Sequence[ArrayLike],
    ) -> float:
        total = 0.0
        for left_index, left_weight in enumerate(left_weights):
            for right_index, right_weight in enumerate(right_weights):
                total += left_weight * right_weight * rbf_expectation_between_gaussians(
                    left_means[left_index],
                    left_covariances[left_index],
                    right_means[right_index],
                    right_covariances[right_index],
                    bandwidth=bandwidth,
                )
        return float(total)

    self_a = gram_sum(
        weights_a,
        first_means,
        first_covariances,
        weights_a,
        first_means,
        first_covariances,
    )
    self_b = gram_sum(
        weights_b,
        second_means,
        second_covariances,
        weights_b,
        second_means,
        second_covariances,
    )
    cross = gram_sum(
        weights_a,
        first_means,
        first_covariances,
        weights_b,
        second_means,
        second_covariances,
    )
    squared_mmd = max(0.0, self_a + self_b - 2.0 * cross)
    return float(np.sqrt(squared_mmd))


def rbf_mmd_between_scalar_gaussian_mixtures(
    first_weights: ArrayLike,
    first_means: ArrayLike,
    first_variances: ArrayLike,
    second_weights: ArrayLike,
    second_means: ArrayLike,
    second_variances: ArrayLike,
    *,
    bandwidth: float,
) -> float:
    """Vectorized RBF MMD for one-dimensional Gaussian mixtures."""
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")

    def validated_mixture(
        weights: ArrayLike, means: ArrayLike, variances: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        mixture_weights = np.asarray(weights, dtype=float)
        mixture_means = np.asarray(means, dtype=float)
        mixture_variances = np.asarray(variances, dtype=float)
        if not (
            mixture_weights.ndim
            == mixture_means.ndim
            == mixture_variances.ndim
            == 1
        ):
            raise ValueError("scalar mixture inputs must be vectors")
        if not (
            len(mixture_weights)
            == len(mixture_means)
            == len(mixture_variances)
            > 0
        ):
            raise ValueError("scalar mixture inputs have inconsistent lengths")
        if (
            np.any(~np.isfinite(mixture_weights))
            or np.any(mixture_weights < 0.0)
            or not np.isclose(np.sum(mixture_weights), 1.0, atol=1e-12, rtol=1e-12)
        ):
            raise ValueError("mixture weights must be nonnegative and sum to one")
        if np.any(~np.isfinite(mixture_means)):
            raise ValueError("mixture means must be finite")
        if np.any(~np.isfinite(mixture_variances)) or np.any(
            mixture_variances < 0.0
        ):
            raise ValueError("mixture variances must be finite and nonnegative")
        return mixture_weights, mixture_means, mixture_variances

    weights_a, means_a, variances_a = validated_mixture(
        first_weights, first_means, first_variances
    )
    weights_b, means_b, variances_b = validated_mixture(
        second_weights, second_means, second_variances
    )

    def gram_sum(
        left_weights: NDArray[np.float64],
        left_means: NDArray[np.float64],
        left_variances: NDArray[np.float64],
        right_weights: NDArray[np.float64],
        right_means: NDArray[np.float64],
        right_variances: NDArray[np.float64],
    ) -> float:
        scaled_variance = (
            left_variances[:, None] + right_variances[None, :]
        ) / bandwidth**2
        scale = 1.0 + scaled_variance
        squared_difference = (left_means[:, None] - right_means[None, :]) ** 2
        kernel_expectations = np.exp(
            -0.5 * squared_difference / (bandwidth**2 * scale)
        ) / np.sqrt(scale)
        return float(left_weights @ kernel_expectations @ right_weights)

    self_a = gram_sum(
        weights_a, means_a, variances_a, weights_a, means_a, variances_a
    )
    self_b = gram_sum(
        weights_b, means_b, variances_b, weights_b, means_b, variances_b
    )
    cross = gram_sum(
        weights_a, means_a, variances_a, weights_b, means_b, variances_b
    )
    return float(np.sqrt(max(0.0, self_a + self_b - 2.0 * cross)))


def gaussian_location_tv_mixture_radius(
    sample_count: int,
    *,
    component_variance: float,
    mean_variance: float,
    dimension: int = 1,
    alpha: float = 0.05,
    adaptive: bool = True,
) -> float:
    """Specialized TV radius for iid isotropic Gaussian location components.

    If ``P_i = N(M_i, component_variance * I_d)`` and
    ``M_i ~ N(mu, mean_variance * I_d)``, then

    ``E TV(E[P_i], mean(P_i)) <= A / (2 sqrt(sample_count))``

    with ``A=((component_variance + 2*mean_variance) /
    component_variance)**(d/4)``. A bounded-difference upper tail and optional
    alpha spending yield the returned radius. The result is capped by the TV
    diameter one.
    """
    if not np.isfinite(component_variance) or component_variance <= 0.0:
        raise ValueError("component_variance must be finite and positive")
    if not np.isfinite(mean_variance) or mean_variance < 0.0:
        raise ValueError("mean_variance must be finite and nonnegative")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    failure_probability = _failure_probability(sample_count, alpha, adaptive)
    envelope = (
        (component_variance + 2.0 * mean_variance) / component_variance
    ) ** (dimension / 4.0)
    expectation_bound = envelope / (2.0 * np.sqrt(sample_count))
    deviation = np.sqrt(np.log(1.0 / failure_probability) / (2.0 * sample_count))
    return float(min(1.0, expectation_bound + deviation))
