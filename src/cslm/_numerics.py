"""Small numerical helpers shared by the benchmark models."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid


def normal_expectation(
    mean: float,
    variance: float,
    function: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    quadrature_order: int = 64,
) -> float:
    """Integrate ``function`` under a scalar normal using Gauss--Hermite nodes."""
    if variance < 0.0 or not np.isfinite(variance):
        raise ValueError("variance must be finite and nonnegative")
    if quadrature_order < 2:
        raise ValueError("quadrature_order must be at least two")
    if variance == 0.0:
        return float(np.asarray(function(np.asarray([mean])))[0])
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
    locations = mean + np.sqrt(2.0 * variance) * nodes
    values = np.asarray(function(locations), dtype=float)
    return float(np.dot(weights, values) / np.sqrt(np.pi))


def normal_density(
    grid: NDArray[np.float64], mean: float, variance: float
) -> NDArray[np.float64]:
    """Evaluate a scalar normal density."""
    if variance <= 0.0:
        raise ValueError("variance must be positive")
    standardised = (grid - mean) / np.sqrt(variance)
    return np.exp(-0.5 * standardised**2) / np.sqrt(2.0 * np.pi * variance)


def normalise_grid_density(
    grid: NDArray[np.float64], density: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Normalise a nonnegative density represented on an increasing grid."""
    if grid.ndim != 1 or density.shape != grid.shape or len(grid) < 2:
        raise ValueError("grid and density must be matching one-dimensional arrays")
    if np.any(np.diff(grid) <= 0.0) or np.any(density < 0.0):
        raise ValueError("grid must increase and density must be nonnegative")
    mass = float(trapezoid(density, grid))
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("density has no finite positive mass on the grid")
    return density / mass


def grid_probability_distances(
    grid: NDArray[np.float64],
    first_density: NDArray[np.float64],
    second_density: NDArray[np.float64],
) -> dict[str, float]:
    """Approximate one-dimensional W1 and TV distances on a common grid.

    These values are reference diagnostics, not certified numerical bounds.  The
    caller is responsible for checking grid truncation and resolution.
    """
    first = normalise_grid_density(grid, first_density)
    second = normalise_grid_density(grid, second_density)
    increments = np.diff(grid)
    cdf_difference = np.empty_like(grid)
    cdf_difference[0] = 0.0
    trapezoids = 0.5 * (
        (first[:-1] - second[:-1]) + (first[1:] - second[1:])
    ) * increments
    cdf_difference[1:] = np.cumsum(trapezoids)
    return {
        "wasserstein_1": float(trapezoid(np.abs(cdf_difference), grid)),
        "total_variation": float(0.5 * trapezoid(np.abs(first - second), grid)),
    }
