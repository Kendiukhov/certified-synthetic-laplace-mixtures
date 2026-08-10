import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from cslm.kgb import (
    KGBFailureReason,
    LOGISTIC_THIRD_DERIVATIVE_MAX,
    logistic_theorem17_tv_bound,
)


def _high_accuracy_posterior_laplace_tv(
    *,
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
    posterior_mode: float,
    laplace_variance: float,
) -> float:
    """Numerically integrate TV, splitting at density intersections."""

    def log_kernel(theta: float) -> float:
        return (
            -0.5 * ((theta - prior_mean) / prior_sd) ** 2
            + successes * theta
            - sample_size * float(np.logaddexp(0.0, theta))
        )

    log_at_mode = log_kernel(posterior_mode)
    scaled_mass, mass_error = quad(
        lambda theta: math.exp(log_kernel(theta) - log_at_mode),
        -np.inf,
        np.inf,
        epsabs=2e-13,
        epsrel=2e-13,
        limit=500,
    )
    assert mass_error < 2e-10
    log_normalizer = log_at_mode + math.log(scaled_mass)
    log_laplace_constant = -0.5 * math.log(
        2.0 * math.pi * laplace_variance
    )

    def density_difference(theta: float) -> float:
        log_posterior = log_kernel(theta) - log_normalizer
        log_laplace = (
            log_laplace_constant
            - 0.5 * (theta - posterior_mode) ** 2 / laplace_variance
        )
        return math.exp(log_posterior) - math.exp(log_laplace)

    search_scale = max(
        prior_sd,
        math.sqrt(laplace_variance),
        abs(posterior_mode - prior_mean),
        1.0,
    )
    search_lower = min(posterior_mode, prior_mean) - 16.0 * search_scale
    search_upper = max(posterior_mode, prior_mean) + 16.0 * search_scale
    search_grid = np.linspace(search_lower, search_upper, 6001)
    differences = np.asarray(
        [density_difference(theta) for theta in search_grid]
    )
    crossing_indices = np.flatnonzero(differences[:-1] * differences[1:] < 0.0)
    crossings = [
        brentq(
            density_difference,
            float(search_grid[index]),
            float(search_grid[index + 1]),
            xtol=1e-14,
        )
        for index in crossing_indices
    ]
    intervals = [-np.inf, *crossings, np.inf]
    absolute_integral = 0.0
    absolute_error = 0.0
    for lower, upper in zip(intervals[:-1], intervals[1:]):
        value, error = quad(
            lambda theta: abs(density_difference(theta)),
            lower,
            upper,
            epsabs=3e-13,
            epsrel=3e-13,
            limit=500,
        )
        absolute_integral += value
        absolute_error += error
    assert absolute_error < 2e-9
    return 0.5 * absolute_integral


def test_global_logistic_third_derivative_constant_is_exact() -> None:
    probabilities = (3.0 - math.sqrt(3.0)) / 6.0, (
        3.0 + math.sqrt(3.0)
    ) / 6.0
    attained = max(
        abs(probability * (1.0 - probability) * (1.0 - 2.0 * probability))
        for probability in probabilities
    )
    assert LOGISTIC_THIRD_DERIVATIVE_MAX == pytest.approx(attained, abs=1e-16)


def test_each_valid_candidate_checks_all_six_assumptions() -> None:
    result = logistic_theorem17_tv_bound(
        sample_size=100,
        successes=25,
        prior_mean=-0.3,
        prior_sd=1.5,
        delta_grid=(0.5, 0.75, 1.0),
        delta_bar_grid=(0.75, 1.0, 1.5),
    )
    assert result.theorem17_applied
    valid = [assessment for assessment in result.assessments if assessment.valid]
    assert valid
    for assessment in valid:
        assert [check.number for check in assessment.checks] == [1, 2, 3, 4, 5, 6]
        assert all(check.passed for check in assessment.checks)
        assert assessment.failure_reasons == ()
        assert assessment.terms is not None
        assert math.isfinite(assessment.tv_bound)
        assert 0.0 <= assessment.tv_bound <= 1.0


def test_small_declared_radii_fail_with_named_assumption_reasons() -> None:
    result = logistic_theorem17_tv_bound(
        sample_size=30,
        successes=12,
        prior_sd=2.0,
        delta_grid=(1e-5,),
        delta_bar_grid=(1e-5,),
    )
    assert not result.theorem17_applied
    assert result.tv_bound == 1.0
    assert result.failure_reasons == (KGBFailureReason.NO_VALID_RADIUS_PAIR,)
    candidate = result.assessments[0]
    assert KGBFailureReason.ASSUMPTION_4_MAP_NEIGHBORHOOD in candidate.failure_reasons
    assert KGBFailureReason.ASSUMPTION_4_MLE_NEIGHBORHOOD in candidate.failure_reasons


def test_local_term_uses_the_typeset_radical_scopes() -> None:
    result = logistic_theorem17_tv_bound(
        sample_size=100,
        successes=50,
        prior_mean=0.0,
        prior_sd=0.1,
    )
    assert result.theorem17_applied
    assert result.j_bar is not None and result.j_bar > 1.0
    assert result.selected is not None and result.selected.terms is not None
    selected = result.selected
    assert selected.d_bar is not None
    expected = (
        math.sqrt(3.0 / result.j_bar)
        * LOGISTIC_THIRD_DERIVATIVE_MAX
        / (
            4.0
            * math.sqrt(
                (
                    result.j_bar
                    - selected.delta_bar * LOGISTIC_THIRD_DERIVATIVE_MAX
                )
                * (1.0 - selected.d_bar)
            )
            * math.sqrt(result.sample_size)
        )
    )
    assert selected.terms.local_laplace == pytest.approx(expected, rel=2e-15)


@pytest.mark.parametrize(
    ("successes", "reason"),
    [
        (0, KGBFailureReason.ALL_FAILURES_NO_FINITE_MLE),
        (12, KGBFailureReason.ALL_SUCCESSES_NO_FINITE_MLE),
    ],
)
def test_boundary_counts_report_nonfinite_mle(
    successes: int, reason: KGBFailureReason
) -> None:
    result = logistic_theorem17_tv_bound(sample_size=12, successes=successes)
    assert not result.theorem17_applied
    assert result.tv_bound == 1.0
    assert result.failure_reasons == (reason,)
    assert result.mle is None


@pytest.mark.parametrize(
    ("sample_size", "successes", "prior_mean", "prior_sd"),
    [
        (20, 10, 0.0, 1.0),
        (30, 15, 0.0, 2.0),
        (50, 25, 0.0, 1.0),
        (100, 50, 0.0, 2.0),
        (100, 20, 0.0, 2.0),
        (100, 80, 0.5, 1.5),
        (250, 70, -0.5, 3.0),
        (1_000, 500, 0.0, 2.0),
        (40, 5, 1.0, 0.7),
        (40, 35, -1.0, 2.5),
        # These strong-prior cases have J_bar > 1. They detect an erroneous
        # scalar transcription with J_bar^{-1}, rather than J_bar^{-1/2}, in
        # the local term of Theorem 17.
        (100, 50, 0.0, 0.1),
        (100, 50, 0.0, 0.075),
    ],
)
def test_theorem_bound_dominates_high_accuracy_numerical_tv(
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> None:
    result = logistic_theorem17_tv_bound(
        sample_size=sample_size,
        successes=successes,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
    )
    assert result.theorem17_applied
    if prior_sd in (0.1, 0.075):
        assert result.j_bar is not None and result.j_bar > 1.0
    assert result.map is not None
    assert result.laplace_variance is not None
    numerical_tv = _high_accuracy_posterior_laplace_tv(
        sample_size=sample_size,
        successes=successes,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        posterior_mode=result.map,
        laplace_variance=result.laplace_variance,
    )
    assert result.tv_bound + 2e-10 >= numerical_tv
    # The selected pair minimizes the uncapped theorem sum, so testing it also
    # checks the smallest of every returned valid candidate bound.
    assert result.selected is not None
    selected_log_bound = result.selected.terms.log_uncapped_bound
    for assessment in result.assessments:
        if assessment.valid:
            assert assessment.terms is not None
            assert assessment.terms.log_uncapped_bound + 1e-14 >= selected_log_bound


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_size": 0, "successes": 0},
        {"sample_size": 10, "successes": 11},
        {"sample_size": 10, "successes": 5, "prior_mean": math.inf},
        {"sample_size": 10, "successes": 5, "prior_sd": 0.0},
        {"sample_size": 10, "successes": 5, "delta_grid": ()},
        {"sample_size": 10, "successes": 5, "delta_bar_grid": (math.nan,)},
    ],
)
def test_invalid_inputs_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        logistic_theorem17_tv_bound(**kwargs)
