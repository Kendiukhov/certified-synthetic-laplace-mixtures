"""Kasprzak--Giordano--Broderick Theorem 17 for scalar logistic data.

This module specializes the MAP-centric total-variation bound in Theorem 17 of
Kasprzak, Giordano, and Broderick (JMLR, 2025) to an intercept-only binomial
logistic likelihood and a Normal prior.  It deliberately uses only analytic
global derivative bounds and a finite, declared search over radii.  A failed
assumption is never silently converted into a nontrivial certificate.

The theorem is stated for ``sqrt(n) * (theta - MAP)``.  Total variation is
invariant under a common invertible affine transformation, so the returned
bound also applies on the original parameter scale to the posterior and
``Normal(MAP, 1 / (n * J_bar))``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp


# sup_x |sigma(x) (1-sigma(x)) (1-2 sigma(x))|.  For a Normal
# prior, this is both M_2 and bar{M}_2 because log(pi)''' = 0.
LOGISTIC_THIRD_DERIVATIVE_MAX = math.sqrt(3.0) / 18.0
_LOG_SMALLEST_POSITIVE_FLOAT = math.log(float(np.nextafter(0.0, 1.0)))

# These grids are part of the procedure, rather than the output of a continuous
# optimizer.  Callers may provide another finite grid, declared before the
# candidates are checked.  Every candidate is independently verified.
DEFAULT_DELTA_GRID: tuple[float, ...] = (
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
)
DEFAULT_DELTA_BAR_GRID: tuple[float, ...] = DEFAULT_DELTA_GRID


class KGBFailureReason(str, Enum):
    """Machine-readable reasons why Theorem 17 was not applied."""

    ALL_FAILURES_NO_FINITE_MLE = "all_failures_no_finite_mle"
    ALL_SUCCESSES_NO_FINITE_MLE = "all_successes_no_finite_mle"
    MAP_SOLVE_FAILED = "map_solve_failed"
    ASSUMPTION_2_CONSTANT_NONFINITE = "assumption_2_constant_nonfinite"
    ASSUMPTION_4_MAP_NEIGHBORHOOD = "assumption_4_map_neighborhood"
    ASSUMPTION_4_MLE_NEIGHBORHOOD = "assumption_4_mle_neighborhood"
    ASSUMPTION_5_LOCAL_CURVATURE = "assumption_5_local_curvature"
    ASSUMPTION_6_NONPOSITIVE_RADIUS = "assumption_6_nonpositive_radius"
    ASSUMPTION_6_SEPARATION_NONFINITE = "assumption_6_separation_nonfinite"
    THEOREM_TERMS_NONFINITE = "theorem_terms_nonfinite"
    NO_VALID_RADIUS_PAIR = "no_valid_radius_pair"


@dataclass(frozen=True)
class AssumptionCheck:
    """Result of checking one numbered assumption from the paper."""

    number: int
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class KGBTheorem17Terms:
    """The three nonnegative summands in Theorem 17.

    ``log_*`` values are retained because the untruncated terms can exceed the
    floating-point range.  The ordinary values saturate at ``sys.float_info.max``
    rather than becoming infinity.  ``log_uncapped_bound`` is the faithful
    log-scale representation of their sum.
    """

    local_laplace: float
    gaussian_tail: float
    likelihood_tail: float
    log_local_laplace: float
    log_gaussian_tail: float
    log_likelihood_tail: float
    log_uncapped_bound: float


@dataclass(frozen=True)
class KGBRadiusAssessment:
    """Independent Assumptions 1--6 audit for one radius pair."""

    delta: float
    delta_bar: float
    valid: bool
    checks: tuple[AssumptionCheck, ...]
    failure_reasons: tuple[KGBFailureReason, ...]
    log_m_hat_1: float | None = None
    kappa_bar: float | None = None
    d_bar: float | None = None
    d_hat_p: float | None = None
    terms: KGBTheorem17Terms | None = None
    tv_bound: float = 1.0


@dataclass(frozen=True)
class KGBLogisticTVResult:
    """Result of the finite candidate search.

    ``tv_bound`` is always a valid original-scale bound.  It is the trivial
    bound one when ``theorem17_applied`` is false; callers must inspect that
    flag before describing the output as a Theorem 17 certificate.
    """

    sample_size: int
    successes: int
    prior_mean: float
    prior_sd: float
    theorem17_applied: bool
    tv_bound: float
    mle: float | None
    map: float | None
    laplace_variance: float | None
    j_hat: float | None
    j_bar: float | None
    selected: KGBRadiusAssessment | None
    assessments: tuple[KGBRadiusAssessment, ...]
    failure_reasons: tuple[KGBFailureReason, ...]


def _validate_inputs(
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> None:
    if isinstance(sample_size, bool) or not isinstance(sample_size, (int, np.integer)):
        raise TypeError("sample_size must be an integer")
    if isinstance(successes, bool) or not isinstance(successes, (int, np.integer)):
        raise TypeError("successes must be an integer")
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if not 0 <= successes <= sample_size:
        raise ValueError("successes must lie between zero and sample_size")
    if not math.isfinite(float(prior_mean)):
        raise ValueError("prior_mean must be finite")
    if not math.isfinite(float(prior_sd)) or prior_sd <= 0.0:
        raise ValueError("prior_sd must be finite and positive")
    if not math.isfinite(float(sample_size)):
        raise ValueError("sample_size is too large for floating-point evaluation")
    if sample_size > 2**53:
        raise ValueError("sample_size exceeds exact integer resolution in float64")


def _validate_grid(name: str, grid: Sequence[float]) -> tuple[float, ...]:
    try:
        values = tuple(float(value) for value in grid)
    except TypeError as error:
        raise TypeError(f"{name} must be a finite sequence") from error
    if not values:
        raise ValueError(f"{name} must not be empty")
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError(f"{name} values must be finite and positive")
    return values


def _failure_result(
    *,
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
    reason: KGBFailureReason,
    mle: float | None = None,
    map_value: float | None = None,
    j_hat: float | None = None,
    j_bar: float | None = None,
    assessments: tuple[KGBRadiusAssessment, ...] = (),
) -> KGBLogisticTVResult:
    variance = None
    if j_bar is not None and math.isfinite(j_bar) and j_bar > 0.0:
        variance = 1.0 / (sample_size * j_bar)
    return KGBLogisticTVResult(
        sample_size=sample_size,
        successes=successes,
        prior_mean=float(prior_mean),
        prior_sd=float(prior_sd),
        theorem17_applied=False,
        tv_bound=1.0,
        mle=mle,
        map=map_value,
        laplace_variance=variance,
        j_hat=j_hat,
        j_bar=j_bar,
        selected=None,
        assessments=assessments,
        failure_reasons=(reason,),
    )


def _posterior_map(
    sample_size: int,
    successes: int,
    prior_mean: float,
    prior_sd: float,
) -> float | None:
    """Solve the strictly increasing posterior score equation.

    From the score equation, the root lies in
    ``[mu + sigma^2 (k-n), mu + sigma^2 k]``.  This analytic bracket avoids an
    unverified optimization or an open-ended bracket search.
    """

    prior_variance = prior_sd * prior_sd
    if not math.isfinite(prior_variance):
        return None
    lower = prior_mean + prior_variance * (successes - sample_size)
    upper = prior_mean + prior_variance * successes
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        return None
    prior_precision = 1.0 / prior_variance

    def potential_gradient(theta: float) -> float:
        return (
            sample_size * float(expit(theta))
            + prior_precision * (theta - prior_mean)
            - successes
        )

    try:
        root = brentq(
            potential_gradient,
            lower,
            upper,
            xtol=1e-13,
            rtol=4.0 * np.finfo(float).eps,
            maxiter=200,
        )
    except (ValueError, RuntimeError, OverflowError):
        return None
    return float(root) if math.isfinite(root) else None


def _log_logistic_curvature(theta: float) -> float:
    """Return log(sigma(theta) * (1-sigma(theta))) without overflow."""

    magnitude = abs(theta)
    return -magnitude - 2.0 * math.log1p(math.exp(-magnitude))


def _finite_exp(log_value: float) -> float:
    """Exponentiate while returning a finite, saturated display value."""

    if log_value == -math.inf:
        return 0.0
    if log_value >= math.log(sys.float_info.max):
        return sys.float_info.max
    return math.exp(log_value)


def _decay_log(radius: float, sample_size: int, information: float) -> float:
    displacement = radius * math.sqrt(sample_size) - 1.0 / math.sqrt(information)
    exponent = -0.5 * displacement * displacement * information
    return exponent if math.isfinite(exponent) else -math.inf


def _assess_candidate(
    *,
    sample_size: int,
    prior_mean: float,
    prior_sd: float,
    mle: float,
    map_value: float,
    j_hat: float,
    j_bar: float,
    delta: float,
    delta_bar: float,
) -> KGBRadiusAssessment:
    m_2 = LOGISTIC_THIRD_DERIVATIVE_MAX
    m_2_bar = LOGISTIC_THIRD_DERIVATIVE_MAX
    checks: list[AssumptionCheck] = []
    failures: list[KGBFailureReason] = []

    checks.append(
        AssumptionCheck(
            1,
            "unique finite MLE and local third derivative",
            True,
            f"0 < k < n and global M_2=sqrt(3)/18={m_2:.17g}",
        )
    )

    farthest_prior_distance = max(
        abs(mle - delta - prior_mean), abs(mle + delta - prior_mean)
    )
    standardized_distance = farthest_prior_distance / prior_sd
    log_m_hat_1 = (
        0.5 * math.log(2.0 * math.pi)
        + math.log(prior_sd)
        + 0.5 * standardized_distance * standardized_distance
    )
    assumption_2 = math.isfinite(log_m_hat_1)
    if not assumption_2:
        failures.append(KGBFailureReason.ASSUMPTION_2_CONSTANT_NONFINITE)
    checks.append(
        AssumptionCheck(
            2,
            "inverse prior bounded in the MLE neighborhood",
            assumption_2,
            "log(M_hat_1) computed at the farther Normal-prior endpoint"
            + (f": {log_m_hat_1:.17g}" if assumption_2 else " is non-finite"),
        )
    )

    checks.append(
        AssumptionCheck(
            3,
            "unique MAP and local posterior third derivative",
            True,
            "strict posterior concavity and global bar(M)_2=sqrt(3)/18",
        )
    )

    map_mle_gap = abs(mle - map_value)
    map_scale = math.sqrt(1.0 / (sample_size * j_bar))
    assumption_4_map = max(map_mle_gap, map_scale) < delta_bar
    j_hat_p = j_hat + delta * m_2 / 3.0
    mle_scale = math.sqrt(1.0 / (sample_size * j_hat_p))
    assumption_4_mle = mle_scale < delta
    if not assumption_4_map:
        failures.append(KGBFailureReason.ASSUMPTION_4_MAP_NEIGHBORHOOD)
    if not assumption_4_mle:
        failures.append(KGBFailureReason.ASSUMPTION_4_MLE_NEIGHBORHOOD)
    checks.append(
        AssumptionCheck(
            4,
            "Gaussian concentration radii",
            assumption_4_map and assumption_4_mle,
            (
                f"max(|MLE-MAP|,sqrt(1/(n J_bar)))={max(map_mle_gap, map_scale):.17g}"
                f" < delta_bar={delta_bar:.17g}; "
                f"sqrt(1/(n J_hat_p))={mle_scale:.17g} < delta={delta:.17g}"
            ),
        )
    )

    assumption_5 = j_bar > delta_bar * m_2_bar
    if not assumption_5:
        failures.append(KGBFailureReason.ASSUMPTION_5_LOCAL_CURVATURE)
    checks.append(
        AssumptionCheck(
            5,
            "local posterior strong concavity",
            assumption_5,
            f"J_bar={j_bar:.17g} > delta_bar*bar(M)_2={delta_bar*m_2_bar:.17g}",
        )
    )

    separation_radius = delta_bar - map_mle_gap
    assumption_6_radius = separation_radius > 0.0 and math.isfinite(separation_radius)
    kappa_bar: float | None = None
    if assumption_6_radius:
        # On [MLE-r, MLE+r], normalized negative log likelihood has second
        # derivative sigma(theta)(1-sigma(theta)).  Its minimum is attained at
        # an endpoint.  Taylor's theorem and monotonicity outside this interval
        # yield the global Assumption-6 separation below.  This is a certified
        # analytic lower bound, not a numerical supremum.
        minimum_log_curvature = min(
            _log_logistic_curvature(mle - separation_radius),
            _log_logistic_curvature(mle + separation_radius),
        )
        log_kappa_bar = (
            math.log(0.5)
            + 2.0 * math.log(separation_radius)
            + minimum_log_curvature
        )
        kappa_bar = (
            math.exp(log_kappa_bar)
            if log_kappa_bar > _LOG_SMALLEST_POSITIVE_FLOAT
            else 0.0
        )
    assumption_6_separation = (
        kappa_bar is not None and math.isfinite(kappa_bar) and kappa_bar > 0.0
    )
    if not assumption_6_radius:
        failures.append(KGBFailureReason.ASSUMPTION_6_NONPOSITIVE_RADIUS)
    elif not assumption_6_separation:
        failures.append(KGBFailureReason.ASSUMPTION_6_SEPARATION_NONFINITE)
    checks.append(
        AssumptionCheck(
            6,
            "global likelihood separation",
            assumption_6_radius and assumption_6_separation,
            (
                f"r=delta_bar-|MLE-MAP|={separation_radius:.17g}; "
                + (
                    f"analytic kappa_bar={kappa_bar:.17g}"
                    if assumption_6_separation
                    else "analytic kappa_bar is not representably positive"
                )
            ),
        )
    )

    if failures:
        return KGBRadiusAssessment(
            delta=delta,
            delta_bar=delta_bar,
            valid=False,
            checks=tuple(checks),
            failure_reasons=tuple(failures),
            log_m_hat_1=log_m_hat_1 if assumption_2 else None,
            kappa_bar=kappa_bar,
        )

    assert kappa_bar is not None
    log_d_bar = _decay_log(delta_bar, sample_size, j_bar)
    log_d_hat_p = _decay_log(delta, sample_size, j_hat_p)
    d_bar = (
        math.exp(log_d_bar)
        if log_d_bar > _LOG_SMALLEST_POSITIVE_FLOAT
        else 0.0
    )
    d_hat_p = (
        math.exp(log_d_hat_p)
        if log_d_hat_p > _LOG_SMALLEST_POSITIVE_FLOAT
        else 0.0
    )
    one_minus_d_bar = -math.expm1(log_d_bar)
    one_minus_d_hat_p = -math.expm1(log_d_hat_p)
    local_information = j_bar - delta_bar * m_2_bar

    if not (
        one_minus_d_bar > 0.0
        and one_minus_d_hat_p > 0.0
        and local_information > 0.0
    ):
        failure = KGBFailureReason.THEOREM_TERMS_NONFINITE
        return KGBRadiusAssessment(
            delta=delta,
            delta_bar=delta_bar,
            valid=False,
            checks=tuple(checks),
            failure_reasons=(failure,),
            log_m_hat_1=log_m_hat_1,
            kappa_bar=kappa_bar,
            d_bar=d_bar,
            d_hat_p=d_hat_p,
        )

    # Scalar specialization of A_1 / sqrt(n).
    log_local_laplace = (
        0.5 * math.log(3.0)
        - 0.5 * math.log(j_bar)
        + math.log(m_2_bar)
        - math.log(4.0)
        - 0.5 * math.log(local_information)
        - 0.5 * math.log(one_minus_d_bar)
        - 0.5 * math.log(sample_size)
    )
    log_gaussian_tail = math.log(2.0) + log_d_bar

    # Scalar specialization of A_2 * n^(d/2) * exp(-n*kappa), d=1.
    log_a_2 = (
        math.log(2.0)
        + 0.5 * math.log(j_hat_p)
        + log_m_hat_1
        - 0.5 * math.log(2.0 * math.pi)
        - math.log(one_minus_d_hat_p)
    )
    log_likelihood_tail = (
        log_a_2 + 0.5 * math.log(sample_size) - sample_size * kappa_bar
    )
    log_uncapped = float(
        logsumexp((log_local_laplace, log_gaussian_tail, log_likelihood_tail))
    )
    finite_terms = all(
        not math.isnan(value)
        for value in (
            log_local_laplace,
            log_gaussian_tail,
            log_likelihood_tail,
            log_uncapped,
        )
    )
    if not finite_terms:
        failure = KGBFailureReason.THEOREM_TERMS_NONFINITE
        return KGBRadiusAssessment(
            delta=delta,
            delta_bar=delta_bar,
            valid=False,
            checks=tuple(checks),
            failure_reasons=(failure,),
            log_m_hat_1=log_m_hat_1,
            kappa_bar=kappa_bar,
            d_bar=d_bar,
            d_hat_p=d_hat_p,
        )

    terms = KGBTheorem17Terms(
        local_laplace=_finite_exp(log_local_laplace),
        gaussian_tail=_finite_exp(log_gaussian_tail),
        likelihood_tail=_finite_exp(log_likelihood_tail),
        log_local_laplace=log_local_laplace,
        log_gaussian_tail=log_gaussian_tail,
        log_likelihood_tail=log_likelihood_tail,
        log_uncapped_bound=log_uncapped,
    )
    tv_bound = 1.0 if log_uncapped >= 0.0 else math.exp(log_uncapped)
    return KGBRadiusAssessment(
        delta=delta,
        delta_bar=delta_bar,
        valid=True,
        checks=tuple(checks),
        failure_reasons=(),
        log_m_hat_1=log_m_hat_1,
        kappa_bar=kappa_bar,
        d_bar=d_bar,
        d_hat_p=d_hat_p,
        terms=terms,
        tv_bound=tv_bound,
    )


def logistic_theorem17_tv_bound(
    *,
    sample_size: int,
    successes: int,
    prior_mean: float = 0.0,
    prior_sd: float = 2.0,
    delta_grid: Sequence[float] = DEFAULT_DELTA_GRID,
    delta_bar_grid: Sequence[float] = DEFAULT_DELTA_BAR_GRID,
) -> KGBLogisticTVResult:
    """Compute a finite-sample original-scale TV certificate.

    The likelihood is ``Binomial(sample_size, sigmoid(theta))`` and the prior
    is ``Normal(prior_mean, prior_sd**2)``.  The radius search is finite and
    deterministic.  The valid pair with the smallest *uncapped* theorem bound
    is selected; selecting after verifying all pairs preserves validity because
    the theorem is deterministic and each candidate inequality holds on the
    same fixed data.

    When the MLE is not finite or no radius pair passes Assumptions 1--6, the
    function returns the always-valid trivial TV bound one and a named failure
    reason.  It never substitutes a failed diagnostic with zero.
    """

    _validate_inputs(sample_size, successes, prior_mean, prior_sd)
    deltas = _validate_grid("delta_grid", delta_grid)
    delta_bars = _validate_grid("delta_bar_grid", delta_bar_grid)
    sample_size = int(sample_size)
    successes = int(successes)
    prior_mean = float(prior_mean)
    prior_sd = float(prior_sd)

    if successes == 0:
        return _failure_result(
            sample_size=sample_size,
            successes=successes,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            reason=KGBFailureReason.ALL_FAILURES_NO_FINITE_MLE,
        )
    if successes == sample_size:
        return _failure_result(
            sample_size=sample_size,
            successes=successes,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            reason=KGBFailureReason.ALL_SUCCESSES_NO_FINITE_MLE,
        )

    failure_count = sample_size - successes
    mle = math.log(successes) - math.log(failure_count)
    map_value = _posterior_map(
        sample_size, successes, prior_mean, prior_sd
    )
    if map_value is None:
        return _failure_result(
            sample_size=sample_size,
            successes=successes,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            reason=KGBFailureReason.MAP_SOLVE_FAILED,
            mle=mle,
        )

    mle_probability = successes / sample_size
    j_hat = mle_probability * (1.0 - mle_probability)
    map_probability = float(expit(map_value))
    prior_precision = 1.0 / (prior_sd * prior_sd)
    j_bar = map_probability * (1.0 - map_probability) + prior_precision / sample_size
    if not all(math.isfinite(value) and value > 0.0 for value in (j_hat, j_bar)):
        return _failure_result(
            sample_size=sample_size,
            successes=successes,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            reason=KGBFailureReason.MAP_SOLVE_FAILED,
            mle=mle,
            map_value=map_value,
            j_hat=j_hat,
            j_bar=j_bar,
        )

    assessments = tuple(
        _assess_candidate(
            sample_size=sample_size,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            mle=mle,
            map_value=map_value,
            j_hat=j_hat,
            j_bar=j_bar,
            delta=delta,
            delta_bar=delta_bar,
        )
        for delta in deltas
        for delta_bar in delta_bars
    )
    valid = [assessment for assessment in assessments if assessment.valid]
    if not valid:
        return _failure_result(
            sample_size=sample_size,
            successes=successes,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            reason=KGBFailureReason.NO_VALID_RADIUS_PAIR,
            mle=mle,
            map_value=map_value,
            j_hat=j_hat,
            j_bar=j_bar,
            assessments=assessments,
        )

    selected = min(
        valid,
        key=lambda assessment: (
            assessment.terms.log_uncapped_bound,  # type: ignore[union-attr]
            assessment.delta,
            assessment.delta_bar,
        ),
    )
    return KGBLogisticTVResult(
        sample_size=sample_size,
        successes=successes,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        theorem17_applied=True,
        tv_bound=selected.tv_bound,
        mle=mle,
        map=map_value,
        laplace_variance=1.0 / (sample_size * j_bar),
        j_hat=j_hat,
        j_bar=j_bar,
        selected=selected,
        assessments=assessments,
        failure_reasons=(),
    )


__all__ = [
    "AssumptionCheck",
    "DEFAULT_DELTA_BAR_GRID",
    "DEFAULT_DELTA_GRID",
    "KGBFailureReason",
    "KGBLogisticTVResult",
    "KGBRadiusAssessment",
    "KGBTheorem17Terms",
    "LOGISTIC_THIRD_DERIVATIVE_MAX",
    "logistic_theorem17_tv_bound",
]
