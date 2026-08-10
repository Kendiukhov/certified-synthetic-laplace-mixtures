import math

import numpy as np
import pytest

from cslm.certificate import (
    CertificateTerms,
    adaptive_certificate_path,
    audit_provider_bias,
    allocated_failure_probability,
    hoeffding_radius,
    observable_error_bound,
)


def test_anytime_failure_probabilities_sum_to_alpha() -> None:
    alpha = 0.05
    allocated = sum(allocated_failure_probability(m, alpha) for m in range(1, 200_000))
    assert allocated == pytest.approx(alpha, rel=1e-5)


def test_anytime_radius_is_valid_and_more_conservative_than_fixed_time() -> None:
    fixed = hoeffding_radius(100, alpha=0.05, adaptive=False)
    anytime = hoeffding_radius(100, alpha=0.05, adaptive=True)
    assert 0.0 < fixed < anytime <= 1.0
    assert fixed == pytest.approx(math.sqrt(math.log(40.0) / 200.0))


def test_certificate_terms_sum_without_hidden_clipping() -> None:
    terms = CertificateTerms(
        synthetic_bias=0.04,
        finite_mixture=0.12,
        component_laplace=0.03,
    )
    assert terms.total == pytest.approx(0.19)


def test_observable_error_uses_best_available_ipm_bound() -> None:
    bound = observable_error_bound(
        lower=-2.0,
        upper=3.0,
        lipschitz_constant=0.4,
        wasserstein_1_bound=0.5,
        total_variation_bound=0.1,
    )
    assert bound == pytest.approx(0.2)
    assert observable_error_bound(
        lower=-2.0,
        upper=3.0,
        lipschitz_constant=0.4,
        total_variation_bound=0.1,
    ) == pytest.approx(0.5)


def test_provider_bias_audit_accounts_for_both_laplace_sides() -> None:
    audit = audit_provider_bias(
        augmented_approximate_values=np.array([0.7, 0.8, 0.6]),
        downstream_approximate_values=np.array([0.4, 0.5, 0.3]),
        augmented_observable_bounds=np.array([0.01, 0.02, 0.03]),
        downstream_observable_bounds=np.array([0.04, 0.05, 0.06]),
        target_gap_bound=0.0,
        lower=0.0,
        upper=1.0,
        alpha=0.05,
        adaptive=True,
    )
    assert audit.estimated_difference == pytest.approx(0.3)
    assert audit.average_augmented_error == pytest.approx(0.02)
    assert audit.average_downstream_error == pytest.approx(0.05)
    assert audit.raw_bound == pytest.approx(
        0.3 + 0.02 + 0.05 + audit.sampling_radius
    )
    assert audit.bound <= 1.0


def test_provider_bias_audit_includes_analyst_provider_target_gap() -> None:
    """Identical provider/downstream fits need not imply identical targets."""
    audit = audit_provider_bias(
        augmented_approximate_values=np.zeros(100_000),
        downstream_approximate_values=np.zeros(100_000),
        augmented_observable_bounds=np.zeros(100_000),
        downstream_observable_bounds=np.zeros(100_000),
        target_gap_bound=1.0,
        lower=0.0,
        upper=1.0,
        alpha=0.05,
        adaptive=False,
    )
    assert audit.target_gap_bound == 1.0
    assert audit.bound == 1.0


def test_adaptive_path_returns_first_certified_sample_size() -> None:
    approximate = np.full(20_000, 0.5)
    component_bounds = np.zeros_like(approximate)
    outcome = adaptive_certificate_path(
        approximate,
        component_bounds,
        synthetic_bias_bound=0.01,
        tolerance=0.08,
        alpha=0.05,
        minimum_components=20,
    )
    assert outcome.stopped
    assert outcome.sample_count >= 20
    assert outcome.certificate.total <= 0.08
    if outcome.sample_count > 20:
        previous_radius = hoeffding_radius(outcome.sample_count - 1, alpha=0.05)
        assert 0.01 + previous_radius > 0.08


def test_adaptive_rule_cannot_cross_irreducible_error_floor() -> None:
    outcome = adaptive_certificate_path(
        np.full(500, 0.5),
        np.full(500, 0.35),
        synthetic_bias_bound=0.2,
        tolerance=0.5,
        alpha=0.05,
    )
    assert not outcome.stopped
    assert outcome.sample_count == 500
    assert outcome.certificate.total > 0.5


def test_adaptive_path_only_returns_prespecified_checkpoints() -> None:
    checkpoints = [17, 31, 73, 149]
    outcome = adaptive_certificate_path(
        np.full(200, 0.5),
        np.zeros(200),
        synthetic_bias_bound=0.0,
        tolerance=0.3,
        alpha=0.05,
        minimum_components=10,
        checkpoints=checkpoints,
    )
    assert outcome.sample_count in checkpoints
    assert outcome.look_index == checkpoints.index(outcome.sample_count) + 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_count": 0},
        {"sample_count": 2, "alpha": 0.0},
        {"sample_count": 2, "lower": 1.0, "upper": 0.0},
    ],
)
def test_hoeffding_radius_rejects_invalid_inputs(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        hoeffding_radius(**kwargs)
