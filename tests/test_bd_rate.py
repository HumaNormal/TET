"""Tests for standards-oriented rate--task metric evaluation."""

import pytest

from tet_vcm.evaluation.bd_rate import (
    RateMetricPoint,
    bd_rate,
    summarize_decode_times,
    validate_qps,
)


def curve(scale: float = 1.0) -> list[RateMetricPoint]:
    return [
        RateMetricPoint(22, 1000.0 * scale, 0.90),
        RateMetricPoint(27, 700.0 * scale, 0.80),
        RateMetricPoint(32, 450.0 * scale, 0.70),
        RateMetricPoint(37, 250.0 * scale, 0.60),
    ]


def test_bd_rate_identity_is_zero() -> None:
    assert bd_rate(curve(), curve()) == pytest.approx(0.0, abs=1e-10)


def test_bd_rate_recovers_constant_rate_saving() -> None:
    assert bd_rate(curve(), curve(0.70)) == pytest.approx(-30.0, abs=1e-10)


def test_bd_rate_rejects_three_point_sweep() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        bd_rate(curve()[:3], curve()[:3])


def test_qp_validation_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_qps([22, 27, 27, 37])


def test_bd_rate_rejects_non_monotonic_rate_metric_curve() -> None:
    invalid = curve()
    invalid[0] = RateMetricPoint(22, 200.0, 0.90)
    with pytest.raises(ValueError, match="non-monotonic"):
        bd_rate(invalid, curve())


def test_decode_time_summary() -> None:
    summary = summarize_decode_times([1.0, 2.0, 3.0, 4.0])
    assert summary.count == 4
    assert summary.mean_ms == pytest.approx(2.5)
    assert summary.median_ms == pytest.approx(2.5)
    assert summary.p95_ms == pytest.approx(3.85)
