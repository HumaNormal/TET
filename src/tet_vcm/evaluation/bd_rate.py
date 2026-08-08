"""Standards-oriented Bjontegaard delta-rate utilities.

The implementation integrates a monotone piecewise-cubic Hermite (PCHIP)
interpolant of log(rate) over the common objective-metric interval.  This
avoids the oscillations of the historical global cubic-polyfit variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log
from statistics import fmean, median
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class RateMetricPoint:
    """One operating point of a codec/task-model pair."""

    qp: int
    bitrate: float
    metric: float


@dataclass(frozen=True)
class DecodeTimeSummary:
    """Robust decode-time statistics in milliseconds."""

    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float


def validate_qps(
    qps: Iterable[int],
    *,
    minimum: int = 0,
    maximum: int = 63,
    minimum_points: int = 4,
) -> list[int]:
    """Validate a QP sweep without imposing one particular JVET QP set."""

    values = [int(value) for value in qps]
    if len(values) < minimum_points:
        raise ValueError(
            f"BD-rate requires at least {minimum_points} distinct QP points; "
            f"received {len(values)}."
        )
    if len(values) != len(set(values)):
        raise ValueError("QP sweep contains duplicate values.")
    invalid = [value for value in values if not minimum <= value <= maximum]
    if invalid:
        raise ValueError(
            f"QP values must be in [{minimum}, {maximum}]; received {invalid}."
        )
    return values


def _prepare_curve(
    points: Sequence[RateMetricPoint],
) -> tuple[np.ndarray, np.ndarray]:
    validate_qps(point.qp for point in points)
    if any(
        not isfinite(point.bitrate) or point.bitrate <= 0
        for point in points
    ):
        raise ValueError("Every bitrate must be finite and greater than zero.")
    if any(not isfinite(point.metric) for point in points):
        raise ValueError("Every objective metric must be finite.")

    ordered = sorted(points, key=lambda point: point.metric)
    metrics = np.asarray([point.metric for point in ordered], dtype=np.float64)
    log_rates = np.asarray(
        [log(point.bitrate) for point in ordered],
        dtype=np.float64,
    )
    if np.any(np.diff(metrics) <= 0):
        raise ValueError(
            "Objective metric values must be strictly monotonic within a curve."
        )
    if np.any(np.diff(log_rates) <= 0):
        raise ValueError(
            "Bitrate must increase strictly as objective quality increases; "
            "the measured rate--metric curve is non-monotonic."
        )
    return metrics, log_rates


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch--Butland PCHIP derivatives, including one-sided endpoints."""

    h = np.diff(x)
    delta = np.diff(y) / h
    derivatives = np.zeros_like(y)

    for index in range(1, len(y) - 1):
        left = delta[index - 1]
        right = delta[index]
        if left == 0.0 or right == 0.0 or np.sign(left) != np.sign(right):
            derivatives[index] = 0.0
        else:
            w1 = 2.0 * h[index] + h[index - 1]
            w2 = h[index] + 2.0 * h[index - 1]
            derivatives[index] = (w1 + w2) / (w1 / left + w2 / right)

    def endpoint(h0: float, h1: float, d0: float, d1: float) -> float:
        value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(value) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(value) > abs(3.0 * d0):
            return 3.0 * d0
        return float(value)

    derivatives[0] = endpoint(h[0], h[1], delta[0], delta[1])
    derivatives[-1] = endpoint(
        h[-1], h[-2], delta[-1], delta[-2]
    )
    return derivatives


def _integrate_pchip(
    x: np.ndarray,
    y: np.ndarray,
    lower: float,
    upper: float,
) -> float:
    derivatives = _pchip_slopes(x, y)
    total = 0.0
    for index in range(len(x) - 1):
        start = max(lower, float(x[index]))
        end = min(upper, float(x[index + 1]))
        if end <= start:
            continue
        width = float(x[index + 1] - x[index])
        a = 2.0 * y[index] - 2.0 * y[index + 1] + width * (
            derivatives[index] + derivatives[index + 1]
        )
        b = -3.0 * y[index] + 3.0 * y[index + 1] - width * (
            2.0 * derivatives[index] + derivatives[index + 1]
        )
        c = width * derivatives[index]
        d = y[index]
        t0 = (start - float(x[index])) / width
        t1 = (end - float(x[index])) / width
        primitive = lambda t: (
            a * t**4 / 4.0 + b * t**3 / 3.0 + c * t**2 / 2.0 + d * t
        )
        total += width * (primitive(t1) - primitive(t0))
    return float(total)


def bd_rate(
    anchor: Sequence[RateMetricPoint],
    test: Sequence[RateMetricPoint],
) -> float:
    """Return test-vs-anchor BD-rate in percent (negative means saving)."""

    anchor_metric, anchor_log_rate = _prepare_curve(anchor)
    test_metric, test_log_rate = _prepare_curve(test)
    lower = max(float(anchor_metric[0]), float(test_metric[0]))
    upper = min(float(anchor_metric[-1]), float(test_metric[-1]))
    if upper <= lower:
        raise ValueError("Anchor and test curves have no common metric interval.")

    anchor_average = _integrate_pchip(
        anchor_metric, anchor_log_rate, lower, upper
    ) / (upper - lower)
    test_average = _integrate_pchip(
        test_metric, test_log_rate, lower, upper
    ) / (upper - lower)
    return 100.0 * (exp(test_average - anchor_average) - 1.0)


def summarize_decode_times(values_ms: Iterable[float]) -> DecodeTimeSummary:
    """Summarize positive, finite per-sample decode timings."""

    values = [float(value) for value in values_ms]
    if not values:
        raise ValueError("At least one decode-time sample is required.")
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Decode times must be finite and non-negative.")
    return DecodeTimeSummary(
        count=len(values),
        mean_ms=float(fmean(values)),
        median_ms=float(median(values)),
        p95_ms=float(np.percentile(values, 95)),
    )
