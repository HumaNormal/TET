"""Tests for deterministic quality selection."""

from scripts.analyze_quality_sweep import select_optimal_quality


def test_select_optimal_quality_uses_balanced_mean() -> None:
    rows = [
        {"training_quality": 30, "balanced_mean_improvement": 0.01},
        {"training_quality": 50, "balanced_mean_improvement": 0.02},
        {"training_quality": 75, "balanced_mean_improvement": 0.03},
    ]
    assert select_optimal_quality(rows)["training_quality"] == 75
