"""Regression guard: the public VCM entry points must not fabricate data."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_legacy_vcm_entry_points_delegate_to_measured_evaluation() -> None:
    for relative_path in (
        "scripts/run_full_vcm_pipeline.py",
        "run_complete_vcm_benchmark.py",
    ):
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "--tet-mode" in source
        assert "time.sleep" not in source
        assert "0.5 " not in source
        assert "dummy_predictions" not in source
