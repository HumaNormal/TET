"""Tests for TET-specific measured-bitrate provenance checks."""

import pytest

from scripts.evaluate_bd_rate import validate_tet_bitstream_provenance


def point(qp: int, *, bits: int = 20_000, duration: float = 2.0) -> dict[str, str]:
    return {
        "qp": str(qp),
        "bitrate": str(bits / duration),
        "bitstream_bits": str(bits),
        "duration_seconds": str(duration),
    }


def test_tet_mode_accepts_shared_measured_bitstream() -> None:
    validate_tet_bitstream_provenance([point(22)], [point(22)])


def test_tet_mode_rejects_distinct_bitstreams() -> None:
    with pytest.raises(ValueError, match="share one encoded bitstream"):
        validate_tet_bitstream_provenance([point(22)], [point(22, bits=20_001)])


def test_tet_mode_rejects_estimated_bitrate() -> None:
    test = point(22)
    test["bitrate"] = "9999"
    with pytest.raises(ValueError, match="does not equal"):
        validate_tet_bitstream_provenance([point(22)], [test])
