"""Tests for measurement-sheet preparation."""

from argparse import Namespace

import pytest

from scripts.prepare_measurements import (
    init_sheet,
    read_rows,
    set_measurement,
    validate_sheet,
)


def test_init_creates_complete_experiment_grid(tmp_path) -> None:
    output = tmp_path / "measurements.csv"
    init_sheet(
        Namespace(
            output=output,
            qps=[22, 27, 32, 37],
            codec="VTM",
            codec_config="AI",
            overwrite=False,
        )
    )
    rows = read_rows(output)
    assert len(rows) == 32
    assert {row["status"] for row in rows} == {"pending"}


def test_set_derives_video_bitrate(tmp_path) -> None:
    output = tmp_path / "measurements.csv"
    init_sheet(
        Namespace(
            output=output,
            qps=[22, 27, 32, 37],
            codec="VTM",
            codec_config="AI",
            overwrite=False,
        )
    )
    set_measurement(
        Namespace(
            input=output,
            dataset="JVET-CTC_OpenImages",
            sequence=None,
            task_model="RetinaNet",
            method="anchor",
            qp=22,
            bitrate=None,
            metric=0.4,
            decode_time_ms=10.0,
            bitstream_bits=2_000,
            frame_count=1,
            duration_seconds=2.0,
            notes=None,
        )
    )
    row = read_rows(output)[0]
    assert float(row["bitrate"]) == pytest.approx(1000.0)
    assert row["status"] == "measured"


def test_validate_rejects_pending_sheet(tmp_path) -> None:
    output = tmp_path / "measurements.csv"
    init_sheet(
        Namespace(
            output=output,
            qps=[22, 27, 32, 37],
            codec="VTM",
            codec_config="AI",
            overwrite=False,
        )
    )
    with pytest.raises(ValueError, match="not ready"):
        validate_sheet(output, allow_missing_decode_time=False)
