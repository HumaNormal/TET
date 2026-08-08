from pathlib import Path

from PIL import Image
import pytest

from tet_vcm.evaluation import (
    aggregate_cross_sequence_rows,
    discover_image_paths,
    select_evenly_spaced_paths,
)


def make_row(
    loss_improvement: float,
    retention_improvement: float,
) -> dict:
    return {
        "encoded_size_bytes": 1000,
        "bits_per_pixel": 0.5,

        "original_total_loss": 1.0,
        "reconstructed_total_loss": 2.0,
        "enhanced_total_loss": (
            2.0 - loss_improvement
        ),

        "tet_total_loss_improvement": (
            loss_improvement
        ),

        "reconstructed_retention_recall": 0.8,
        "enhanced_retention_recall": (
            0.8 + retention_improvement
        ),

        "tet_retention_recall_improvement": (
            retention_improvement
        ),

        "reconstructed_mean_matched_iou": 0.7,
        "enhanced_mean_matched_iou": 0.72,
        "tet_matched_iou_improvement": 0.02,

        "reconstructed_mean_matched_score": 0.6,
        "enhanced_mean_matched_score": 0.63,
        "tet_matched_score_improvement": 0.03,
    }


def test_image_discovery(
    tmp_path: Path,
) -> None:
    for name in [
        "frame_0002.png",
        "frame_0000.png",
        "frame_0001.jpg",
    ]:
        Image.new(
            "RGB",
            (8, 8),
        ).save(
            tmp_path / name
        )

    (
        tmp_path
        / "ignored.txt"
    ).write_text(
        "not an image",
        encoding="utf-8",
    )

    paths = discover_image_paths(
        tmp_path
    )

    assert [
        path.name
        for path in paths
    ] == [
        "frame_0000.png",
        "frame_0001.jpg",
        "frame_0002.png",
    ]


def test_evenly_spaced_selection() -> None:
    paths = [
        Path(f"frame_{index:04d}.png")
        for index in range(10)
    ]

    selected = select_evenly_spaced_paths(
        paths,
        maximum_samples=3,
    )

    assert selected == [
        paths[0],
        paths[4],
        paths[9],
    ]


def test_cross_sequence_aggregation() -> None:
    rows = [
        make_row(
            loss_improvement=0.10,
            retention_improvement=0.10,
        ),
        make_row(
            loss_improvement=-0.04,
            retention_improvement=0.0,
        ),
    ]

    result = aggregate_cross_sequence_rows(
        rows
    )

    assert result["sample_count"] == 2
    assert result["loss_improved_frames"] == 1

    assert (
        result[
            "mean_tet_total_loss_improvement"
        ]
        == pytest.approx(0.03)
    )