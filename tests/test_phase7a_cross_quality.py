import pytest
import torch

from tet_vcm.detection.retention import (
    FilteredPrediction,
)
from tet_vcm.evaluation import (
    aggregate_quality_rows,
    create_phase7a_preview,
    normalize_jpeg_qualities,
)


def empty_prediction() -> FilteredPrediction:
    return FilteredPrediction(
        boxes=torch.zeros(
            (0, 4),
            dtype=torch.float32,
        ),
        labels=torch.zeros(
            (0,),
            dtype=torch.int64,
        ),
        scores=torch.zeros(
            (0,),
            dtype=torch.float32,
        ),
    )


def make_result_row(
    quality: int,
    loss_improvement: float,
    recall_improvement: float,
) -> dict:
    return {
        "jpeg_quality": quality,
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
            0.8 + recall_improvement
        ),
        "tet_retention_recall_improvement": (
            recall_improvement
        ),

        "reconstructed_mean_matched_iou": 0.7,
        "enhanced_mean_matched_iou": 0.72,
        "tet_matched_iou_improvement": 0.02,

        "reconstructed_mean_matched_score": 0.6,
        "enhanced_mean_matched_score": 0.63,
        "tet_matched_score_improvement": 0.03,
    }


def test_quality_validation() -> None:
    assert normalize_jpeg_qualities(
        [30, 50, 75]
    ) == [30, 50, 75]

    with pytest.raises(ValueError):
        normalize_jpeg_qualities(
            [0, 50]
        )

    with pytest.raises(ValueError):
        normalize_jpeg_qualities(
            [50, 50]
        )


def test_quality_aggregation() -> None:
    rows = [
        make_result_row(
            quality=50,
            loss_improvement=0.1,
            recall_improvement=0.1,
        ),
        make_result_row(
            quality=50,
            loss_improvement=-0.05,
            recall_improvement=0.0,
        ),
    ]

    result = aggregate_quality_rows(
        rows
    )

    assert result["jpeg_quality"] == 50
    assert result["sample_count"] == 2
    assert result["loss_improved_frames"] == 1

    assert (
        result["mean_tet_total_loss_improvement"]
        == pytest.approx(0.025)
    )


def test_phase7a_preview_has_four_columns() -> None:
    original = torch.zeros(
        3,
        320,
        320,
    )

    reconstructed = torch.full(
        (3, 320, 320),
        0.25,
    )

    enhanced = torch.full(
        (3, 320, 320),
        0.30,
    )

    prediction = empty_prediction()

    preview = create_phase7a_preview(
        original_tensor=original,
        reconstructed_tensor=reconstructed,
        enhanced_tensor=enhanced,
        original_prediction=prediction,
        reconstructed_prediction=prediction,
        enhanced_prediction=prediction,
        categories=[],
        jpeg_quality=30,
    )

    expected_width = (
        16 * 2
        + 320 * 4
        + 14 * 3
    )

    expected_height = (
        16 * 2
        + 42
        + 320
    )

    assert preview.size == (
        expected_width,
        expected_height,
    )