import pytest
import torch

from tet_vcm.detection.retention import (
    compute_pseudo_target_retention,
    filter_prediction,
)


def test_prediction_filtering() -> None:
    prediction = {
        "boxes": torch.tensor(
            [
                [0, 0, 10, 10],
                [20, 20, 30, 30],
                [40, 40, 50, 50],
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor(
            [1, 1, 2],
            dtype=torch.int64,
        ),
        "scores": torch.tensor(
            [0.95, 0.20, 0.80],
            dtype=torch.float32,
        ),
    }

    filtered = filter_prediction(
        prediction,
        score_threshold=0.25,
        max_detections=10,
    )

    assert filtered.count == 2
    assert filtered.scores.tolist() == pytest.approx(
        [0.95, 0.80]
    )


def test_retention_requires_label_and_iou_match() -> None:
    target_boxes = torch.tensor(
        [
            [0, 0, 10, 10],
            [20, 20, 30, 30],
        ],
        dtype=torch.float32,
    )

    target_labels = torch.tensor(
        [1, 2],
        dtype=torch.int64,
    )

    prediction = filter_prediction(
        {
            "boxes": torch.tensor(
                [
                    [0, 0, 10, 10],
                    [20, 20, 30, 30],
                ],
                dtype=torch.float32,
            ),
            "labels": torch.tensor(
                [
                    1,
                    3,
                ],
                dtype=torch.int64,
            ),
            "scores": torch.tensor(
                [
                    0.90,
                    0.95,
                ],
                dtype=torch.float32,
            ),
        },
        score_threshold=0.25,
        max_detections=10,
    )

    result = compute_pseudo_target_retention(
        target_boxes=target_boxes,
        target_labels=target_labels,
        prediction=prediction,
        iou_threshold=0.50,
    )

    assert result.target_count == 2
    assert result.prediction_count == 2
    assert result.matched_count == 1
    assert result.recall == pytest.approx(0.5)
    assert result.mean_matched_iou == pytest.approx(1.0)
    assert result.mean_matched_score == pytest.approx(0.90)