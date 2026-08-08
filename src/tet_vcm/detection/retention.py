"""Pseudo-target retention metrics for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.ops import box_iou


@dataclass(frozen=True)
class FilteredPrediction:
    """Filtered model prediction stored on CPU."""

    boxes: Tensor
    labels: Tensor
    scores: Tensor

    @property
    def count(self) -> int:
        return int(self.boxes.shape[0])


@dataclass(frozen=True)
class RetentionMetrics:
    """How many fixed pseudo-targets are retained by a prediction."""

    target_count: int
    prediction_count: int
    matched_count: int

    recall: float
    mean_matched_iou: float
    mean_matched_score: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "target_count": self.target_count,
            "prediction_count": self.prediction_count,
            "matched_count": self.matched_count,
            "recall": self.recall,
            "mean_matched_iou": self.mean_matched_iou,
            "mean_matched_score": self.mean_matched_score,
        }


def filter_prediction(
    prediction: dict[str, Tensor],
    score_threshold: float = 0.25,
    max_detections: int = 20,
) -> FilteredPrediction:
    """Filter one Torchvision detector prediction."""

    if not 0 <= score_threshold <= 1:
        raise ValueError(
            "score_threshold must be between 0 and 1."
        )

    if max_detections <= 0:
        raise ValueError(
            "max_detections must be positive."
        )

    boxes = prediction["boxes"].detach().cpu().to(
        torch.float32
    )

    labels = prediction["labels"].detach().cpu().to(
        torch.int64
    )

    scores = prediction["scores"].detach().cpu().to(
        torch.float32
    )

    keep = scores >= score_threshold

    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    if scores.numel() > 0:
        order = torch.argsort(
            scores,
            descending=True,
        )[:max_detections]

        boxes = boxes[order]
        labels = labels[order]
        scores = scores[order]

    return FilteredPrediction(
        boxes=boxes,
        labels=labels,
        scores=scores,
    )


def compute_pseudo_target_retention(
    *,
    target_boxes: Tensor,
    target_labels: Tensor,
    prediction: FilteredPrediction,
    iou_threshold: float = 0.50,
) -> RetentionMetrics:
    """Greedily match predictions to pseudo-targets.

    A match requires:

    - the same class label;
    - IoU greater than or equal to iou_threshold;
    - one prediction may match at most one target;
    - one target may match at most one prediction.
    """

    if not 0 <= iou_threshold <= 1:
        raise ValueError(
            "iou_threshold must be between 0 and 1."
        )

    target_boxes = target_boxes.detach().cpu().to(
        torch.float32
    ).reshape(-1, 4)

    target_labels = target_labels.detach().cpu().to(
        torch.int64
    ).reshape(-1)

    if target_boxes.shape[0] != target_labels.shape[0]:
        raise ValueError(
            "Target box/label count mismatch."
        )

    target_count = int(target_boxes.shape[0])
    prediction_count = prediction.count

    if target_count == 0 or prediction_count == 0:
        return RetentionMetrics(
            target_count=target_count,
            prediction_count=prediction_count,
            matched_count=0,
            recall=0.0,
            mean_matched_iou=0.0,
            mean_matched_score=0.0,
        )

    iou_matrix = box_iou(
        target_boxes,
        prediction.boxes,
    )

    candidates: list[
        tuple[float, int, int]
    ] = []

    for target_index in range(target_count):
        for prediction_index in range(prediction_count):
            if (
                int(target_labels[target_index])
                != int(prediction.labels[prediction_index])
            ):
                continue

            iou = float(
                iou_matrix[
                    target_index,
                    prediction_index,
                ].item()
            )

            if iou >= iou_threshold:
                candidates.append(
                    (
                        iou,
                        target_index,
                        prediction_index,
                    )
                )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    used_targets: set[int] = set()
    used_predictions: set[int] = set()

    matched_ious: list[float] = []
    matched_scores: list[float] = []

    for iou, target_index, prediction_index in candidates:
        if target_index in used_targets:
            continue

        if prediction_index in used_predictions:
            continue

        used_targets.add(target_index)
        used_predictions.add(prediction_index)

        matched_ious.append(iou)

        matched_scores.append(
            float(
                prediction.scores[
                    prediction_index
                ].item()
            )
        )

    matched_count = len(matched_ious)

    recall = (
        matched_count / target_count
        if target_count > 0
        else 0.0
    )

    mean_iou = (
        sum(matched_ious) / matched_count
        if matched_count > 0
        else 0.0
    )

    mean_score = (
        sum(matched_scores) / matched_count
        if matched_count > 0
        else 0.0
    )

    return RetentionMetrics(
        target_count=target_count,
        prediction_count=prediction_count,
        matched_count=matched_count,
        recall=recall,
        mean_matched_iou=mean_iou,
        mean_matched_score=mean_score,
    )