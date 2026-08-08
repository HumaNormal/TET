"""Dependency-light COCO-style bounding-box mean average precision.

This implements the headline COCO AP metric: mean AP over IoU thresholds
0.50:0.05:0.95, using 101 recall samples and at most 100 detections per image.
It intentionally reports only the all-area AP value; use pycocotools for the
complete COCO table (small/medium/large and alternate max detections).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torchvision.ops import box_iou


COCO_IOU_THRESHOLDS = tuple(round(0.50 + index * 0.05, 2) for index in range(10))


@dataclass(frozen=True)
class DetectionMAP:
    map: float
    map_50: float
    map_75: float
    evaluated_classes: int
    images: int
    max_detections: int = 100


def _cpu(value: Tensor, *, dtype: torch.dtype) -> Tensor:
    return value.detach().cpu().to(dtype=dtype)


def _validate(
    predictions: Sequence[Mapping[str, Tensor]],
    targets: Sequence[Mapping[str, Tensor]],
) -> None:
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same non-zero length.")
    for name, rows, keys in (
        ("prediction", predictions, {"boxes", "labels", "scores"}),
        ("target", targets, {"boxes", "labels"}),
    ):
        for index, row in enumerate(rows):
            missing = keys - set(row)
            if missing:
                raise KeyError(f"{name} {index} is missing {sorted(missing)}")
            if row["boxes"].ndim != 2 or row["boxes"].shape[1] != 4:
                raise ValueError(f"{name} {index} boxes must have shape [N,4].")
            if len(row["boxes"]) != len(row["labels"]):
                raise ValueError(f"{name} {index} box/label count mismatch.")
            if name == "prediction" and len(row["boxes"]) != len(row["scores"]):
                raise ValueError(f"prediction {index} box/score count mismatch.")


def _class_ap(
    predictions: Sequence[Mapping[str, Tensor]],
    targets: Sequence[Mapping[str, Tensor]],
    label: int,
    iou_threshold: float,
    max_detections: int,
) -> float:
    ground_truth: dict[int, Tensor] = {}
    detections: list[tuple[float, int, Tensor]] = []
    gt_count = 0
    for image_id, (prediction, target) in enumerate(zip(predictions, targets)):
        target_labels = _cpu(target["labels"], dtype=torch.int64)
        target_boxes = _cpu(target["boxes"], dtype=torch.float32)[target_labels == label]
        ground_truth[image_id] = target_boxes
        gt_count += len(target_boxes)

        labels = _cpu(prediction["labels"], dtype=torch.int64)
        boxes = _cpu(prediction["boxes"], dtype=torch.float32)
        scores = _cpu(prediction["scores"], dtype=torch.float32)
        selected = torch.nonzero(labels == label, as_tuple=False).flatten()
        selected = selected[torch.argsort(scores[selected], descending=True)][:max_detections]
        detections.extend((float(scores[i]), image_id, boxes[i]) for i in selected)

    if gt_count == 0:
        raise ValueError("Internal error: AP requested for a class without ground truth.")
    detections.sort(key=lambda item: item[0], reverse=True)
    matched = {image_id: torch.zeros(len(boxes), dtype=torch.bool) for image_id, boxes in ground_truth.items()}
    true_positive = np.zeros(len(detections), dtype=np.float64)
    false_positive = np.zeros(len(detections), dtype=np.float64)
    for index, (_, image_id, box) in enumerate(detections):
        gt_boxes = ground_truth[image_id]
        if not len(gt_boxes):
            false_positive[index] = 1.0
            continue
        ious = box_iou(box.reshape(1, 4), gt_boxes).flatten()
        best_iou, best_index = torch.max(ious, dim=0)
        target_index = int(best_index)
        if float(best_iou) >= iou_threshold and not bool(matched[image_id][target_index]):
            matched[image_id][target_index] = True
            true_positive[index] = 1.0
        else:
            false_positive[index] = 1.0

    tp = np.cumsum(true_positive)
    fp = np.cumsum(false_positive)
    recall = tp / gt_count
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    recall_samples = np.linspace(0.0, 1.0, 101)
    interpolated = [np.max(precision[recall >= value], initial=0.0) for value in recall_samples]
    return float(np.mean(interpolated))


def coco_bbox_map(
    predictions: Sequence[Mapping[str, Tensor]],
    targets: Sequence[Mapping[str, Tensor]],
    *,
    max_detections: int = 100,
) -> DetectionMAP:
    """Calculate COCO-style bbox AP@[.50:.95] for classes present in GT."""

    _validate(predictions, targets)
    if max_detections <= 0:
        raise ValueError("max_detections must be positive.")
    labels = sorted({int(label) for target in targets for label in target["labels"].tolist()})
    if not labels:
        raise ValueError("At least one ground-truth object is required for mAP.")
    by_iou = {
        threshold: float(np.mean([
            _class_ap(predictions, targets, label, threshold, max_detections)
            for label in labels
        ]))
        for threshold in COCO_IOU_THRESHOLDS
    }
    return DetectionMAP(
        map=float(np.mean(list(by_iou.values()))),
        map_50=by_iou[0.5],
        map_75=by_iou[0.75],
        evaluated_classes=len(labels),
        images=len(targets),
        max_detections=max_detections,
    )
