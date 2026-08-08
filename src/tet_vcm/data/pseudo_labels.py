"""Frozen SSDLite detector utilities for pseudo-label generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

import torch
from PIL import Image
from torch import nn
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import pil_to_tensor


@dataclass(frozen=True)
class PseudoLabelResult:
    """JSON-compatible detection results."""

    boxes: list[list[float]]
    labels: list[int]
    scores: list[float]
    category_names: list[str]

    @property
    def count(self) -> int:
        return len(self.boxes)


def image_to_float_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL RGB image into CHW float32 tensor in [0, 1]."""

    tensor = pil_to_tensor(image.convert("RGB"))
    return tensor.to(dtype=torch.float32).div(255.0)


def load_frozen_ssdlite(
    device: torch.device,
) -> tuple[nn.Module, list[str]]:
    """Load pretrained SSDLite320 and freeze every parameter."""

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT

    model = ssdlite320_mobilenet_v3_large(
        weights=weights,
    )

    model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    categories = list(
        weights.meta.get(
            "categories",
            [],
        )
    )

    return model, categories


def filter_prediction(
    prediction: dict[str, torch.Tensor],
    image_size: tuple[int, int],
    categories: list[str],
    score_threshold: float,
    max_detections: int,
    allowed_labels: Collection[int] | None = None,
) -> PseudoLabelResult:
    """Filter one Torchvision detection prediction."""

    if not 0.0 <= score_threshold <= 1.0:
        raise ValueError("score_threshold must be between 0 and 1.")

    if max_detections <= 0:
        raise ValueError("max_detections must be positive.")

    width, height = image_size

    boxes = prediction["boxes"].detach().cpu().to(torch.float32)
    labels = prediction["labels"].detach().cpu().to(torch.int64)
    scores = prediction["scores"].detach().cpu().to(torch.float32)

    keep = scores >= score_threshold

    if allowed_labels is not None:
        allowed_tensor = torch.tensor(
            sorted(set(int(value) for value in allowed_labels)),
            dtype=torch.int64,
        )

        keep = keep & torch.isin(
            labels,
            allowed_tensor,
        )

    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    if scores.numel() > 0:
        order = torch.argsort(
            scores,
            descending=True,
        )

        order = order[:max_detections]

        boxes = boxes[order]
        labels = labels[order]
        scores = scores[order]

    if boxes.numel() == 0:
        return PseudoLabelResult(
            boxes=[],
            labels=[],
            scores=[],
            category_names=[],
        )

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(
        min=0,
        max=width,
    )

    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(
        min=0,
        max=height,
    )

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )

    boxes = boxes[valid]
    labels = labels[valid]
    scores = scores[valid]

    category_names: list[str] = []

    for label in labels.tolist():
        if 0 <= label < len(categories):
            category_names.append(categories[label])
        else:
            category_names.append(f"class_{label}")

    return PseudoLabelResult(
        boxes=[
            [round(float(value), 4) for value in box]
            for box in boxes.tolist()
        ],
        labels=[
            int(value)
            for value in labels.tolist()
        ],
        scores=[
            round(float(value), 6)
            for value in scores.tolist()
        ],
        category_names=category_names,
    )


def predict_pseudo_labels(
    model: nn.Module,
    image: Image.Image,
    device: torch.device,
    categories: list[str],
    score_threshold: float = 0.25,
    max_detections: int = 20,
    allowed_labels: Collection[int] | None = None,
) -> PseudoLabelResult:
    """Run frozen SSDlite on one RGB image."""

    image_tensor = image_to_float_tensor(image).to(device)

    with torch.inference_mode():
        prediction = model([image_tensor])[0]

    return filter_prediction(
        prediction=prediction,
        image_size=image.size,
        categories=categories,
        score_threshold=score_threshold,
        max_detections=max_detections,
        allowed_labels=allowed_labels,
    )