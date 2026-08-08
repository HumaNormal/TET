"""Four-column visualization for trained-TET evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from tet_vcm.data.preview import (
    draw_detections,
)
from tet_vcm.detection.preview import (
    category_names_from_labels,
)
from tet_vcm.detection.retention import (
    FilteredPrediction,
)
from tet_vcm.tet.visualization import (
    make_change_overlay,
    tensor_to_pil,
)


def draw_prediction(
    *,
    image: Image.Image,
    prediction: FilteredPrediction,
    categories: Sequence[str],
) -> Image.Image:
    """Draw one filtered detector prediction."""

    labels = [
        int(value)
        for value in prediction.labels.tolist()
    ]

    return draw_detections(
        image=image,
        boxes=prediction.boxes.tolist(),
        labels=labels,
        scores=prediction.scores.tolist(),
        category_names=category_names_from_labels(
            labels,
            categories,
        ),
    )


def create_phase5b_preview(
    *,
    original_tensor: Tensor,
    reconstructed_tensor: Tensor,
    enhanced_tensor: Tensor,
    original_prediction: FilteredPrediction,
    reconstructed_prediction: FilteredPrediction,
    enhanced_prediction: FilteredPrediction,
    categories: Sequence[str],
    overlay_gain: float = 40.0,
    overlay_alpha: float = 0.75,
) -> Image.Image:
    """Create the final four-column comparison.

    No numerical metrics are rendered inside the image.
    """

    expected_shape = tuple(
        original_tensor.shape
    )

    if tuple(reconstructed_tensor.shape) != expected_shape:
        raise ValueError(
            "Original and reconstructed tensor shapes differ."
        )

    if tuple(enhanced_tensor.shape) != expected_shape:
        raise ValueError(
            "Original and enhanced tensor shapes differ."
        )

    if original_tensor.ndim != 3:
        raise ValueError(
            "Preview tensors must have shape [C,H,W]."
        )

    original_image = tensor_to_pil(
        original_tensor
    )

    reconstructed_image = tensor_to_pil(
        reconstructed_tensor
    )

    enhanced_image = tensor_to_pil(
        enhanced_tensor
    )

    original_view = draw_prediction(
        image=original_image,
        prediction=original_prediction,
        categories=categories,
    )

    reconstructed_view = draw_prediction(
        image=reconstructed_image,
        prediction=reconstructed_prediction,
        categories=categories,
    )

    enhanced_view = draw_prediction(
        image=enhanced_image,
        prediction=enhanced_prediction,
        categories=categories,
    )

    overlay_view = make_change_overlay(
        reference=reconstructed_tensor,
        enhanced=enhanced_tensor,
        overlay_gain=overlay_gain,
        overlay_alpha=overlay_alpha,
    )

    views = [
        (
            "Original prediction",
            original_view,
        ),
        (
            "JPEG Q50 prediction",
            reconstructed_view,
        ),
        (
            "JPEG Q50 + TET",
            enhanced_view,
        ),
        (
            "TET change overlay",
            overlay_view,
        ),
    ]

    image_width, image_height = (
        original_image.size
    )

    margin = 16
    gutter = 14
    title_height = 42

    canvas_width = (
        margin * 2
        + image_width * len(views)
        + gutter * (len(views) - 1)
    )

    canvas_height = (
        margin * 2
        + title_height
        + image_height
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        color=(245, 245, 245),
    )

    draw = ImageDraw.Draw(
        canvas
    )

    font = ImageFont.load_default()

    current_x = margin
    image_y = margin + title_height

    for title, view in views:
        draw.text(
            (current_x, margin + 14),
            title,
            fill=(0, 0, 0),
            font=font,
        )

        canvas.paste(
            view,
            (current_x, image_y),
        )

        current_x += (
            image_width
            + gutter
        )

    return canvas