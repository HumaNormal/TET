"""Three-column Phase 3 detection visualization."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

from tet_vcm.data.preview import draw_detections
from tet_vcm.detection.retention import FilteredPrediction


def category_names_from_labels(
    labels: Sequence[int],
    categories: Sequence[str],
) -> list[str]:
    """Map numeric detector labels to category names."""

    names: list[str] = []

    for label in labels:
        label = int(label)

        if 0 <= label < len(categories):
            names.append(categories[label])
        else:
            names.append(f"class_{label}")

    return names


def create_phase3_preview(
    *,
    original_image: Image.Image,
    reconstructed_image: Image.Image,
    fixed_boxes: Sequence[Sequence[float]],
    fixed_labels: Sequence[int],
    fixed_scores: Sequence[float],
    fixed_category_names: Sequence[str],
    original_prediction: FilteredPrediction,
    reconstructed_prediction: FilteredPrediction,
    categories: Sequence[str],
) -> Image.Image:
    """Create a three-column detector comparison without metrics."""

    original_image = original_image.convert("RGB")
    reconstructed_image = reconstructed_image.convert("RGB")

    if original_image.size != reconstructed_image.size:
        raise ValueError(
            "Original and reconstructed image sizes differ."
        )

    fixed_view = draw_detections(
        image=original_image,
        boxes=fixed_boxes,
        labels=fixed_labels,
        scores=fixed_scores,
        category_names=fixed_category_names,
    )

    original_labels = original_prediction.labels.tolist()

    original_view = draw_detections(
        image=original_image,
        boxes=original_prediction.boxes.tolist(),
        labels=original_labels,
        scores=original_prediction.scores.tolist(),
        category_names=category_names_from_labels(
            original_labels,
            categories,
        ),
    )

    reconstructed_labels = (
        reconstructed_prediction.labels.tolist()
    )

    reconstructed_view = draw_detections(
        image=reconstructed_image,
        boxes=reconstructed_prediction.boxes.tolist(),
        labels=reconstructed_labels,
        scores=reconstructed_prediction.scores.tolist(),
        category_names=category_names_from_labels(
            reconstructed_labels,
            categories,
        ),
    )

    views = [
        (
            "Fixed pseudo-label",
            fixed_view,
        ),
        (
            "Original prediction",
            original_view,
        ),
        (
            "JPEG Q50 prediction",
            reconstructed_view,
        ),
    ]

    margin = 14
    gutter = 14
    title_height = 38

    image_width, image_height = original_image.size

    canvas_width = (
        margin * 2
        + image_width * 3
        + gutter * 2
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

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    current_x = margin
    image_y = margin + title_height

    for title, view in views:
        draw.text(
            (current_x, margin + 12),
            title,
            fill=(0, 0, 0),
            font=font,
        )

        canvas.paste(
            view,
            (current_x, image_y),
        )

        current_x += image_width + gutter

    return canvas