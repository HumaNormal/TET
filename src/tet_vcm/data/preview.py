"""Detection preview visualizations for Phase 2A."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont


def draw_detections(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[int],
    scores: Sequence[float],
    category_names: Sequence[str],
) -> Image.Image:
    """Draw pseudo-label boxes on a copy of an image."""

    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
        )

        label = int(labels[index])
        score = float(scores[index])

        if index < len(category_names):
            category_name = category_names[index]
        else:
            category_name = f"class_{label}"

        caption = f"{category_name} {score:.2f}"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(255, 220, 0),
            width=3,
        )

        text_box = draw.textbbox(
            (x1, y1),
            caption,
            font=font,
        )

        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        text_y = max(
            0,
            y1 - text_height - 6,
        )

        draw.rectangle(
            (
                x1,
                text_y,
                x1 + text_width + 6,
                text_y + text_height + 6,
            ),
            fill=(20, 20, 20),
        )

        draw.text(
            (x1 + 3, text_y + 3),
            caption,
            fill=(255, 255, 255),
            font=font,
        )

    return output


def create_original_reconstructed_preview(
    original: Image.Image,
    reconstructed: Image.Image,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[int],
    scores: Sequence[float],
    category_names: Sequence[str],
) -> Image.Image:
    """Create a two-column comparison using the same pseudo-label boxes."""

    original_boxes = draw_detections(
        image=original,
        boxes=boxes,
        labels=labels,
        scores=scores,
        category_names=category_names,
    )

    reconstructed_boxes = draw_detections(
        image=reconstructed,
        boxes=boxes,
        labels=labels,
        scores=scores,
        category_names=category_names,
    )

    title_height = 34
    gutter = 12
    margin = 12

    width = (
        margin * 2
        + original.width
        + reconstructed.width
        + gutter
    )

    height = (
        margin * 2
        + title_height
        + original.height
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        color=(245, 245, 245),
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    original_x = margin
    reconstructed_x = margin + original.width + gutter
    image_y = margin + title_height

    draw.text(
        (original_x, margin + 10),
        "Original + pseudo-label",
        fill=(0, 0, 0),
        font=font,
    )

    draw.text(
        (reconstructed_x, margin + 10),
        "JPEG reconstructed + same pseudo-label",
        fill=(0, 0, 0),
        font=font,
    )

    canvas.paste(
        original_boxes,
        (original_x, image_y),
    )

    canvas.paste(
        reconstructed_boxes,
        (reconstructed_x, image_y),
    )

    return canvas