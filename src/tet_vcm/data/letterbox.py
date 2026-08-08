"""Letterbox image resizing and bounding-box coordinate conversion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LetterboxMetadata:
    """Metadata describing a letterbox transformation."""

    source_width: int
    source_height: int

    target_width: int
    target_height: int

    resized_width: int
    resized_height: int

    scale: float

    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int

    def to_dict(self) -> dict[str, int | float]:
        """Convert metadata to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LetterboxResult:
    """Image and metadata returned by a letterbox operation."""

    image: Image.Image
    metadata: LetterboxMetadata


def letterbox_image(
    image: Image.Image,
    target_size: tuple[int, int] = (320, 320),
    fill: tuple[int, int, int] = (114, 114, 114),
) -> LetterboxResult:
    """Resize an RGB image while preserving aspect ratio.

    Args:
        image:
            Input PIL image.
        target_size:
            Output size as ``(width, height)``.
        fill:
            RGB value used for the padded area.

    Returns:
        A 320x320-style padded image and transformation metadata.
    """

    if len(target_size) != 2:
        raise ValueError("target_size must contain width and height.")

    target_width = int(target_size[0])
    target_height = int(target_size[1])

    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target width and height must be positive.")

    rgb_image = image.convert("RGB")

    source_width, source_height = rgb_image.size

    if source_width <= 0 or source_height <= 0:
        raise ValueError("Input image has an invalid size.")

    scale = min(
        target_width / source_width,
        target_height / source_height,
    )

    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))

    resized_width = min(resized_width, target_width)
    resized_height = min(resized_height, target_height)

    resized = rgb_image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BILINEAR,
    )

    remaining_width = target_width - resized_width
    remaining_height = target_height - resized_height

    pad_left = remaining_width // 2
    pad_right = remaining_width - pad_left

    pad_top = remaining_height // 2
    pad_bottom = remaining_height - pad_top

    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        color=fill,
    )

    canvas.paste(
        resized,
        (pad_left, pad_top),
    )

    metadata = LetterboxMetadata(
        source_width=source_width,
        source_height=source_height,
        target_width=target_width,
        target_height=target_height,
        resized_width=resized_width,
        resized_height=resized_height,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
    )

    return LetterboxResult(
        image=canvas,
        metadata=metadata,
    )


def transform_boxes_xyxy(
    boxes: Iterable[Iterable[float]],
    metadata: LetterboxMetadata,
) -> np.ndarray:
    """Transform XYXY boxes from source coordinates to letterbox coordinates.

    Input box format:

        [x1, y1, x2, y2]

    Output coordinates are clipped to the target image.
    Degenerate boxes are removed.
    """

    boxes_array = np.asarray(list(boxes), dtype=np.float32)

    if boxes_array.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    boxes_array = boxes_array.reshape(-1, 4).copy()

    boxes_array[:, [0, 2]] = (
        boxes_array[:, [0, 2]] * metadata.scale
        + metadata.pad_left
    )

    boxes_array[:, [1, 3]] = (
        boxes_array[:, [1, 3]] * metadata.scale
        + metadata.pad_top
    )

    boxes_array[:, [0, 2]] = np.clip(
        boxes_array[:, [0, 2]],
        0,
        metadata.target_width,
    )

    boxes_array[:, [1, 3]] = np.clip(
        boxes_array[:, [1, 3]],
        0,
        metadata.target_height,
    )

    valid = (
        (boxes_array[:, 2] > boxes_array[:, 0])
        & (boxes_array[:, 3] > boxes_array[:, 1])
    )

    return boxes_array[valid]