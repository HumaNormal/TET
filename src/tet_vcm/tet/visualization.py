"""Visualization helpers for the Task Enhancement Tile."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor


def tensor_to_pil(
    tensor: Tensor,
) -> Image.Image:
    """Convert a CHW float tensor in [0,1] to a PIL RGB image."""

    if tensor.ndim != 3:
        raise ValueError(
            "tensor_to_pil expects shape [C,H,W]."
        )

    if tensor.shape[0] != 3:
        raise ValueError(
            "tensor_to_pil expects three RGB channels."
        )

    array = (
        tensor
        .detach()
        .to(torch.float32)
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )

    array = np.round(
        array * 255.0
    ).astype(np.uint8)

    return Image.fromarray(
        array,
        mode="RGB",
    )


def signed_tensor_to_pil(
    tensor: Tensor,
    *,
    gain: float = 20.0,
    normalize: bool = False,
) -> Image.Image:
    """Visualize a signed CHW tensor with zero represented by middle gray.

    Negative values become darker and positive values become brighter.

    This function is for visualization only.
    """

    if tensor.ndim != 3:
        raise ValueError(
            "signed_tensor_to_pil expects shape [C,H,W]."
        )

    if tensor.shape[0] == 1:
        tensor = tensor.repeat(
            3,
            1,
            1,
        )

    if tensor.shape[0] != 3:
        raise ValueError(
            "Visualization requires one or three channels."
        )

    detached = (
        tensor
        .detach()
        .to(torch.float32)
        .cpu()
    )

    if normalize:
        maximum_absolute = float(
            detached.abs().max().item()
        )

        if maximum_absolute > 0:
            detached = (
                detached
                / maximum_absolute
                * 0.5
            )

        visual = 0.5 + detached

    else:
        visual = (
            0.5
            + detached * float(gain)
        )

    visual = visual.clamp(
        0.0,
        1.0,
    )

    return tensor_to_pil(
        visual
    )


def make_change_overlay(
    reference: Tensor,
    enhanced: Tensor,
    *,
    overlay_gain: float = 40.0,
    overlay_alpha: float = 0.75,
) -> Image.Image:
    """Overlay enhanced-image changes on the reference image."""

    if reference.shape != enhanced.shape:
        raise ValueError(
            "Reference and enhanced shapes must match."
        )

    if reference.ndim != 3:
        raise ValueError(
            "Overlay expects CHW tensors."
        )

    reference_array = (
        reference
        .detach()
        .to(torch.float32)
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )

    enhanced_array = (
        enhanced
        .detach()
        .to(torch.float32)
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )

    difference = np.abs(
        enhanced_array
        - reference_array
    )

    difference_strength = np.mean(
        difference,
        axis=2,
    )

    difference_strength = np.clip(
        difference_strength * overlay_gain,
        0.0,
        1.0,
    )

    heat_color = np.zeros_like(
        reference_array
    )

    heat_color[..., 0] = 1.0
    heat_color[..., 1] = 0.25
    heat_color[..., 2] = 0.0

    mask = difference_strength[..., None]

    blended = (
        reference_array
        * (
            1.0
            - overlay_alpha * mask
        )
        + heat_color
        * (
            overlay_alpha * mask
        )
    )

    blended = np.clip(
        blended,
        0.0,
        1.0,
    )

    output = np.round(
        blended * 255.0
    ).astype(np.uint8)

    return Image.fromarray(
        output,
        mode="RGB",
    )


def create_demo_tile(
    channels: int,
    tile_height: int,
    tile_width: int,
    amplitude: float,
) -> Tensor:
    """Create a deterministic tile used only to visualize periodic tiling."""

    if channels != 3:
        raise ValueError(
            "The Phase 4 demo tile expects three channels."
        )

    y = torch.arange(
        tile_height,
        dtype=torch.float32,
    ).view(
        tile_height,
        1,
    )

    x = torch.arange(
        tile_width,
        dtype=torch.float32,
    ).view(
        1,
        tile_width,
    )

    checkerboard = (
        ((x + y) % 2.0)
        * 2.0
        - 1.0
    )

    horizontal_wave = torch.sin(
        2.0
        * math.pi
        * x
        / max(tile_width, 1)
    ).expand(
        tile_height,
        tile_width,
    )

    vertical_wave = torch.cos(
        2.0
        * math.pi
        * y
        / max(tile_height, 1)
    ).expand(
        tile_height,
        tile_width,
    )

    tile = torch.stack(
        [
            checkerboard,
            horizontal_wave,
            vertical_wave,
        ],
        dim=0,
    )

    tile = (
        tile
        * float(amplitude)
    )

    return tile


def create_phase4_visualization(
    *,
    reference: Tensor,
    base_tile: Tensor,
    tiled_tile: Tensor,
    enhanced: Tensor,
    output_path: str | Path,
    visualization_gain: float = 20.0,
    overlay_gain: float = 40.0,
) -> None:
    """Create a four-column TET visualization."""

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reference_image = tensor_to_pil(
        reference
    )

    base_tile_image = signed_tensor_to_pil(
        base_tile,
        gain=visualization_gain,
    )

    base_tile_image = base_tile_image.resize(
        reference_image.size,
        resample=Image.Resampling.NEAREST,
    )

    tiled_tile_image = signed_tensor_to_pil(
        tiled_tile,
        gain=visualization_gain,
    )

    overlay_image = make_change_overlay(
        reference=reference,
        enhanced=enhanced,
        overlay_gain=overlay_gain,
    )

    views = [
        (
            "Reconstructed Q50",
            reference_image,
        ),
        (
            "TET 16x16 (amplified)",
            base_tile_image,
        ),
        (
            "Tiled TET (amplified)",
            tiled_tile_image,
        ),
        (
            "Change overlay",
            overlay_image,
        ),
    ]

    image_width, image_height = (
        reference_image.size
    )

    margin = 16
    gutter = 14
    header_height = 42

    canvas_width = (
        margin * 2
        + image_width * len(views)
        + gutter * (
            len(views) - 1
        )
    )

    canvas_height = (
        margin * 2
        + header_height
        + image_height
    )

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            canvas_height,
        ),
        color=(245, 245, 245),
    )

    draw = ImageDraw.Draw(
        canvas
    )

    font = ImageFont.load_default()

    current_x = margin
    image_y = (
        margin
        + header_height
    )

    for title, image in views:
        draw.rectangle(
            (
                current_x - 1,
                image_y - 1,
                current_x + image_width,
                image_y + image_height,
            ),
            outline=(150, 150, 150),
        )

        draw.text(
            (
                current_x,
                margin + 14,
            ),
            title,
            fill=(0, 0, 0),
            font=font,
        )

        canvas.paste(
            image,
            (
                current_x,
                image_y,
            ),
        )

        current_x += (
            image_width
            + gutter
        )

    canvas.save(
        output_path
    )