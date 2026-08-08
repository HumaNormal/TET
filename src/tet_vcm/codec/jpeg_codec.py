"""Lightweight in-memory JPEG surrogate codec.

This module is only for validating the TET pipeline on modest hardware.
Results produced with this codec are not equivalent to VTM or VVenC
results from the research paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math

import numpy as np
from PIL import Image
import torch


@dataclass(frozen=True)
class JpegRoundTripResult:
    """Results returned by one JPEG encode/decode operation."""

    reconstructed: Image.Image
    encoded_bytes: bytes
    quality: int
    width: int
    height: int
    encoded_size_bytes: int
    bits_per_pixel: float
    mse: float
    psnr_db: float


def _validate_quality(quality: int) -> None:
    """Validate a JPEG quality value."""

    if isinstance(quality, bool) or not isinstance(quality, int):
        raise TypeError("JPEG quality must be an integer.")

    if not 1 <= quality <= 100:
        raise ValueError(
            f"JPEG quality must be in the range [1, 100], got {quality}."
        )


def _validate_subsampling(subsampling: int) -> None:
    """Validate Pillow's JPEG chroma-subsampling setting."""

    if subsampling not in {0, 1, 2}:
        raise ValueError(
            "JPEG subsampling must be 0 (4:4:4), "
            "1 (4:2:2), or 2 (4:2:0)."
        )


def _as_rgb_array(image: Image.Image) -> np.ndarray:
    """Convert a Pillow image to an RGB uint8 NumPy array."""

    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def compute_mse(
    reference: Image.Image,
    reconstructed: Image.Image,
) -> float:
    """Compute RGB pixel-domain mean squared error."""

    reference_array = _as_rgb_array(reference).astype(np.float64)
    reconstructed_array = _as_rgb_array(reconstructed).astype(np.float64)

    if reference_array.shape != reconstructed_array.shape:
        raise ValueError(
            "Reference and reconstructed images must have the same shape. "
            f"Got {reference_array.shape} and {reconstructed_array.shape}."
        )

    squared_error = np.square(reference_array - reconstructed_array)

    return float(np.mean(squared_error))


def compute_psnr(
    reference: Image.Image,
    reconstructed: Image.Image,
    max_pixel_value: float = 255.0,
) -> float:
    """Compute RGB PSNR in decibels."""

    mse = compute_mse(reference, reconstructed)

    if mse == 0.0:
        return math.inf

    return float(
        10.0 * math.log10((max_pixel_value * max_pixel_value) / mse)
    )


def encode_decode_jpeg(
    image: Image.Image,
    quality: int,
    *,
    subsampling: int = 2,
    optimize: bool = False,
) -> JpegRoundTripResult:
    """Encode and decode one RGB image using JPEG entirely in memory."""

    _validate_quality(quality)
    _validate_subsampling(subsampling)

    reference = image.convert("RGB")
    width, height = reference.size

    if width <= 0 or height <= 0:
        raise ValueError("Input image dimensions must be positive.")

    encoded_buffer = BytesIO()

    reference.save(
        encoded_buffer,
        format="JPEG",
        quality=quality,
        subsampling=subsampling,
        optimize=optimize,
    )

    encoded_bytes = encoded_buffer.getvalue()

    if not encoded_bytes:
        raise RuntimeError("JPEG encoder produced an empty payload.")

    with Image.open(BytesIO(encoded_bytes)) as decoded_image:
        reconstructed = decoded_image.convert("RGB").copy()

    mse = compute_mse(reference, reconstructed)
    psnr_db = compute_psnr(reference, reconstructed)
    encoded_size_bytes = len(encoded_bytes)

    bits_per_pixel = (
        encoded_size_bytes * 8.0
    ) / float(width * height)

    return JpegRoundTripResult(
        reconstructed=reconstructed,
        encoded_bytes=encoded_bytes,
        quality=quality,
        width=width,
        height=height,
        encoded_size_bytes=encoded_size_bytes,
        bits_per_pixel=bits_per_pixel,
        mse=mse,
        psnr_db=psnr_db,
    )


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB Pillow image to a float32 CHW tensor in [0, 1]."""

    array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    array = array / 255.0

    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .contiguous()
    )


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a CHW float tensor to an RGB Pillow image."""

    if tensor.ndim != 3:
        raise ValueError(
            "Expected a CHW tensor with three dimensions, "
            f"got shape {tuple(tensor.shape)}."
        )

    if tensor.shape[0] != 3:
        raise ValueError(
            "Expected a three-channel RGB tensor, "
            f"got shape {tuple(tensor.shape)}."
        )

    array = (
        tensor.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )

    array_uint8 = np.rint(array * 255.0).astype(np.uint8)

    return Image.fromarray(array_uint8, mode="RGB")