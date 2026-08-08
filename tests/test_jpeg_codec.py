"""Unit tests for the lightweight JPEG surrogate codec."""

import math

import numpy as np
from PIL import Image
import pytest
import torch

from tet_vcm.codec import (
    compute_mse,
    compute_psnr,
    encode_decode_jpeg,
    pil_to_tensor,
    tensor_to_pil,
)


def make_test_image(
    width: int = 96,
    height: int = 64,
) -> Image.Image:
    """Create a deterministic textured RGB image."""

    rng = np.random.default_rng(seed=42)

    x_gradient = np.linspace(
        0,
        255,
        width,
        dtype=np.float32,
    )

    y_gradient = np.linspace(
        0,
        255,
        height,
        dtype=np.float32,
    )

    red = np.tile(x_gradient, (height, 1))
    green = np.tile(y_gradient[:, None], (1, width))

    blue = rng.integers(
        low=0,
        high=256,
        size=(height, width),
        dtype=np.uint8,
    ).astype(np.float32)

    array = np.stack(
        [red, green, blue],
        axis=-1,
    )

    return Image.fromarray(
        np.clip(array, 0, 255).astype(np.uint8),
        mode="RGB",
    )


def test_identical_image_metrics() -> None:
    image = make_test_image()

    assert compute_mse(image, image) == 0.0
    assert math.isinf(compute_psnr(image, image))


def test_jpeg_round_trip_preserves_shape() -> None:
    image = make_test_image()

    result = encode_decode_jpeg(
        image,
        quality=50,
        subsampling=2,
    )

    assert result.reconstructed.mode == "RGB"
    assert result.reconstructed.size == image.size
    assert result.width == image.width
    assert result.height == image.height
    assert result.encoded_size_bytes > 0
    assert result.bits_per_pixel > 0.0
    assert result.mse >= 0.0
    assert math.isfinite(result.psnr_db)


def test_high_quality_outperforms_low_quality() -> None:
    image = make_test_image(width=128, height=128)

    high_quality = encode_decode_jpeg(
        image,
        quality=90,
        subsampling=2,
    )

    low_quality = encode_decode_jpeg(
        image,
        quality=25,
        subsampling=2,
    )

    assert high_quality.encoded_size_bytes > low_quality.encoded_size_bytes
    assert high_quality.psnr_db > low_quality.psnr_db
    assert high_quality.mse < low_quality.mse


def test_invalid_quality_is_rejected() -> None:
    image = make_test_image()

    with pytest.raises(ValueError):
        encode_decode_jpeg(image, quality=0)

    with pytest.raises(ValueError):
        encode_decode_jpeg(image, quality=101)


def test_pil_tensor_round_trip() -> None:
    image = make_test_image(width=80, height=60)

    tensor = pil_to_tensor(image)

    assert tensor.shape == (3, 60, 80)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0

    reconstructed = tensor_to_pil(tensor)

    assert reconstructed.size == image.size
    assert reconstructed.mode == "RGB"

    difference = np.abs(
        np.asarray(image, dtype=np.int16)
        - np.asarray(reconstructed, dtype=np.int16)
    )

    assert int(difference.max()) <= 1