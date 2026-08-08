import numpy as np
from PIL import Image

from tet_vcm.data.letterbox import (
    letterbox_image,
    transform_boxes_xyxy,
)


def test_letterbox_basketballpass_size() -> None:
    image = Image.new(
        "RGB",
        (416, 240),
        color=(100, 120, 140),
    )

    result = letterbox_image(
        image,
        target_size=(320, 320),
    )

    assert result.image.size == (320, 320)

    metadata = result.metadata

    assert metadata.source_width == 416
    assert metadata.source_height == 240

    assert metadata.resized_width == 320
    assert metadata.resized_height == 185

    assert metadata.pad_left == 0
    assert metadata.pad_right == 0

    assert metadata.pad_top == 67
    assert metadata.pad_bottom == 68


def test_letterbox_transforms_boxes() -> None:
    image = Image.new(
        "RGB",
        (416, 240),
    )

    result = letterbox_image(
        image,
        target_size=(320, 320),
    )

    source_boxes = [
        [0, 0, 416, 240],
        [100, 50, 200, 150],
    ]

    transformed = transform_boxes_xyxy(
        source_boxes,
        result.metadata,
    )

    assert transformed.shape == (2, 4)

    np.testing.assert_allclose(
        transformed[0],
        [0, 67, 320, 251.61539],
        atol=1.0,
    )

    assert np.all(
        transformed[:, 0] >= 0
    )

    assert np.all(
        transformed[:, 1] >= 0
    )

    assert np.all(
        transformed[:, 2] <= 320
    )

    assert np.all(
        transformed[:, 3] <= 320
    )