import torch

from tet_vcm.tet.module import (
    TaskEnhancementTile,
)


def test_tet_parameter_shape_and_count() -> None:
    tet = TaskEnhancementTile(
        channels=3,
        tile_height=16,
        tile_width=16,
        initialization="zeros",
    )

    assert tuple(tet.tile.shape) == (
        3,
        16,
        16,
    )

    assert tet.parameter_count() == 768

    assert tet.tile.requires_grad


def test_zero_initialized_tet_is_identity() -> None:
    tet = TaskEnhancementTile(
        channels=3,
        tile_height=16,
        tile_width=16,
        initialization="zeros",
        clamp_output=True,
    )

    image = torch.rand(
        3,
        320,
        320,
    )

    enhanced, tiled = tet(
        image,
        return_tiled=True,
    )

    torch.testing.assert_close(
        enhanced,
        image,
        rtol=0,
        atol=0,
    )

    assert tuple(tiled.shape) == (
        3,
        320,
        320,
    )

    assert torch.count_nonzero(
        tiled
    ).item() == 0


def test_modulo_tiling_is_exact() -> None:
    tet = TaskEnhancementTile(
        channels=1,
        tile_height=2,
        tile_width=3,
        initialization="zeros",
        clamp_output=False,
    )

    with torch.no_grad():
        tet.tile.copy_(
            torch.tensor(
                [
                    [
                        [0.0, 1.0, 2.0],
                        [10.0, 11.0, 12.0],
                    ]
                ]
            )
        )

    expanded = tet.expanded_tile(
        image_height=5,
        image_width=7,
    )

    expected = torch.tensor(
        [
            [
                [0, 1, 2, 0, 1, 2, 0],
                [10, 11, 12, 10, 11, 12, 10],
                [0, 1, 2, 0, 1, 2, 0],
                [10, 11, 12, 10, 11, 12, 10],
                [0, 1, 2, 0, 1, 2, 0],
            ]
        ],
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        expanded,
        expected,
        rtol=0,
        atol=0,
    )


def test_gradient_accumulates_into_base_tile() -> None:
    tet = TaskEnhancementTile(
        channels=1,
        tile_height=2,
        tile_width=2,
        initialization="zeros",
        clamp_output=False,
    )

    image = torch.zeros(
        1,
        4,
        4,
    )

    enhanced = tet(
        image
    )

    loss = enhanced.sum()
    loss.backward()

    assert tet.tile.grad is not None

    expected_gradient = torch.full(
        (
            1,
            2,
            2,
        ),
        fill_value=4.0,
    )

    torch.testing.assert_close(
        tet.tile.grad,
        expected_gradient,
        rtol=0,
        atol=0,
    )


def test_clamp_output_keeps_image_in_valid_range() -> None:
    tet = TaskEnhancementTile(
        channels=3,
        tile_height=1,
        tile_width=1,
        initialization="zeros",
        clamp_output=True,
    )

    with torch.no_grad():
        tet.tile.fill_(0.25)

    image = torch.full(
        (
            2,
            3,
            8,
            8,
        ),
        fill_value=0.90,
    )

    enhanced = tet(
        image
    )

    assert tuple(enhanced.shape) == (
        2,
        3,
        8,
        8,
    )

    assert enhanced.min().item() >= 0.0
    assert enhanced.max().item() <= 1.0

    torch.testing.assert_close(
        enhanced,
        torch.ones_like(enhanced),
    )