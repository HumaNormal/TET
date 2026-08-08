import torch

from tet_vcm.tet import (
    TaskEnhancementTile,
)
from tet_vcm.training import (
    build_tet_objective,
    build_tet_optimizer,
    constrain_tet_,
    optimizer_parameter_ids,
    tet_l2_loss,
    tet_total_variation_loss,
)


def test_zero_tile_has_zero_regularization() -> None:
    tile = torch.zeros(
        3,
        16,
        16,
    )

    assert tet_l2_loss(tile).item() == 0.0

    assert (
        tet_total_variation_loss(tile).item()
        == 0.0
    )


def test_total_variation_detects_spatial_changes() -> None:
    tile = torch.tensor(
        [
            [
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )

    result = tet_total_variation_loss(
        tile
    )

    assert result.item() > 0.0


def test_tet_constraint_limits_amplitude() -> None:
    tet = TaskEnhancementTile(
        channels=3,
        tile_height=2,
        tile_width=2,
        initialization="zeros",
        clamp_output=False,
    )

    with torch.no_grad():
        tet.tile.copy_(
            torch.tensor(
                [
                    [
                        [-1.0, 1.0],
                        [-0.5, 0.5],
                    ],
                    [
                        [-2.0, 2.0],
                        [-0.2, 0.2],
                    ],
                    [
                        [-3.0, 3.0],
                        [-0.1, 0.1],
                    ],
                ]
            )
        )

    constrain_tet_(
        tet,
        maximum_absolute_value=0.25,
    )

    assert (
        tet.tile.detach().abs().max().item()
        <= 0.25
    )


def test_optimizer_contains_only_tet_parameters() -> None:
    tet = TaskEnhancementTile(
        channels=3,
        tile_height=2,
        tile_width=2,
        initialization="zeros",
        clamp_output=False,
    )

    optimizer = build_tet_optimizer(
        tet,
        optimizer_name="adamw",
        learning_rate=0.01,
        weight_decay=0.0,
    )

    expected_ids = {
        id(parameter)
        for parameter in tet.parameters()
        if parameter.requires_grad
    }

    actual_ids = optimizer_parameter_ids(
        optimizer
    )

    assert actual_ids == expected_ids


def test_optimizer_step_updates_tile() -> None:
    tet = TaskEnhancementTile(
        channels=1,
        tile_height=2,
        tile_width=2,
        initialization="zeros",
        clamp_output=False,
    )

    optimizer = build_tet_optimizer(
        tet,
        optimizer_name="adam",
        learning_rate=0.01,
    )

    image = torch.zeros(
        1,
        4,
        4,
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    enhanced = tet(
        image
    )

    task_loss = (
        enhanced
        - 0.10
    ).square().mean()

    objective = build_tet_objective(
        task_loss=task_loss,
        tile=tet.tile,
        task_weight=1.0,
        l2_weight=0.0,
        total_variation_weight=0.0,
    )

    objective.total.backward()
    optimizer.step()

    assert tet.tile.detach().abs().sum().item() > 0.0