"""Training objective utilities for Task Enhancement Tile optimization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TETObjectiveOutput:
    """Task loss and regularization terms used to train the TET."""

    task: Tensor
    l2: Tensor
    total_variation: Tensor
    total: Tensor

    def as_float_dict(self) -> dict[str, float]:
        """Return detached scalar values for logging."""

        return {
            "task": float(
                self.task.detach().cpu().item()
            ),
            "l2": float(
                self.l2.detach().cpu().item()
            ),
            "total_variation": float(
                self.total_variation.detach().cpu().item()
            ),
            "total": float(
                self.total.detach().cpu().item()
            ),
        }


def validate_tile_tensor(
    tile: Tensor,
) -> None:
    """Validate the base tile tensor."""

    if not isinstance(tile, Tensor):
        raise TypeError(
            "tile must be a torch.Tensor."
        )

    if tile.ndim != 3:
        raise ValueError(
            "tile must have shape [C,H,W]."
        )

    if not torch.is_floating_point(tile):
        raise TypeError(
            "tile must use a floating-point dtype."
        )

    if not torch.isfinite(tile).all():
        raise ValueError(
            "tile contains NaN or infinite values."
        )


def tet_l2_loss(
    tile: Tensor,
) -> Tensor:
    """Penalize the amplitude of the enhancement tile."""

    validate_tile_tensor(tile)

    return tile.square().mean()


def tet_total_variation_loss(
    tile: Tensor,
) -> Tensor:
    """Penalize abrupt spatial changes inside the base tile."""

    validate_tile_tensor(tile)

    zero = tile.sum() * 0.0

    if tile.shape[1] > 1:
        vertical = (
            tile[:, 1:, :]
            - tile[:, :-1, :]
        ).abs().mean()
    else:
        vertical = zero

    if tile.shape[2] > 1:
        horizontal = (
            tile[:, :, 1:]
            - tile[:, :, :-1]
        ).abs().mean()
    else:
        horizontal = zero

    return vertical + horizontal


def build_tet_objective(
    *,
    task_loss: Tensor,
    tile: Tensor,
    task_weight: float = 1.0,
    l2_weight: float = 0.01,
    total_variation_weight: float = 0.001,
) -> TETObjectiveOutput:
    """Combine frozen-detector task loss with TET regularization."""

    if task_loss.ndim != 0:
        raise ValueError(
            "task_loss must be a scalar tensor."
        )

    if not torch.isfinite(task_loss):
        raise FloatingPointError(
            "task_loss is NaN or infinite."
        )

    weights = {
        "task_weight": task_weight,
        "l2_weight": l2_weight,
        "total_variation_weight": total_variation_weight,
    }

    for name, value in weights.items():
        if value < 0:
            raise ValueError(
                f"{name} must be non-negative."
            )

    if all(value == 0 for value in weights.values()):
        raise ValueError(
            "At least one objective weight must be positive."
        )

    l2 = tet_l2_loss(tile)

    total_variation = (
        tet_total_variation_loss(tile)
    )

    total = (
        float(task_weight) * task_loss
        + float(l2_weight) * l2
        + float(total_variation_weight)
        * total_variation
    )

    if not torch.isfinite(total):
        raise FloatingPointError(
            "Combined TET objective is NaN or infinite."
        )

    return TETObjectiveOutput(
        task=task_loss,
        l2=l2,
        total_variation=total_variation,
        total=total,
    )


@torch.no_grad()
def constrain_tet_(
    tet: nn.Module,
    maximum_absolute_value: float,
) -> None:
    """Clamp the learnable base tile after an optimizer step."""

    if maximum_absolute_value < 0:
        raise ValueError(
            "maximum_absolute_value must be non-negative."
        )

    tile = getattr(
        tet,
        "tile",
        None,
    )

    if not isinstance(tile, nn.Parameter):
        raise TypeError(
            "The supplied module does not expose an nn.Parameter named tile."
        )

    tile.clamp_(
        min=-float(maximum_absolute_value),
        max=float(maximum_absolute_value),
    )


def build_tet_optimizer(
    tet: nn.Module,
    *,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Create an optimizer containing only trainable TET parameters."""

    if learning_rate <= 0:
        raise ValueError(
            "learning_rate must be greater than zero."
        )

    if weight_decay < 0:
        raise ValueError(
            "weight_decay must be non-negative."
        )

    parameters = [
        parameter
        for parameter in tet.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError(
            "TET does not contain trainable parameters."
        )

    normalized_name = (
        optimizer_name
        .strip()
        .lower()
    )

    if normalized_name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )

    if normalized_name == "adam":
        return torch.optim.Adam(
            parameters,
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )

    raise ValueError(
        "Unsupported optimizer: "
        f"{optimizer_name!r}. "
        "Supported values are 'adamw' and 'adam'."
    )


def optimizer_parameter_ids(
    optimizer: torch.optim.Optimizer,
) -> set[int]:
    """Return object IDs of all parameters owned by an optimizer."""

    parameter_ids: set[int] = set()

    for parameter_group in optimizer.param_groups:
        for parameter in parameter_group["params"]:
            parameter_ids.add(
                id(parameter)
            )

    return parameter_ids