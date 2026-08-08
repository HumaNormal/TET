"""Load and validate trained Task Enhancement Tile checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from tet_vcm.tet import (
    TaskEnhancementTile,
    build_tet_from_config,
)


def load_trained_tet(
    *,
    config: dict[str, Any],
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[TaskEnhancementTile, dict[str, Any]]:
    """Load a trained TET checkpoint.

    The module remains structurally trainable, but callers should use
    torch.inference_mode() or torch.no_grad() during evaluation.
    """

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"TET checkpoint not found: {path}"
        )

    resolved_device = torch.device(device)

    checkpoint = torch.load(
        path,
        map_location=resolved_device,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "TET checkpoint must contain a dictionary."
        )

    if "state_dict" not in checkpoint:
        raise KeyError(
            "TET checkpoint is missing 'state_dict'."
        )

    state_dict = checkpoint["state_dict"]

    if "tile" not in state_dict:
        raise KeyError(
            "TET state dictionary is missing 'tile'."
        )

    tet = build_tet_from_config(
        config
    ).to(resolved_device)

    tet.load_state_dict(
        state_dict,
        strict=True,
    )

    tet.eval()

    expected_shape = (
        int(config["tet"]["channels"]),
        int(config["tet"]["height"]),
        int(config["tet"]["width"]),
    )

    actual_shape = tuple(
        tet.tile.shape
    )

    if actual_shape != expected_shape:
        raise ValueError(
            "Checkpoint TET shape does not match configuration: "
            f"checkpoint={actual_shape}, config={expected_shape}."
        )

    if not torch.isfinite(
        tet.tile
    ).all():
        raise FloatingPointError(
            "Loaded TET contains NaN or infinite values."
        )

    return tet, checkpoint