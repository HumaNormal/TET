"""Learnable Task Enhancement Tile module.

A small learnable tensor with shape [C, tile_height, tile_width] is
periodically repeated over the complete input image:

    tiled[c, y, x] = tile[c, y mod tile_height, x mod tile_width]

The tiled tensor is then added to a reconstructed input image.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class TaskEnhancementTile(nn.Module):
    """Learnable periodic enhancement tensor."""

    SUPPORTED_INITIALIZATIONS = {
        "zeros",
        "normal",
        "uniform",
    }

    def __init__(
        self,
        channels: int = 3,
        tile_height: int = 16,
        tile_width: int = 16,
        initialization: str = "zeros",
        initialization_std: float = 0.001,
        clamp_output: bool = True,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(
                "channels must be greater than zero."
            )

        if tile_height <= 0:
            raise ValueError(
                "tile_height must be greater than zero."
            )

        if tile_width <= 0:
            raise ValueError(
                "tile_width must be greater than zero."
            )

        if initialization not in self.SUPPORTED_INITIALIZATIONS:
            raise ValueError(
                "Unsupported initialization: "
                f"{initialization!r}. "
                f"Supported values: "
                f"{sorted(self.SUPPORTED_INITIALIZATIONS)}"
            )

        if initialization_std < 0:
            raise ValueError(
                "initialization_std must be non-negative."
            )

        self.channels = int(channels)
        self.tile_height = int(tile_height)
        self.tile_width = int(tile_width)

        self.initialization = str(initialization)
        self.initialization_std = float(initialization_std)

        self.clamp_output = bool(clamp_output)

        self.tile = nn.Parameter(
            torch.empty(
                self.channels,
                self.tile_height,
                self.tile_width,
                dtype=torch.float32,
            )
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the learnable tile parameter."""

        with torch.no_grad():
            if self.initialization == "zeros":
                self.tile.zero_()

            elif self.initialization == "normal":
                self.tile.normal_(
                    mean=0.0,
                    std=self.initialization_std,
                )

            elif self.initialization == "uniform":
                self.tile.uniform_(
                    -self.initialization_std,
                    self.initialization_std,
                )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the base tile shape."""

        return (
            self.channels,
            self.tile_height,
            self.tile_width,
        )

    def parameter_count(self) -> int:
        """Return the number of learnable scalar parameters."""

        return int(
            sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            )
        )

    def expanded_tile(
        self,
        image_height: int,
        image_width: int,
        *,
        batch_size: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Repeat the base tile using exact modulo indexing.

        Args:
            image_height:
                Required output image height.
            image_width:
                Required output image width.
            batch_size:
                When provided, return shape [B,C,H,W].
                Otherwise return shape [C,H,W].
            device:
                Optional target device.
            dtype:
                Optional target data type.
        """

        if image_height <= 0:
            raise ValueError(
                "image_height must be greater than zero."
            )

        if image_width <= 0:
            raise ValueError(
                "image_width must be greater than zero."
            )

        if batch_size is not None and batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        if device is None:
            device = self.tile.device

        if dtype is None:
            dtype = self.tile.dtype

        base_tile = self.tile.to(
            device=device,
            dtype=dtype,
        )

        row_indices = (
            torch.arange(
                image_height,
                device=device,
            )
            % self.tile_height
        )

        column_indices = (
            torch.arange(
                image_width,
                device=device,
            )
            % self.tile_width
        )

        expanded = base_tile.index_select(
            dim=1,
            index=row_indices,
        )

        expanded = expanded.index_select(
            dim=2,
            index=column_indices,
        )

        if batch_size is not None:
            expanded = (
                expanded
                .unsqueeze(0)
                .expand(
                    batch_size,
                    -1,
                    -1,
                    -1,
                )
            )

        return expanded

    def forward(
        self,
        images: Tensor,
        *,
        return_tiled: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Add the periodically repeated TET to one or more images.

        Supported image shapes:

            [C,H,W]
            [B,C,H,W]
        """

        if not isinstance(images, Tensor):
            raise TypeError(
                "images must be a torch.Tensor."
            )

        if images.ndim not in {3, 4}:
            raise ValueError(
                "images must have shape [C,H,W] "
                "or [B,C,H,W]."
            )

        if not torch.is_floating_point(images):
            raise TypeError(
                "images must use a floating-point dtype."
            )

        if images.ndim == 3:
            channels, height, width = images.shape

            if channels != self.channels:
                raise ValueError(
                    "Image channel count does not match TET: "
                    f"image={channels}, TET={self.channels}."
                )

            tiled = self.expanded_tile(
                image_height=height,
                image_width=width,
                device=images.device,
                dtype=images.dtype,
            )

        else:
            batch_size, channels, height, width = images.shape

            if channels != self.channels:
                raise ValueError(
                    "Image channel count does not match TET: "
                    f"image={channels}, TET={self.channels}."
                )

            tiled = self.expanded_tile(
                image_height=height,
                image_width=width,
                batch_size=batch_size,
                device=images.device,
                dtype=images.dtype,
            )

        enhanced = images + tiled

        if self.clamp_output:
            enhanced = torch.clamp(
                enhanced,
                min=0.0,
                max=1.0,
            )

        if return_tiled:
            return enhanced, tiled

        return enhanced

    def statistics(self) -> dict[str, float]:
        """Return detached tile statistics for logging."""

        detached = (
            self.tile
            .detach()
            .to(torch.float32)
            .cpu()
        )

        return {
            "minimum": float(detached.min().item()),
            "maximum": float(detached.max().item()),
            "mean": float(detached.mean().item()),
            "standard_deviation": float(
                detached.std(
                    unbiased=False
                ).item()
            ),
            "mean_absolute_value": float(
                detached.abs().mean().item()
            ),
            "l2_norm": float(
                torch.linalg.vector_norm(
                    detached
                ).item()
            ),
        }

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, "
            f"tile_height={self.tile_height}, "
            f"tile_width={self.tile_width}, "
            f"initialization={self.initialization!r}, "
            f"clamp_output={self.clamp_output}"
        )


def build_tet_from_config(
    config: dict[str, Any],
) -> TaskEnhancementTile:
    """Build a TET module from the project's configuration dictionary."""

    if "tet" not in config:
        raise KeyError(
            "Configuration is missing the 'tet' section."
        )

    tet_config = config["tet"]

    return TaskEnhancementTile(
        channels=int(
            tet_config["channels"]
        ),
        tile_height=int(
            tet_config["height"]
        ),
        tile_width=int(
            tet_config["width"]
        ),
        initialization=str(
            tet_config.get(
                "initialization",
                "zeros",
            )
        ),
        initialization_std=float(
            tet_config.get(
                "initialization_std",
                0.001,
            )
        ),
        clamp_output=bool(
            tet_config.get(
                "clamp_output",
                True,
            )
        ),
    )