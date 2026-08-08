"""Validated Task Enhancement Tile used by the Kaggle training stage."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TaskEnhancementTile(nn.Module):
    def __init__(self, tile_size: int = 32, channels: int = 3) -> None:
        super().__init__()
        if tile_size <= 0 or channels <= 0:
            raise ValueError("tile_size and channels must be positive")
        self.tile_size = tile_size
        self.channels = channels
        self.tile = nn.Parameter(torch.zeros(1, channels, tile_size, tile_size))

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != self.channels:
            raise ValueError(f"Expected [B,{self.channels},H,W], got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError("Input images must be floating point")
        if not bool(torch.isfinite(images).all()):
            raise ValueError("Input contains NaN or infinity")
        if float(images.detach().amin()) < 0 or float(images.detach().amax()) > 1:
            raise ValueError("Input images must be in [0,1]")
        height, width = images.shape[-2:]
        repeats_h = (height + self.tile_size - 1) // self.tile_size
        repeats_w = (width + self.tile_size - 1) // self.tile_size
        tiled = self.tile.repeat(1, 1, repeats_h, repeats_w)[..., :height, :width]
        return torch.clamp(images + tiled, 0.0, 1.0)


def freeze_task_model_for_loss(model: nn.Module) -> nn.Module:
    """Freeze weights while keeping BatchNorm statistics fixed during loss mode."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    return model
