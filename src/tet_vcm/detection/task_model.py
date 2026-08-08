"""Frozen detection task-loss wrapper for Phase 3.

The detector parameters are completely frozen, while gradients are still
allowed to propagate from the detection loss back to the input image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

from tet_vcm.data.pseudo_labels import load_frozen_ssdlite


@dataclass(frozen=True)
class TaskLossOutput:
    """Detection losses returned by the frozen task model."""

    classification: Tensor
    bbox_regression: Tensor
    total: Tensor

    def as_float_dict(self) -> dict[str, float]:
        """Convert detached scalar losses into Python floats."""

        return {
            "classification": float(
                self.classification.detach().cpu().item()
            ),
            "bbox_regression": float(
                self.bbox_regression.detach().cpu().item()
            ),
            "total": float(
                self.total.detach().cpu().item()
            ),
        }


class FrozenDetectionTaskModel(nn.Module):
    """Use a frozen detector as a differentiable task-loss function."""

    def __init__(
        self,
        detector: nn.Module,
        device: torch.device | str = "cpu",
        classification_weight: float = 1.0,
        bbox_regression_weight: float = 1.0,
        require_non_empty_targets: bool = True,
    ) -> None:
        super().__init__()

        if classification_weight < 0:
            raise ValueError(
                "classification_weight must be non-negative."
            )

        if bbox_regression_weight < 0:
            raise ValueError(
                "bbox_regression_weight must be non-negative."
            )

        if (
            classification_weight == 0
            and bbox_regression_weight == 0
        ):
            raise ValueError(
                "At least one loss weight must be positive."
            )

        self.device = torch.device(device)

        self.detector = detector.to(self.device)

        self.classification_weight = float(
            classification_weight
        )

        self.bbox_regression_weight = float(
            bbox_regression_weight
        )

        self.require_non_empty_targets = bool(
            require_non_empty_targets
        )

        self.freeze_detector_parameters()
        self.eval()

    def freeze_detector_parameters(self) -> None:
        """Disable gradient storage for every detector parameter."""

        for parameter in self.detector.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None

    def trainable_parameter_count(self) -> int:
        """Count detector parameters that remain trainable."""

        return sum(
            parameter.numel()
            for parameter in self.detector.parameters()
            if parameter.requires_grad
        )

    def parameter_gradient_count(self) -> int:
        """Count frozen detector parameters containing gradients."""

        return sum(
            1
            for parameter in self.detector.parameters()
            if parameter.grad is not None
        )

    def batchnorm_layer_count(self) -> int:
        """Count all BatchNorm modules inside the detector."""

        return sum(
            1
            for module in self.detector.modules()
            if isinstance(module, _BatchNorm)
        )

    def training_batchnorm_count(self) -> int:
        """Count BatchNorm modules incorrectly left in training mode."""

        return sum(
            1
            for module in self.detector.modules()
            if isinstance(module, _BatchNorm) and module.training
        )

    def _set_batchnorm_eval(self) -> None:
        """Prevent BatchNorm running statistics from changing."""

        for module in self.detector.modules():
            if isinstance(module, _BatchNorm):
                module.eval()

    def train(self, mode: bool = True):
        """Configure the detector for loss calculation or inference.

        SSD must be in training mode to return a loss dictionary. However,
        all BatchNorm layers remain in evaluation mode.
        """

        super().train(mode)

        if mode:
            self.detector.train()
            self._set_batchnorm_eval()
        else:
            self.detector.eval()

        self.freeze_detector_parameters()

        return self

    def _prepare_images(
        self,
        images: Sequence[Tensor],
    ) -> list[Tensor]:
        """Validate image tensors and move them to the selected device."""

        if len(images) == 0:
            raise ValueError(
                "At least one input image is required."
            )

        prepared_images: list[Tensor] = []

        for index, image in enumerate(images):
            if not isinstance(image, Tensor):
                raise TypeError(
                    f"Image {index} is not a torch.Tensor."
                )

            if image.ndim != 3:
                raise ValueError(
                    f"Image {index} must have shape [C,H,W], "
                    f"got {tuple(image.shape)}."
                )

            if image.shape[0] != 3:
                raise ValueError(
                    f"Image {index} must contain three RGB channels."
                )

            if not torch.is_floating_point(image):
                raise TypeError(
                    f"Image {index} must be floating point."
                )

            detached_image = image.detach()

            minimum = float(
                detached_image.amin().cpu().item()
            )

            maximum = float(
                detached_image.amax().cpu().item()
            )

            if minimum < -1e-6 or maximum > 1.0 + 1e-6:
                raise ValueError(
                    f"Image {index} must be in [0,1], "
                    f"but its range is [{minimum}, {maximum}]."
                )

            prepared_images.append(
                image.to(
                    device=self.device,
                    dtype=torch.float32,
                )
            )

        return prepared_images

    def _prepare_targets(
        self,
        targets: Sequence[dict[str, Tensor]],
        images: Sequence[Tensor],
    ) -> list[dict[str, Tensor]]:
        """Validate detection targets and move them to the device."""

        if len(targets) != len(images):
            raise ValueError(
                "The number of targets must equal the number of images."
            )

        prepared_targets: list[dict[str, Tensor]] = []

        for index, (target, image) in enumerate(
            zip(targets, images)
        ):
            if "boxes" not in target:
                raise KeyError(
                    f"Target {index} is missing 'boxes'."
                )

            if "labels" not in target:
                raise KeyError(
                    f"Target {index} is missing 'labels'."
                )

            boxes = target["boxes"].to(
                device=self.device,
                dtype=torch.float32,
            )

            labels = target["labels"].to(
                device=self.device,
                dtype=torch.int64,
            )

            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError(
                    f"Target {index} boxes must have shape [N,4]."
                )

            if labels.ndim != 1:
                raise ValueError(
                    f"Target {index} labels must have shape [N]."
                )

            if boxes.shape[0] != labels.shape[0]:
                raise ValueError(
                    f"Target {index} box/label count mismatch."
                )

            if (
                self.require_non_empty_targets
                and boxes.shape[0] == 0
            ):
                raise ValueError(
                    f"Target {index} contains no boxes."
                )

            image_height = int(image.shape[-2])
            image_width = int(image.shape[-1])

            if boxes.numel() > 0:
                if not bool(torch.isfinite(boxes).all().item()):
                    raise ValueError(
                        f"Target {index} contains non-finite boxes."
                    )

                if not bool((boxes[:, 0] >= 0).all().item()):
                    raise ValueError(
                        f"Target {index} contains negative x1."
                    )

                if not bool((boxes[:, 1] >= 0).all().item()):
                    raise ValueError(
                        f"Target {index} contains negative y1."
                    )

                if not bool(
                    (boxes[:, 2] <= image_width).all().item()
                ):
                    raise ValueError(
                        f"Target {index} x2 exceeds image width."
                    )

                if not bool(
                    (boxes[:, 3] <= image_height).all().item()
                ):
                    raise ValueError(
                        f"Target {index} y2 exceeds image height."
                    )

                if not bool(
                    (boxes[:, 2] > boxes[:, 0]).all().item()
                ):
                    raise ValueError(
                        f"Target {index} has invalid box widths."
                    )

                if not bool(
                    (boxes[:, 3] > boxes[:, 1]).all().item()
                ):
                    raise ValueError(
                        f"Target {index} has invalid box heights."
                    )

                if not bool((labels > 0).all().item()):
                    raise ValueError(
                        f"Target {index} labels must be greater than zero."
                    )

            prepared_targets.append(
                {
                    "boxes": boxes,
                    "labels": labels,
                }
            )

        return prepared_targets

    def compute_task_loss(
        self,
        images: Sequence[Tensor],
        targets: Sequence[dict[str, Tensor]],
    ) -> TaskLossOutput:
        """Compute differentiable frozen-detector losses."""

        self.train(True)

        prepared_images = self._prepare_images(
            images
        )

        prepared_targets = self._prepare_targets(
            targets,
            prepared_images,
        )

        loss_dictionary = self.detector(
            prepared_images,
            prepared_targets,
        )

        if not isinstance(loss_dictionary, dict):
            raise TypeError(
                "Detector did not return a loss dictionary."
            )

        required_keys = {
            "classification",
            "bbox_regression",
        }

        missing_keys = (
            required_keys
            - set(loss_dictionary.keys())
        )

        if missing_keys:
            raise KeyError(
                "Detector loss dictionary is missing: "
                f"{sorted(missing_keys)}"
            )

        classification_loss = loss_dictionary[
            "classification"
        ]

        bbox_regression_loss = loss_dictionary[
            "bbox_regression"
        ]

        total_loss = (
            self.classification_weight
            * classification_loss
            + self.bbox_regression_weight
            * bbox_regression_loss
        )

        if not bool(
            torch.isfinite(total_loss).all().item()
        ):
            raise FloatingPointError(
                "Task loss is NaN or infinite."
            )

        return TaskLossOutput(
            classification=classification_loss,
            bbox_regression=bbox_regression_loss,
            total=total_loss,
        )

    def predict(
        self,
        images: Sequence[Tensor],
    ) -> list[dict[str, Tensor]]:
        """Run detector inference and return CPU predictions."""

        self.eval()

        prepared_images = self._prepare_images(
            images
        )

        with torch.inference_mode():
            predictions = self.detector(
                prepared_images
            )

        cpu_predictions: list[
            dict[str, Tensor]
        ] = []

        for prediction in predictions:
            cpu_predictions.append(
                {
                    key: value.detach().cpu()
                    for key, value in prediction.items()
                }
            )

        return cpu_predictions


def load_frozen_ssdlite_task_model(
    *,
    device: torch.device | str = "cpu",
    classification_weight: float = 1.0,
    bbox_regression_weight: float = 1.0,
    require_non_empty_targets: bool = True,
) -> tuple[FrozenDetectionTaskModel, list[str]]:
    """Load pretrained SSDLite and wrap it as a frozen task model."""

    resolved_device = torch.device(device)

    detector, categories = load_frozen_ssdlite(
        device=resolved_device
    )

    task_model = FrozenDetectionTaskModel(
        detector=detector,
        device=resolved_device,
        classification_weight=classification_weight,
        bbox_regression_weight=bbox_regression_weight,
        require_non_empty_targets=require_non_empty_targets,
    )

    return task_model, categories