import torch
from torch import nn

from tet_vcm.detection.task_model import (
    FrozenDetectionTaskModel,
)


class DummyDetectionModel(nn.Module):
    """Small differentiable detector used without external weights."""

    def __init__(self) -> None:
        super().__init__()

        self.scale = nn.Parameter(
            torch.tensor(1.5)
        )

        self.batch_norm = nn.BatchNorm2d(
            3
        )

    def forward(
        self,
        images,
        targets=None,
    ):
        batch = torch.stack(images)

        features = (
            self.batch_norm(batch)
            * self.scale
        )

        if self.training:
            if targets is None:
                raise ValueError(
                    "Targets are required in training mode."
                )

            return {
                "classification": (
                    features.square().mean()
                ),
                "bbox_regression": (
                    features.abs().mean()
                ),
            }

        predictions = []

        for image in images:
            height, width = image.shape[-2:]

            predictions.append(
                {
                    "boxes": torch.tensor(
                        [
                            [
                                1.0,
                                1.0,
                                float(width - 1),
                                float(height - 1),
                            ]
                        ],
                        device=image.device,
                    ),
                    "labels": torch.tensor(
                        [1],
                        dtype=torch.int64,
                        device=image.device,
                    ),
                    "scores": torch.tensor(
                        [0.9],
                        device=image.device,
                    ),
                }
            )

        return predictions


def make_target() -> dict[str, torch.Tensor]:
    return {
        "boxes": torch.tensor(
            [
                [2.0, 2.0, 20.0, 20.0]
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor(
            [1],
            dtype=torch.int64,
        ),
    }


def test_frozen_detector_propagates_gradient_to_input() -> None:
    detector = DummyDetectionModel()

    wrapper = FrozenDetectionTaskModel(
        detector=detector,
        device="cpu",
    )

    image = torch.rand(
        3,
        32,
        32,
        dtype=torch.float32,
        requires_grad=True,
    )

    running_mean_before = (
        detector.batch_norm.running_mean
        .detach()
        .clone()
    )

    result = wrapper.compute_task_loss(
        images=[image],
        targets=[make_target()],
    )

    result.total.backward()

    assert image.grad is not None
    assert torch.isfinite(image.grad).all()
    assert image.grad.abs().sum().item() > 0

    assert wrapper.trainable_parameter_count() == 0
    assert wrapper.parameter_gradient_count() == 0
    assert wrapper.training_batchnorm_count() == 0

    torch.testing.assert_close(
        detector.batch_norm.running_mean,
        running_mean_before,
    )


def test_frozen_detector_predicts_in_eval_mode() -> None:
    wrapper = FrozenDetectionTaskModel(
        detector=DummyDetectionModel(),
        device="cpu",
    )

    image = torch.rand(
        3,
        32,
        32,
    )

    predictions = wrapper.predict(
        [image]
    )

    assert len(predictions) == 1
    assert predictions[0]["boxes"].shape == (1, 4)
    assert predictions[0]["labels"].tolist() == [1]
    assert predictions[0]["scores"].shape == (1,)


def test_empty_target_is_rejected() -> None:
    wrapper = FrozenDetectionTaskModel(
        detector=DummyDetectionModel(),
        require_non_empty_targets=True,
    )

    image = torch.rand(
        3,
        32,
        32,
    )

    empty_target = {
        "boxes": torch.zeros(
            (0, 4),
            dtype=torch.float32,
        ),
        "labels": torch.zeros(
            (0,),
            dtype=torch.int64,
        ),
    }

    try:
        wrapper.compute_task_loss(
            [image],
            [empty_target],
        )
    except ValueError as error:
        assert "contains no boxes" in str(error)
    else:
        raise AssertionError(
            "Expected empty target to be rejected."
        )