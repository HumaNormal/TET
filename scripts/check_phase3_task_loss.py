"""Verify the frozen SSDLite task-loss path.

The test proves that:

1. detector parameters are frozen;
2. detector parameters receive no gradients;
3. BatchNorm running statistics remain unchanged;
4. the input reconstructed image receives a finite non-zero gradient;
5. inference still returns boxes, labels, and scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
)
from tet_vcm.detection.task_model import (
    load_frozen_ssdlite_task_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the Phase 3 frozen task-loss gradient path."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mac_smoke.yaml",
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def snapshot_batchnorm_buffers(
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """Copy all running BatchNorm buffers."""

    snapshot: dict[str, torch.Tensor] = {}

    for name, module in model.named_modules():
        if not isinstance(module, _BatchNorm):
            continue

        if module.running_mean is not None:
            snapshot[
                f"{name}.running_mean"
            ] = module.running_mean.detach().cpu().clone()

        if module.running_var is not None:
            snapshot[
                f"{name}.running_var"
            ] = module.running_var.detach().cpu().clone()

        if module.num_batches_tracked is not None:
            snapshot[
                f"{name}.num_batches_tracked"
            ] = (
                module.num_batches_tracked
                .detach()
                .cpu()
                .clone()
            )

    return snapshot


def compare_snapshots(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> list[str]:
    """Return names of BatchNorm buffers that changed."""

    if set(before) != set(after):
        raise AssertionError(
            "BatchNorm snapshot keys changed."
        )

    changed: list[str] = []

    for name in before:
        if not torch.equal(
            before[name],
            after[name],
        ):
            changed.append(name)

    return changed


def find_non_empty_sample(
    dataset: ManifestDetectionDataset,
):
    """Return the first sample containing at least one target box."""

    for index in range(len(dataset)):
        image, target, metadata = dataset[index]

        if target["boxes"].shape[0] > 0:
            return index, image, target, metadata

    raise RuntimeError(
        "No non-empty pseudo-label sample was found."
    )


def main() -> None:
    args = parse_args()

    config_path = resolve_path(args.config)
    config = load_config(config_path)

    phase3 = config["phase3"]
    runtime = config["runtime"]

    torch.set_num_threads(
        int(runtime.get("cpu_threads", 2))
    )

    torch.manual_seed(
        int(config["project"]["seed"])
    )

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase3["dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    train_manifest = (
        dataset_root
        / "manifests"
        / "train.json"
    )

    dataset = ManifestDetectionDataset(
        train_manifest,
        image_source="reconstructed",
        return_metadata=True,
    )

    (
        sample_index,
        image,
        target,
        metadata,
    ) = find_non_empty_sample(dataset)

    task_model, categories = (
        load_frozen_ssdlite_task_model(
            device="cpu",
            classification_weight=float(
                phase3["classification_weight"]
            ),
            bbox_regression_weight=float(
                phase3["bbox_regression_weight"]
            ),
            require_non_empty_targets=bool(
                phase3["require_non_empty_targets"]
            ),
        )
    )

    if task_model.trainable_parameter_count() != 0:
        raise AssertionError(
            "Detector still contains trainable parameters."
        )

    batchnorm_before = snapshot_batchnorm_buffers(
        task_model.detector
    )

    differentiable_image = (
        image
        .clone()
        .detach()
        .requires_grad_(True)
    )

    loss_output = task_model.compute_task_loss(
        images=[differentiable_image],
        targets=[target],
    )

    loss_output.total.backward()

    if differentiable_image.grad is None:
        raise AssertionError(
            "Input image did not receive a gradient."
        )

    if not torch.isfinite(
        differentiable_image.grad
    ).all():
        raise AssertionError(
            "Input gradient contains NaN or Inf."
        )

    gradient_absolute_sum = float(
        differentiable_image.grad
        .detach()
        .abs()
        .sum()
        .cpu()
        .item()
    )

    gradient_absolute_mean = float(
        differentiable_image.grad
        .detach()
        .abs()
        .mean()
        .cpu()
        .item()
    )

    if gradient_absolute_sum <= 0:
        raise AssertionError(
            "Input image gradient is zero."
        )

    if task_model.parameter_gradient_count() != 0:
        raise AssertionError(
            "Frozen detector parameters received gradients."
        )

    if task_model.training_batchnorm_count() != 0:
        raise AssertionError(
            "BatchNorm layer remained in training mode."
        )

    batchnorm_after = snapshot_batchnorm_buffers(
        task_model.detector
    )

    changed_batchnorm_buffers = compare_snapshots(
        batchnorm_before,
        batchnorm_after,
    )

    if changed_batchnorm_buffers:
        raise AssertionError(
            "BatchNorm buffers changed: "
            f"{changed_batchnorm_buffers}"
        )

    predictions = task_model.predict(
        [image]
    )

    if len(predictions) != 1:
        raise AssertionError(
            "Inference did not return one prediction."
        )

    prediction = predictions[0]

    for key in ["boxes", "labels", "scores"]:
        if key not in prediction:
            raise KeyError(
                f"Inference prediction is missing '{key}'."
            )

    output_dir = resolve_path(
        phase3["output_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = {
        "sample_index": sample_index,
        "frame_name": metadata["frame_name"],
        "target_box_count": int(
            target["boxes"].shape[0]
        ),
        "losses": loss_output.as_float_dict(),
        "input_gradient_absolute_sum": (
            gradient_absolute_sum
        ),
        "input_gradient_absolute_mean": (
            gradient_absolute_mean
        ),
        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),
        "detector_parameters_with_gradients": (
            task_model.parameter_gradient_count()
        ),
        "batchnorm_layer_count": (
            task_model.batchnorm_layer_count()
        ),
        "batchnorm_layers_in_training_mode": (
            task_model.training_batchnorm_count()
        ),
        "changed_batchnorm_buffers": (
            changed_batchnorm_buffers
        ),
        "inference_detection_count": int(
            prediction["boxes"].shape[0]
        ),
        "category_count": len(categories),
    }

    output_path = (
        output_dir
        / "gradient_check.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("========== PHASE 3 TASK-LOSS CHECK ==========")
    print("Frame:", metadata["frame_name"])
    print("Target boxes:", target["boxes"].shape[0])
    print(
        "Classification loss:",
        result["losses"]["classification"],
    )
    print(
        "BBox regression loss:",
        result["losses"]["bbox_regression"],
    )
    print(
        "Total loss:",
        result["losses"]["total"],
    )
    print(
        "Input gradient abs sum:",
        gradient_absolute_sum,
    )
    print(
        "Input gradient abs mean:",
        gradient_absolute_mean,
    )
    print(
        "Trainable detector parameters:",
        task_model.trainable_parameter_count(),
    )
    print(
        "Detector parameters with gradients:",
        task_model.parameter_gradient_count(),
    )
    print(
        "BatchNorm layers in training mode:",
        task_model.training_batchnorm_count(),
    )
    print(
        "Changed BatchNorm buffers:",
        len(changed_batchnorm_buffers),
    )
    print("Result:", output_path)
    print("PHASE 3 TASK-LOSS CHECK: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 3 TASK-LOSS CHECK: FAIL: {error}",
            file=sys.stderr,
        )
        raise