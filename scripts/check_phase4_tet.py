"""Validate the Phase 4 Task Enhancement Tile.

The script verifies:

1. zero-initialized TET behaves as an identity transform;
2. TET has exactly C x H x W trainable parameters;
3. detection task loss propagates a finite non-zero gradient to TET;
4. frozen SSDlite parameters receive no gradients;
5. enhanced images remain within [0,1];
6. a four-column TET visualization can be produced;
7. a zero-initialized TET checkpoint can be saved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image

from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
)
from tet_vcm.detection.task_model import (
    load_frozen_ssdlite_task_model,
)
from tet_vcm.tet import (
    build_tet_from_config,
    create_demo_tile,
    create_phase4_visualization,
    signed_tensor_to_pil,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check the Phase 4 TET module."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            PROJECT_ROOT
            / "configs"
            / "mac_smoke.yaml"
        ),
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def resolve_path(
    path: str | Path,
) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def find_non_empty_sample(
    dataset: ManifestDetectionDataset,
):
    """Return the first dataset sample containing at least one box."""

    for index in range(len(dataset)):
        image, target, metadata = dataset[index]

        if target["boxes"].shape[0] > 0:
            return (
                index,
                image,
                target,
                metadata,
            )

    raise RuntimeError(
        "No non-empty target sample was found."
    )


def main() -> None:
    args = parse_args()

    config_path = resolve_path(
        args.config
    )

    config = load_config(
        config_path
    )

    phase3 = config["phase3"]
    phase4 = config["phase4"]
    runtime = config["runtime"]

    torch.set_num_threads(
        int(
            runtime.get(
                "cpu_threads",
                2,
            )
        )
    )

    torch.manual_seed(
        int(
            config["project"]["seed"]
        )
    )

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase4["dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    if args.output_dir is None:
        output_dir = resolve_path(
            phase4["output_dir"]
        )
    else:
        output_dir = resolve_path(
            args.output_dir
        )

    checkpoint_dir = resolve_path(
        phase4["checkpoint_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    split = str(
        phase4.get(
            "sample_split",
            "train",
        )
    )

    manifest_path = (
        dataset_root
        / "manifests"
        / f"{split}.json"
    )

    dataset = ManifestDetectionDataset(
        manifest_path,
        image_source="reconstructed",
        return_metadata=True,
    )

    (
        sample_index,
        reconstructed_image,
        target,
        metadata,
    ) = find_non_empty_sample(
        dataset
    )

    tet = build_tet_from_config(
        config
    ).to("cpu")

    expected_parameter_count = (
        int(config["tet"]["channels"])
        * int(config["tet"]["height"])
        * int(config["tet"]["width"])
    )

    actual_parameter_count = (
        tet.parameter_count()
    )

    if actual_parameter_count != expected_parameter_count:
        raise AssertionError(
            "Unexpected TET parameter count: "
            f"expected {expected_parameter_count}, "
            f"got {actual_parameter_count}."
        )

    if actual_parameter_count != 768:
        raise AssertionError(
            "The configured 3x16x16 TET should contain 768 parameters."
        )

    enhanced_identity, tiled_identity = tet(
        reconstructed_image,
        return_tiled=True,
    )

    identity_max_absolute_error = float(
        (
            enhanced_identity
            - reconstructed_image
        )
        .detach()
        .abs()
        .max()
        .cpu()
        .item()
    )

    if identity_max_absolute_error != 0.0:
        raise AssertionError(
            "Zero-initialized TET did not preserve the input image."
        )

    if enhanced_identity.min().item() < 0.0:
        raise AssertionError(
            "Enhanced image contains values below zero."
        )

    if enhanced_identity.max().item() > 1.0:
        raise AssertionError(
            "Enhanced image contains values above one."
        )

    task_model, _ = (
        load_frozen_ssdlite_task_model(
            device="cpu",
            classification_weight=float(
                phase3["classification_weight"]
            ),
            bbox_regression_weight=float(
                phase3["bbox_regression_weight"]
            ),
            require_non_empty_targets=True,
        )
    )

    if task_model.trainable_parameter_count() != 0:
        raise AssertionError(
            "Detector contains trainable parameters."
        )

    tet.zero_grad(
        set_to_none=True
    )

    enhanced_for_loss = tet(
        reconstructed_image
    )

    loss_output = (
        task_model.compute_task_loss(
            images=[
                enhanced_for_loss
            ],
            targets=[
                target
            ],
        )
    )

    loss_output.total.backward()

    if tet.tile.grad is None:
        raise AssertionError(
            "TET parameter did not receive a gradient."
        )

    tet_gradient = (
        tet.tile.grad
        .detach()
        .to(torch.float32)
        .cpu()
    )

    if not torch.isfinite(
        tet_gradient
    ).all():
        raise AssertionError(
            "TET gradient contains NaN or Inf."
        )

    gradient_absolute_sum = float(
        tet_gradient
        .abs()
        .sum()
        .item()
    )

    gradient_absolute_mean = float(
        tet_gradient
        .abs()
        .mean()
        .item()
    )

    gradient_maximum_absolute = float(
        tet_gradient
        .abs()
        .max()
        .item()
    )

    if gradient_absolute_sum <= 0:
        raise AssertionError(
            "TET gradient is zero."
        )

    if task_model.parameter_gradient_count() != 0:
        raise AssertionError(
            "Frozen detector parameters received gradients."
        )

    checkpoint_path = (
        checkpoint_dir
        / "phase4_zero_initialized_tet.pt"
    )

    torch.save(
        {
            "phase": "phase4",
            "state_dict": tet.state_dict(),
            "configuration": {
                "channels": tet.channels,
                "tile_height": tet.tile_height,
                "tile_width": tet.tile_width,
                "initialization": tet.initialization,
                "clamp_output": tet.clamp_output,
            },
            "parameter_count": tet.parameter_count(),
            "note": (
                "Zero-initialized, untrained TET. "
                "The backward check computed gradients "
                "but no optimizer step was performed."
            ),
        },
        checkpoint_path,
    )

    gradient_image = signed_tensor_to_pil(
        tet_gradient,
        normalize=True,
    )

    gradient_image = gradient_image.resize(
        (
            320,
            320,
        ),
        resample=Image.Resampling.NEAREST,
    )

    gradient_image_path = (
        output_dir
        / "tet_gradient_tile.png"
    )

    gradient_image.save(
        gradient_image_path
    )

    demo_tet = build_tet_from_config(
        config
    ).to("cpu")

    demo_pattern = create_demo_tile(
        channels=demo_tet.channels,
        tile_height=demo_tet.tile_height,
        tile_width=demo_tet.tile_width,
        amplitude=float(
            phase4["demo_amplitude"]
        ),
    )

    with torch.no_grad():
        demo_tet.tile.copy_(
            demo_pattern
        )

        (
            demo_enhanced,
            demo_tiled,
        ) = demo_tet(
            reconstructed_image,
            return_tiled=True,
        )

    visualization_path = (
        output_dir
        / "phase4_demo_4col.png"
    )

    create_phase4_visualization(
        reference=reconstructed_image,
        base_tile=demo_tet.tile.detach(),
        tiled_tile=demo_tiled.detach(),
        enhanced=demo_enhanced.detach(),
        output_path=visualization_path,
        visualization_gain=float(
            phase4["visualization_gain"]
        ),
        overlay_gain=float(
            phase4["overlay_gain"]
        ),
    )

    result = {
        "sample_index": sample_index,
        "frame_name": metadata["frame_name"],
        "target_box_count": int(
            target["boxes"].shape[0]
        ),
        "tet_shape": list(
            tet.shape
        ),
        "tet_parameter_count": (
            tet.parameter_count()
        ),
        "identity_max_absolute_error": (
            identity_max_absolute_error
        ),
        "enhanced_minimum": float(
            enhanced_for_loss
            .detach()
            .min()
            .cpu()
            .item()
        ),
        "enhanced_maximum": float(
            enhanced_for_loss
            .detach()
            .max()
            .cpu()
            .item()
        ),
        "classification_loss": float(
            loss_output.classification
            .detach()
            .cpu()
            .item()
        ),
        "bbox_regression_loss": float(
            loss_output.bbox_regression
            .detach()
            .cpu()
            .item()
        ),
        "total_loss": float(
            loss_output.total
            .detach()
            .cpu()
            .item()
        ),
        "tet_gradient_absolute_sum": (
            gradient_absolute_sum
        ),
        "tet_gradient_absolute_mean": (
            gradient_absolute_mean
        ),
        "tet_gradient_maximum_absolute": (
            gradient_maximum_absolute
        ),
        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),
        "detector_parameters_with_gradients": (
            task_model.parameter_gradient_count()
        ),
        "optimizer_step_performed": False,
        "checkpoint": str(
            checkpoint_path
        ),
        "visualization": str(
            visualization_path
        ),
        "gradient_visualization": str(
            gradient_image_path
        ),
    }

    result_path = (
        output_dir
        / "phase4_check.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("========== PHASE 4 TET CHECK ==========")
    print("Frame:", metadata["frame_name"])
    print("Target boxes:", target["boxes"].shape[0])
    print("TET shape:", tet.shape)
    print("TET parameter count:", tet.parameter_count())
    print(
        "Identity max absolute error:",
        identity_max_absolute_error,
    )
    print(
        "Classification loss:",
        result["classification_loss"],
    )
    print(
        "BBox regression loss:",
        result["bbox_regression_loss"],
    )
    print(
        "Total loss:",
        result["total_loss"],
    )
    print(
        "TET gradient abs sum:",
        gradient_absolute_sum,
    )
    print(
        "TET gradient abs mean:",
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
    print("Checkpoint:", checkpoint_path)
    print("Visualization:", visualization_path)
    print("Result:", result_path)
    print("PHASE 4 TET CHECK: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 4 TET CHECK: FAIL: {error}",
            file=sys.stderr,
        )
        raise