"""Train one global Task Enhancement Tile using frozen SSDLite loss.

Only the 3x16x16 TET is optimized. The detector remains frozen.

Outputs:

- best and final TET checkpoints;
- per-iteration CSV history;
- JSON training summary;
- visualizations of best and final tiles.

This is a JPEG-surrogate and pseudo-label PoC, not paper-equivalent.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
from statistics import fmean
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
)
from tet_vcm.detection.task_model import (
    FrozenDetectionTaskModel,
    load_frozen_ssdlite_task_model,
)
from tet_vcm.tet import (
    TaskEnhancementTile,
    build_tet_from_config,
    signed_tensor_to_pil,
)
from tet_vcm.training import (
    build_tet_objective,
    build_tet_optimizer,
    constrain_tet_,
    optimizer_parameter_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Phase 5 Task Enhancement Tile."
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

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--validate-every",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def resolve_path(
    path: str | Path,
) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def find_non_empty_indices(
    dataset: ManifestDetectionDataset,
) -> list[int]:
    """Return dataset indices containing at least one target box."""

    indices: list[int] = []

    for index, sample in enumerate(
        dataset.samples
    ):
        if len(sample.get("boxes", [])) > 0:
            indices.append(index)

    return indices


def limit_indices(
    indices: list[int],
    maximum: int | None,
) -> list[int]:
    if maximum is None:
        return indices

    if maximum <= 0:
        raise ValueError(
            "Sample limits must be greater than zero."
        )

    return indices[:maximum]


def evaluate_mean_task_loss(
    *,
    task_model: FrozenDetectionTaskModel,
    tet: TaskEnhancementTile,
    dataset: ManifestDetectionDataset,
    indices: list[int],
) -> dict[str, float]:
    """Evaluate mean enhanced-image task loss without optimizer steps."""

    classification_values: list[float] = []
    bbox_values: list[float] = []
    total_values: list[float] = []

    with torch.no_grad():
        for index in indices:
            image, target, _ = dataset[index]

            enhanced = tet(
                image
            )

            loss_output = (
                task_model.compute_task_loss(
                    images=[enhanced],
                    targets=[target],
                )
            )

            values = (
                loss_output.as_float_dict()
            )

            classification_values.append(
                values["classification"]
            )

            bbox_values.append(
                values["bbox_regression"]
            )

            total_values.append(
                values["total"]
            )

    if not total_values:
        raise RuntimeError(
            "No validation samples were evaluated."
        )

    return {
        "classification": float(
            fmean(classification_values)
        ),
        "bbox_regression": float(
            fmean(bbox_values)
        ),
        "total": float(
            fmean(total_values)
        ),
        "sample_count": len(total_values),
    }


def save_checkpoint(
    *,
    path: Path,
    tet: TaskEnhancementTile,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    validation: dict[str, float],
    configuration: dict[str, Any],
    note: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "phase": "phase5",
            "iteration": int(iteration),
            "state_dict": tet.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "validation": validation,
            "tile_statistics": tet.statistics(),
            "configuration": configuration,
            "note": note,
        },
        path,
    )


def save_tile_visualization(
    *,
    tile: torch.Tensor,
    path: Path,
) -> None:
    image = signed_tensor_to_pil(
        tile,
        normalize=True,
    )

    image = image.resize(
        (320, 320),
        resample=Image.Resampling.NEAREST,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(path)


def main() -> None:
    args = parse_args()

    config_path = resolve_path(
        args.config
    )

    config = load_config(
        config_path
    )

    phase3 = config["phase3"]
    phase5 = config["phase5"]
    runtime = config["runtime"]

    cpu_threads = int(
        runtime.get(
            "cpu_threads",
            2,
        )
    )

    torch.set_num_threads(
        cpu_threads
    )

    seed = int(
        config["project"]["seed"]
    )

    torch.manual_seed(seed)

    random_generator = random.Random(
        seed
    )

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase5["dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    if args.output_dir is None:
        output_dir = resolve_path(
            phase5["output_dir"]
        )
    else:
        output_dir = resolve_path(
            args.output_dir
        )

    if args.checkpoint_dir is None:
        checkpoint_dir = resolve_path(
            phase5["checkpoint_dir"]
        )
    else:
        checkpoint_dir = resolve_path(
            args.checkpoint_dir
        )

    summary_path = (
        output_dir
        / "phase5_training_summary.json"
    )

    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Phase 5 output already exists. "
            "Use --overwrite or select another --output-dir."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_split = str(
        phase5["train_split"]
    )

    validation_split = str(
        phase5["validation_split"]
    )

    train_dataset = ManifestDetectionDataset(
        dataset_root
        / "manifests"
        / f"{train_split}.json",
        image_source="reconstructed",
        return_metadata=True,
    )

    validation_dataset = (
        ManifestDetectionDataset(
            dataset_root
            / "manifests"
            / f"{validation_split}.json",
            image_source="reconstructed",
            return_metadata=True,
        )
    )

    train_indices = find_non_empty_indices(
        train_dataset
    )

    validation_indices = (
        find_non_empty_indices(
            validation_dataset
        )
    )

    train_indices = limit_indices(
        train_indices,
        args.max_train_samples,
    )

    validation_indices = limit_indices(
        validation_indices,
        args.max_validation_samples,
    )

    if not train_indices:
        raise RuntimeError(
            "No non-empty training samples were found."
        )

    if not validation_indices:
        raise RuntimeError(
            "No non-empty validation samples were found."
        )

    iterations = (
        int(args.iterations)
        if args.iterations is not None
        else int(phase5["iterations"])
    )

    validate_every = (
        int(args.validate_every)
        if args.validate_every is not None
        else int(phase5["validate_every"])
    )

    if iterations <= 0:
        raise ValueError(
            "iterations must be greater than zero."
        )

    if validate_every <= 0:
        raise ValueError(
            "validate_every must be greater than zero."
        )

    learning_rate = float(
        phase5["learning_rate"]
    )

    task_weight = float(
        phase5["task_loss_weight"]
    )

    l2_weight = float(
        phase5["tile_l2_weight"]
    )

    tv_weight = float(
        phase5["tile_tv_weight"]
    )

    gradient_clip_norm = float(
        phase5["gradient_clip_norm"]
    )

    maximum_tile_absolute_value = float(
        phase5["max_tile_absolute_value"]
    )

    log_every = int(
        phase5.get(
            "log_every",
            1,
        )
    )

    tet = build_tet_from_config(
        config
    ).to("cpu")

    task_model, _ = (
        load_frozen_ssdlite_task_model(
            device="cpu",
            classification_weight=float(
                phase3[
                    "classification_weight"
                ]
            ),
            bbox_regression_weight=float(
                phase3[
                    "bbox_regression_weight"
                ]
            ),
            require_non_empty_targets=True,
        )
    )

    if task_model.trainable_parameter_count() != 0:
        raise AssertionError(
            "Detector contains trainable parameters."
        )

    optimizer = build_tet_optimizer(
        tet,
        optimizer_name=str(
            phase5["optimizer"]
        ),
        learning_rate=learning_rate,
        weight_decay=float(
            phase5["weight_decay"]
        ),
    )

    tet_parameter_ids = {
        id(parameter)
        for parameter in tet.parameters()
        if parameter.requires_grad
    }

    if (
        optimizer_parameter_ids(optimizer)
        != tet_parameter_ids
    ):
        raise AssertionError(
            "Optimizer contains parameters outside the TET."
        )

    objective_configuration = {
        "task_weight": task_weight,
        "l2_weight": l2_weight,
        "total_variation_weight": tv_weight,
        "maximum_tile_absolute_value": (
            maximum_tile_absolute_value
        ),
        "gradient_clip_norm": gradient_clip_norm,
        "learning_rate": learning_rate,
        "optimizer": str(
            phase5["optimizer"]
        ),
    }

    print("========== PHASE 5 TET TRAINING ==========")
    print("Dataset:", dataset_root)
    print("Train samples:", len(train_indices))
    print(
        "Validation samples:",
        len(validation_indices),
    )
    print("Iterations:", iterations)
    print("Learning rate:", learning_rate)
    print("TET parameters:", tet.parameter_count())
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print(
        "Maximum tile absolute value:",
        maximum_tile_absolute_value,
    )
    print()

    start_time = time.perf_counter()

    initial_validation = (
        evaluate_mean_task_loss(
            task_model=task_model,
            tet=tet,
            dataset=validation_dataset,
            indices=validation_indices,
        )
    )

    print(
        "Initial validation total loss:",
        initial_validation["total"],
    )

    best_checkpoint_path = (
        checkpoint_dir
        / "phase5_best_tet.pt"
    )

    final_checkpoint_path = (
        checkpoint_dir
        / "phase5_final_tet.pt"
    )

    save_checkpoint(
        path=best_checkpoint_path,
        tet=tet,
        optimizer=optimizer,
        iteration=0,
        validation=initial_validation,
        configuration=objective_configuration,
        note=(
            "Initial zero-TET baseline. It remains the best "
            "checkpoint unless training improves validation loss."
        ),
    )

    best_validation = dict(
        initial_validation
    )

    best_iteration = 0

    history: list[
        dict[str, Any]
    ] = []

    sample_order = list(
        train_indices
    )

    random_generator.shuffle(
        sample_order
    )

    sample_cursor = 0

    progress = tqdm(
        range(1, iterations + 1),
        desc="Training TET",
        unit="iteration",
    )

    for iteration in progress:
        if sample_cursor >= len(sample_order):
            sample_order = list(
                train_indices
            )

            random_generator.shuffle(
                sample_order
            )

            sample_cursor = 0

        sample_index = sample_order[
            sample_cursor
        ]

        sample_cursor += 1

        (
            reconstructed_image,
            target,
            metadata,
        ) = train_dataset[
            sample_index
        ]

        optimizer.zero_grad(
            set_to_none=True
        )

        enhanced_image = tet(
            reconstructed_image
        )

        task_loss_output = (
            task_model.compute_task_loss(
                images=[enhanced_image],
                targets=[target],
            )
        )

        objective = build_tet_objective(
            task_loss=task_loss_output.total,
            tile=tet.tile,
            task_weight=task_weight,
            l2_weight=l2_weight,
            total_variation_weight=tv_weight,
        )

        objective.total.backward()

        if tet.tile.grad is None:
            raise AssertionError(
                "TET did not receive a gradient."
            )

        if not torch.isfinite(
            tet.tile.grad
        ).all():
            raise FloatingPointError(
                "TET gradient contains NaN or Inf."
            )

        gradient_absolute_mean = float(
            tet.tile.grad
            .detach()
            .abs()
            .mean()
            .cpu()
            .item()
        )

        gradient_norm_before_clip = float(
            torch.nn.utils.clip_grad_norm_(
                list(tet.parameters()),
                max_norm=gradient_clip_norm,
            )
            .detach()
            .cpu()
            .item()
        )

        optimizer.step()

        constrain_tet_(
            tet,
            maximum_absolute_value=(
                maximum_tile_absolute_value
            ),
        )

        if not torch.isfinite(
            tet.tile
        ).all():
            raise FloatingPointError(
                "TET contains NaN or Inf after optimizer step."
            )

        if task_model.parameter_gradient_count() != 0:
            raise AssertionError(
                "Frozen detector parameters received gradients."
            )

        objective_values = (
            objective.as_float_dict()
        )

        task_values = (
            task_loss_output.as_float_dict()
        )

        tile_statistics = (
            tet.statistics()
        )

        record: dict[str, Any] = {
            "iteration": iteration,
            "frame_name": metadata[
                "frame_name"
            ],
            "target_box_count": int(
                target["boxes"].shape[0]
            ),
            "classification_loss": (
                task_values["classification"]
            ),
            "bbox_regression_loss": (
                task_values["bbox_regression"]
            ),
            "task_loss": (
                objective_values["task"]
            ),
            "tile_l2_loss": (
                objective_values["l2"]
            ),
            "tile_tv_loss": (
                objective_values[
                    "total_variation"
                ]
            ),
            "objective_loss": (
                objective_values["total"]
            ),
            "gradient_absolute_mean": (
                gradient_absolute_mean
            ),
            "gradient_norm_before_clip": (
                gradient_norm_before_clip
            ),
            "tile_minimum": (
                tile_statistics["minimum"]
            ),
            "tile_maximum": (
                tile_statistics["maximum"]
            ),
            "tile_mean": (
                tile_statistics["mean"]
            ),
            "tile_standard_deviation": (
                tile_statistics[
                    "standard_deviation"
                ]
            ),
            "validation_total_loss": "",
        }

        should_validate = (
            iteration % validate_every == 0
            or iteration == iterations
        )

        if should_validate:
            validation = (
                evaluate_mean_task_loss(
                    task_model=task_model,
                    tet=tet,
                    dataset=validation_dataset,
                    indices=validation_indices,
                )
            )

            record[
                "validation_total_loss"
            ] = validation["total"]

            if (
                validation["total"]
                < best_validation["total"]
            ):
                best_validation = dict(
                    validation
                )

                best_iteration = iteration

                save_checkpoint(
                    path=best_checkpoint_path,
                    tet=tet,
                    optimizer=optimizer,
                    iteration=iteration,
                    validation=validation,
                    configuration=(
                        objective_configuration
                    ),
                    note=(
                        "Best validation checkpoint observed "
                        "during Phase 5 training."
                    ),
                )

        history.append(record)

        progress.set_postfix(
            task=f"{objective_values['task']:.4f}",
            tile=f"{tile_statistics['mean_absolute_value']:.6f}",
        )

        if (
            log_every > 0
            and iteration % log_every == 0
        ):
            print(
                f"\nIteration {iteration}/{iterations}"
                f" | frame={metadata['frame_name']}"
                f" | task={objective_values['task']:.6f}"
                f" | objective={objective_values['total']:.6f}"
                f" | tile_abs_mean="
                f"{tile_statistics['mean_absolute_value']:.8f}"
            )

    final_validation = (
        evaluate_mean_task_loss(
            task_model=task_model,
            tet=tet,
            dataset=validation_dataset,
            indices=validation_indices,
        )
    )

    save_checkpoint(
        path=final_checkpoint_path,
        tet=tet,
        optimizer=optimizer,
        iteration=iterations,
        validation=final_validation,
        configuration=objective_configuration,
        note=(
            "Final TET state after all configured optimizer steps."
        ),
    )

    final_tile_statistics = (
        tet.statistics()
    )

    save_tile_visualization(
        tile=tet.tile.detach(),
        path=(
            output_dir
            / "phase5_final_tet_16x16.png"
        ),
    )

    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location="cpu",
    )

    tet.load_state_dict(
        best_checkpoint["state_dict"]
    )

    best_tile_statistics = (
        tet.statistics()
    )

    save_tile_visualization(
        tile=tet.tile.detach(),
        path=(
            output_dir
            / "phase5_best_tet_16x16.png"
        ),
    )

    history_path = (
        output_dir
        / "phase5_training_history.csv"
    )

    if history:
        with history_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=list(
                    history[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(
                history
            )

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    best_improvement = (
        initial_validation["total"]
        - best_validation["total"]
    )

    summary = {
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "dataset_root": str(
            dataset_root
        ),
        "train_sample_count": len(
            train_indices
        ),
        "validation_sample_count": len(
            validation_indices
        ),
        "iterations": iterations,
        "tet_parameter_count": (
            tet.parameter_count()
        ),
        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),
        "initial_validation": (
            initial_validation
        ),
        "final_validation": (
            final_validation
        ),
        "best_validation": (
            best_validation
        ),
        "best_iteration": (
            best_iteration
        ),
        "best_validation_improvement": (
            best_improvement
        ),
        "final_tile_statistics": (
            final_tile_statistics
        ),
        "best_tile_statistics": (
            best_tile_statistics
        ),
        "best_checkpoint": str(
            best_checkpoint_path
        ),
        "final_checkpoint": str(
            final_checkpoint_path
        ),
        "history_csv": str(
            history_path
        ),
        "elapsed_seconds": (
            elapsed_seconds
        ),
        "objective_configuration": (
            objective_configuration
        ),
        "metric_note": (
            "Pseudo-label frozen-detector task loss using "
            "a JPEG surrogate codec; not official COCO mAP "
            "and not paper-equivalent."
        ),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("========== PHASE 5 TRAINING RESULT ==========")
    print(
        "Initial validation loss:",
        initial_validation["total"],
    )
    print(
        "Final validation loss:",
        final_validation["total"],
    )
    print(
        "Best validation loss:",
        best_validation["total"],
    )
    print(
        "Best iteration:",
        best_iteration,
    )
    print(
        "Best improvement:",
        best_improvement,
    )
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print(
        "Best checkpoint:",
        best_checkpoint_path,
    )
    print(
        "Final checkpoint:",
        final_checkpoint_path,
    )
    print(
        "History:",
        history_path,
    )
    print(
        "Summary:",
        summary_path,
    )
    print(
        "Elapsed:",
        f"{elapsed_seconds:.2f} seconds",
    )
    print("PHASE 5 TET TRAINING: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 5 TET TRAINING: FAIL: {error}",
            file=sys.stderr,
        )
        raise