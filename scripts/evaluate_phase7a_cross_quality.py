"""Evaluate a Q50-trained TET across multiple JPEG qualities.

For every validation image:

    Original
    JPEG Q30/Q50/Q75
    JPEG Q30/Q50/Q75 + the same trained TET

The detector remains frozen. No TET parameter is updated.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torchvision.transforms.functional import (
    pil_to_tensor,
)
from tqdm import tqdm

from tet_vcm.codec import encode_decode_jpeg
from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
)
from tet_vcm.detection.retention import (
    FilteredPrediction,
    RetentionMetrics,
    compute_pseudo_target_retention,
    filter_prediction,
)
from tet_vcm.detection.task_model import (
    load_frozen_ssdlite_task_model,
)
from tet_vcm.evaluation import (
    aggregate_quality_rows,
    create_phase7a_preview,
    load_trained_tet,
    normalize_jpeg_qualities,
)
from tet_vcm.tet.visualization import (
    tensor_to_pil,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Q50-trained TET across JPEG qualities."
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
        "--checkpoint",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--qualities",
        type=int,
        nargs="+",
        default=None,
        help="Optional JPEG quality override.",
    )

    parser.add_argument(
        "--training-quality",
        type=int,
        default=None,
        help="Quality used to train the supplied checkpoint.",
    )

    parser.add_argument(
        "--max-samples",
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


def pil_to_float_tensor(image) -> torch.Tensor:
    """Convert an RGB PIL image to CHW float32 in [0,1]."""

    return (
        pil_to_tensor(
            image.convert("RGB")
        )
        .to(torch.float32)
        .div(255.0)
    )


def add_loss_fields(
    row: dict[str, Any],
    *,
    prefix: str,
    values: dict[str, float],
) -> None:
    row[
        f"{prefix}_classification_loss"
    ] = values["classification"]

    row[
        f"{prefix}_bbox_regression_loss"
    ] = values["bbox_regression"]

    row[
        f"{prefix}_total_loss"
    ] = values["total"]


def add_retention_fields(
    row: dict[str, Any],
    *,
    prefix: str,
    prediction: FilteredPrediction,
    metrics: RetentionMetrics,
) -> None:
    row[
        f"{prefix}_prediction_count"
    ] = prediction.count

    row[
        f"{prefix}_matched_count"
    ] = metrics.matched_count

    row[
        f"{prefix}_retention_recall"
    ] = metrics.recall

    row[
        f"{prefix}_mean_matched_iou"
    ] = metrics.mean_matched_iou

    row[
        f"{prefix}_mean_matched_score"
    ] = metrics.mean_matched_score


def non_empty_indices(
    dataset: ManifestDetectionDataset,
) -> list[int]:
    """Find samples containing at least one pseudo-target."""

    return [
        index
        for index, sample in enumerate(dataset.samples)
        if len(sample.get("boxes", [])) > 0
    ]


def main() -> None:
    args = parse_args()

    config_path = resolve_path(
        args.config
    )

    config = load_config(
        config_path
    )

    phase3 = config["phase3"]
    phase7a = config["phase7a"]
    codec_config = config["codec"]
    runtime = config["runtime"]

    torch.set_num_threads(
        int(runtime.get("cpu_threads", 2))
    )

    torch.manual_seed(
        int(config["project"]["seed"])
    )

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase7a["dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    if args.checkpoint is None:
        checkpoint_path = resolve_path(
            phase7a["checkpoint_path"]
        )
    else:
        checkpoint_path = resolve_path(
            args.checkpoint
        )

    if args.output_dir is None:
        output_dir = resolve_path(
            phase7a["output_dir"]
        )
    else:
        output_dir = resolve_path(
            args.output_dir
        )

    if args.qualities is None:
        qualities = normalize_jpeg_qualities(
            phase7a["evaluation_qualities"]
        )
    else:
        qualities = normalize_jpeg_qualities(
            args.qualities
        )

    training_quality = (
        int(args.training_quality)
        if args.training_quality is not None
        else int(phase7a["training_quality"])
    )
    if not 1 <= training_quality <= 95:
        raise ValueError("--training-quality must be in [1, 95].")

    summary_path = (
        output_dir
        / "phase7a_summary.json"
    )

    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Phase 7A output already exists. "
            "Use --overwrite or select another output directory."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    split = str(
        phase7a["split"]
    )

    manifest_path = (
        dataset_root
        / "manifests"
        / f"{split}.json"
    )

    dataset = ManifestDetectionDataset(
        manifest_path,
        image_source="original",
        return_metadata=True,
    )

    selected_indices = non_empty_indices(
        dataset
    )

    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError(
                "--max-samples must be greater than zero."
            )

        selected_indices = selected_indices[
            :args.max_samples
        ]

    if not selected_indices:
        raise RuntimeError(
            "No non-empty validation samples were found."
        )

    task_model, categories = (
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

    tet, checkpoint = load_trained_tet(
        config=config,
        checkpoint_path=checkpoint_path,
        device="cpu",
    )

    score_threshold = float(
        phase7a["prediction_score_threshold"]
    )

    max_detections = int(
        phase7a["prediction_max_detections"]
    )

    iou_threshold = float(
        phase7a["retention_iou_threshold"]
    )

    preview_count = int(
        phase7a["preview_count_per_quality"]
    )

    overlay_gain = float(
        phase7a["overlay_gain"]
    )

    overlay_alpha = float(
        phase7a["overlay_alpha"]
    )

    subsampling = int(
        codec_config.get(
            "subsampling",
            2,
        )
    )

    optimize = bool(
        codec_config.get(
            "optimize",
            False,
        )
    )

    rows_by_quality: dict[
        int,
        list[dict[str, Any]],
    ] = {
        quality: []
        for quality in qualities
    }

    preview_counts = {
        quality: 0
        for quality in qualities
    }

    previews_root = (
        output_dir
        / "previews"
    )

    for quality in qualities:
        (
            previews_root
            / f"q{quality}"
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    print("========== PHASE 7A CROSS-QUALITY ==========")
    print("Dataset:", dataset_root)
    print("Split:", split)
    print("Checkpoint:", checkpoint_path)
    print(
        "Checkpoint iteration:",
        checkpoint.get("iteration", "unknown"),
    )
    print(
        "TET training quality:",
        training_quality,
    )
    print("Evaluation qualities:", qualities)
    print("Validation samples:", len(selected_indices))
    print("TET shape:", tuple(tet.tile.shape))
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print()

    start_time = time.perf_counter()

    progress = tqdm(
        selected_indices,
        desc="Evaluating qualities",
        unit="frame",
    )

    for dataset_index in progress:
        (
            original_tensor,
            target,
            metadata,
        ) = dataset[dataset_index]

        frame_name = metadata["frame_name"]

        with torch.no_grad():
            original_loss = (
                task_model.compute_task_loss(
                    images=[original_tensor],
                    targets=[target],
                )
            )

        original_prediction_raw = (
            task_model.predict(
                [original_tensor]
            )[0]
        )

        original_prediction = filter_prediction(
            original_prediction_raw,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

        original_retention = (
            compute_pseudo_target_retention(
                target_boxes=target["boxes"],
                target_labels=target["labels"],
                prediction=original_prediction,
                iou_threshold=iou_threshold,
            )
        )

        original_values = (
            original_loss.as_float_dict()
        )

        original_pil = tensor_to_pil(
            original_tensor
        )

        for quality in qualities:
            codec_result = encode_decode_jpeg(
                original_pil,
                quality=quality,
                subsampling=subsampling,
                optimize=optimize,
            )

            reconstructed_tensor = (
                pil_to_float_tensor(
                    codec_result.reconstructed
                )
            )

            with torch.no_grad():
                enhanced_tensor = tet(
                    reconstructed_tensor
                )

                reconstructed_loss = (
                    task_model.compute_task_loss(
                        images=[reconstructed_tensor],
                        targets=[target],
                    )
                )

                enhanced_loss = (
                    task_model.compute_task_loss(
                        images=[enhanced_tensor],
                        targets=[target],
                    )
                )

            reconstructed_prediction = filter_prediction(
                task_model.predict(
                    [reconstructed_tensor]
                )[0],
                score_threshold=score_threshold,
                max_detections=max_detections,
            )

            enhanced_prediction = filter_prediction(
                task_model.predict(
                    [enhanced_tensor]
                )[0],
                score_threshold=score_threshold,
                max_detections=max_detections,
            )

            reconstructed_retention = (
                compute_pseudo_target_retention(
                    target_boxes=target["boxes"],
                    target_labels=target["labels"],
                    prediction=reconstructed_prediction,
                    iou_threshold=iou_threshold,
                )
            )

            enhanced_retention = (
                compute_pseudo_target_retention(
                    target_boxes=target["boxes"],
                    target_labels=target["labels"],
                    prediction=enhanced_prediction,
                    iou_threshold=iou_threshold,
                )
            )

            reconstructed_values = (
                reconstructed_loss.as_float_dict()
            )

            enhanced_values = (
                enhanced_loss.as_float_dict()
            )

            row: dict[str, Any] = {
                "frame_name": frame_name,
                "frame_index": int(
                    metadata["frame_index"]
                ),
                "jpeg_quality": quality,
                "target_count": int(
                    target["boxes"].shape[0]
                ),
                "encoded_size_bytes": (
                    codec_result.encoded_size_bytes
                ),
                "bits_per_pixel": (
                    codec_result.bits_per_pixel
                ),
            }

            add_loss_fields(
                row,
                prefix="original",
                values=original_values,
            )

            add_loss_fields(
                row,
                prefix="reconstructed",
                values=reconstructed_values,
            )

            add_loss_fields(
                row,
                prefix="enhanced",
                values=enhanced_values,
            )

            add_retention_fields(
                row,
                prefix="original",
                prediction=original_prediction,
                metrics=original_retention,
            )

            add_retention_fields(
                row,
                prefix="reconstructed",
                prediction=reconstructed_prediction,
                metrics=reconstructed_retention,
            )

            add_retention_fields(
                row,
                prefix="enhanced",
                prediction=enhanced_prediction,
                metrics=enhanced_retention,
            )

            row["tet_total_loss_improvement"] = (
                reconstructed_values["total"]
                - enhanced_values["total"]
            )

            row[
                "tet_retention_recall_improvement"
            ] = (
                enhanced_retention.recall
                - reconstructed_retention.recall
            )

            row["tet_matched_iou_improvement"] = (
                enhanced_retention.mean_matched_iou
                - reconstructed_retention.mean_matched_iou
            )

            row["tet_matched_score_improvement"] = (
                enhanced_retention.mean_matched_score
                - reconstructed_retention.mean_matched_score
            )

            rows_by_quality[quality].append(
                row
            )

            if preview_counts[quality] < preview_count:
                preview = create_phase7a_preview(
                    original_tensor=original_tensor,
                    reconstructed_tensor=(
                        reconstructed_tensor
                    ),
                    enhanced_tensor=enhanced_tensor,
                    original_prediction=(
                        original_prediction
                    ),
                    reconstructed_prediction=(
                        reconstructed_prediction
                    ),
                    enhanced_prediction=(
                        enhanced_prediction
                    ),
                    categories=categories,
                    jpeg_quality=quality,
                    overlay_gain=overlay_gain,
                    overlay_alpha=overlay_alpha,
                )

                preview.save(
                    previews_root
                    / f"q{quality}"
                    / (
                        f"{Path(frame_name).stem}"
                        f"_q{quality}_phase7a_4col.png"
                    )
                )

                preview_counts[quality] += 1

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    all_rows = [
        row
        for quality in qualities
        for row in rows_by_quality[quality]
    ]

    aggregates = [
        aggregate_quality_rows(
            rows_by_quality[quality]
        )
        for quality in qualities
    ]

    per_frame_path = (
        output_dir
        / "phase7a_per_frame.csv"
    )

    with per_frame_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(
                all_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    quality_summary_path = (
        output_dir
        / "phase7a_quality_summary.csv"
    )

    with quality_summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(
                aggregates[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(aggregates)

    best_loss_quality = max(
        aggregates,
        key=lambda item: float(
            item[
                "mean_tet_total_loss_improvement"
            ]
        ),
    )

    summary = {
        "dataset_root": str(dataset_root),
        "split": split,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_iteration": checkpoint.get(
            "iteration"
        ),
        "training_quality": training_quality,
        "evaluation_qualities": qualities,
        "sample_count_per_quality": len(
            selected_indices
        ),
        "quality_results": aggregates,
        "quality_with_largest_mean_loss_improvement": (
            best_loss_quality["jpeg_quality"]
        ),
        "tet_statistics": tet.statistics(),
        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),
        "elapsed_seconds": elapsed_seconds,
        "metric_note": (
            "Cross-quality evaluation using fixed pseudo-labels, "
            "a JPEG surrogate codec, and frozen SSDLite. "
            "Not official COCO mAP and not paper-equivalent."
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
    print("========== PHASE 7A RESULT ==========")

    for aggregate in aggregates:
        print(
            f"Q{aggregate['jpeg_quality']}:"
            f" JPEG loss="
            f"{aggregate['mean_reconstructed_total_loss']:.6f}"
            f" | TET loss="
            f"{aggregate['mean_enhanced_total_loss']:.6f}"
            f" | improvement="
            f"{aggregate['mean_tet_total_loss_improvement']:+.6f}"
            f" | recall improvement="
            f"{aggregate['mean_tet_retention_recall_improvement']:+.6f}"
        )

    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print("Per-frame CSV:", per_frame_path)
    print("Quality summary:", quality_summary_path)
    print("Summary JSON:", summary_path)
    print("Previews:", previews_root)
    print("PHASE 7A CROSS-QUALITY EVALUATION: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 7A CROSS-QUALITY EVALUATION: FAIL: {error}",
            file=sys.stderr,
        )
        raise
