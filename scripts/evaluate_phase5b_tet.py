"""Evaluate Original, JPEG Q50, and JPEG Q50 + trained TET.

The script evaluates a fixed pseudo-label validation set using frozen
SSDLite and produces:

- per-frame CSV;
- aggregate JSON summary;
- four-column visual previews;
- task-loss and pseudo-target-retention comparisons.

This is a JPEG-surrogate pseudo-label PoC, not official COCO mAP.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
import sys
import time
from typing import Any

import torch
from tqdm import tqdm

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
    create_phase5b_preview,
    load_trained_tet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Phase 5 TET."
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


def mean_field(
    rows: list[dict[str, Any]],
    field: str,
) -> float:
    """Calculate the mean of one numeric result field."""

    return float(
        fmean(
            float(row[field])
            for row in rows
        )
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


def main() -> None:
    args = parse_args()

    config_path = resolve_path(
        args.config
    )

    config = load_config(
        config_path
    )

    phase3 = config["phase3"]
    phase5b = config["phase5b"]
    runtime = config["runtime"]

    torch.set_num_threads(
        int(runtime.get("cpu_threads", 2))
    )

    torch.manual_seed(
        int(config["project"]["seed"])
    )

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase5b["dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    if args.checkpoint is None:
        checkpoint_path = resolve_path(
            phase5b["checkpoint_path"]
        )
    else:
        checkpoint_path = resolve_path(
            args.checkpoint
        )

    if args.output_dir is None:
        output_dir = resolve_path(
            phase5b["output_dir"]
        )
    else:
        output_dir = resolve_path(
            args.output_dir
        )

    summary_path = (
        output_dir
        / "phase5b_summary.json"
    )

    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Phase 5B output already exists. "
            "Use --overwrite or select another --output-dir."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    previews_dir = (
        output_dir
        / "previews"
    )

    previews_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    split = str(
        phase5b["split"]
    )

    manifest_path = (
        dataset_root
        / "manifests"
        / f"{split}.json"
    )

    original_dataset = ManifestDetectionDataset(
        manifest_path,
        image_source="original",
        return_metadata=True,
    )

    reconstructed_dataset = ManifestDetectionDataset(
        manifest_path,
        image_source="reconstructed",
        return_metadata=True,
    )

    if len(original_dataset) != len(reconstructed_dataset):
        raise AssertionError(
            "Original/reconstructed dataset lengths differ."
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
        phase5b["prediction_score_threshold"]
    )

    max_detections = int(
        phase5b["prediction_max_detections"]
    )

    iou_threshold = float(
        phase5b["retention_iou_threshold"]
    )

    preview_count = int(
        phase5b["preview_count"]
    )

    overlay_gain = float(
        phase5b["overlay_gain"]
    )

    overlay_alpha = float(
        phase5b["overlay_alpha"]
    )

    rows: list[dict[str, Any]] = []
    skipped_empty_frames: list[str] = []

    start_time = time.perf_counter()

    print("========== PHASE 5B TET EVALUATION ==========")
    print("Dataset:", dataset_root)
    print("Split:", split)
    print("Checkpoint:", checkpoint_path)
    print(
        "Checkpoint iteration:",
        checkpoint.get("iteration", "unknown"),
    )
    print("Validation samples:", len(original_dataset))
    print("TET shape:", tuple(tet.tile.shape))
    print("TET statistics:", tet.statistics())
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print()

    progress = tqdm(
        range(len(original_dataset)),
        desc="Evaluating trained TET",
        unit="frame",
    )

    for index in progress:
        (
            original_tensor,
            original_target,
            original_metadata,
        ) = original_dataset[index]

        (
            reconstructed_tensor,
            reconstructed_target,
            reconstructed_metadata,
        ) = reconstructed_dataset[index]

        frame_name = original_metadata[
            "frame_name"
        ]

        if (
            frame_name
            != reconstructed_metadata["frame_name"]
        ):
            raise AssertionError(
                "Original/reconstructed frame alignment failed."
            )

        if original_target["boxes"].shape[0] == 0:
            skipped_empty_frames.append(
                frame_name
            )
            continue

        if (
            args.max_samples is not None
            and len(rows) >= args.max_samples
        ):
            break

        with torch.no_grad():
            enhanced_tensor = tet(
                reconstructed_tensor
            )

            original_loss = (
                task_model.compute_task_loss(
                    images=[original_tensor],
                    targets=[original_target],
                )
            )

            reconstructed_loss = (
                task_model.compute_task_loss(
                    images=[reconstructed_tensor],
                    targets=[reconstructed_target],
                )
            )

            enhanced_loss = (
                task_model.compute_task_loss(
                    images=[enhanced_tensor],
                    targets=[reconstructed_target],
                )
            )

        original_prediction_raw = (
            task_model.predict(
                [original_tensor]
            )[0]
        )

        reconstructed_prediction_raw = (
            task_model.predict(
                [reconstructed_tensor]
            )[0]
        )

        enhanced_prediction_raw = (
            task_model.predict(
                [enhanced_tensor]
            )[0]
        )

        original_prediction = filter_prediction(
            original_prediction_raw,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

        reconstructed_prediction = filter_prediction(
            reconstructed_prediction_raw,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

        enhanced_prediction = filter_prediction(
            enhanced_prediction_raw,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )

        original_retention = (
            compute_pseudo_target_retention(
                target_boxes=original_target["boxes"],
                target_labels=original_target["labels"],
                prediction=original_prediction,
                iou_threshold=iou_threshold,
            )
        )

        reconstructed_retention = (
            compute_pseudo_target_retention(
                target_boxes=reconstructed_target["boxes"],
                target_labels=reconstructed_target["labels"],
                prediction=reconstructed_prediction,
                iou_threshold=iou_threshold,
            )
        )

        enhanced_retention = (
            compute_pseudo_target_retention(
                target_boxes=reconstructed_target["boxes"],
                target_labels=reconstructed_target["labels"],
                prediction=enhanced_prediction,
                iou_threshold=iou_threshold,
            )
        )

        original_values = (
            original_loss.as_float_dict()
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
                original_metadata["frame_index"]
            ),
            "target_count": int(
                original_target["boxes"].shape[0]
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

        row["tet_retention_recall_improvement"] = (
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

        rows.append(row)

        if len(rows) <= preview_count:
            preview = create_phase5b_preview(
                original_tensor=original_tensor,
                reconstructed_tensor=reconstructed_tensor,
                enhanced_tensor=enhanced_tensor,
                original_prediction=original_prediction,
                reconstructed_prediction=reconstructed_prediction,
                enhanced_prediction=enhanced_prediction,
                categories=categories,
                overlay_gain=overlay_gain,
                overlay_alpha=overlay_alpha,
            )

            preview.save(
                previews_dir
                / (
                    f"{Path(frame_name).stem}"
                    "_phase5b_4col.png"
                )
            )

    if not rows:
        raise RuntimeError(
            "No non-empty validation samples were evaluated."
        )

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    csv_path = (
        output_dir
        / "phase5b_per_frame.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset_root": str(dataset_root),
        "split": split,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_iteration": checkpoint.get(
            "iteration"
        ),
        "evaluated_samples": len(rows),
        "skipped_empty_frames": skipped_empty_frames,

        "mean_original_total_loss": mean_field(
            rows,
            "original_total_loss",
        ),

        "mean_reconstructed_total_loss": mean_field(
            rows,
            "reconstructed_total_loss",
        ),

        "mean_enhanced_total_loss": mean_field(
            rows,
            "enhanced_total_loss",
        ),

        "mean_tet_total_loss_improvement": mean_field(
            rows,
            "tet_total_loss_improvement",
        ),

        "mean_original_retention_recall": mean_field(
            rows,
            "original_retention_recall",
        ),

        "mean_reconstructed_retention_recall": mean_field(
            rows,
            "reconstructed_retention_recall",
        ),

        "mean_enhanced_retention_recall": mean_field(
            rows,
            "enhanced_retention_recall",
        ),

        "mean_tet_retention_recall_improvement": mean_field(
            rows,
            "tet_retention_recall_improvement",
        ),

        "mean_reconstructed_matched_iou": mean_field(
            rows,
            "reconstructed_mean_matched_iou",
        ),

        "mean_enhanced_matched_iou": mean_field(
            rows,
            "enhanced_mean_matched_iou",
        ),

        "mean_tet_matched_iou_improvement": mean_field(
            rows,
            "tet_matched_iou_improvement",
        ),

        "mean_reconstructed_matched_score": mean_field(
            rows,
            "reconstructed_mean_matched_score",
        ),

        "mean_enhanced_matched_score": mean_field(
            rows,
            "enhanced_mean_matched_score",
        ),

        "mean_tet_matched_score_improvement": mean_field(
            rows,
            "tet_matched_score_improvement",
        ),

        "tet_statistics": tet.statistics(),

        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),

        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "elapsed_seconds": elapsed_seconds,

        "metric_note": (
            "Pseudo-target retention and frozen-detector task-loss "
            "diagnostics. These results are not official COCO mAP "
            "and are not paper-equivalent."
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

    skipped_path = (
        output_dir
        / "skipped_empty_frames.txt"
    )

    skipped_path.write_text(
        "\n".join(
            skipped_empty_frames
        )
        + (
            "\n"
            if skipped_empty_frames
            else ""
        ),
        encoding="utf-8",
    )

    print()
    print("========== PHASE 5B RESULT ==========")
    print("Evaluated samples:", len(rows))
    print(
        "Original mean total loss:",
        summary["mean_original_total_loss"],
    )
    print(
        "JPEG mean total loss:",
        summary["mean_reconstructed_total_loss"],
    )
    print(
        "TET mean total loss:",
        summary["mean_enhanced_total_loss"],
    )
    print(
        "TET loss improvement:",
        summary[
            "mean_tet_total_loss_improvement"
        ],
    )
    print(
        "JPEG retention recall:",
        summary[
            "mean_reconstructed_retention_recall"
        ],
    )
    print(
        "TET retention recall:",
        summary[
            "mean_enhanced_retention_recall"
        ],
    )
    print(
        "TET retention improvement:",
        summary[
            "mean_tet_retention_recall_improvement"
        ],
    )
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print("CSV:", csv_path)
    print("Summary:", summary_path)
    print("Previews:", previews_dir)
    print("PHASE 5B TET EVALUATION: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 5B TET EVALUATION: FAIL: {error}",
            file=sys.stderr,
        )
        raise