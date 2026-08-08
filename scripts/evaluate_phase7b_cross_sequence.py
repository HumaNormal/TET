"""Evaluate a BasketballPass-trained TET on an unseen sequence.

For each selected unseen-sequence frame:

1. Letterbox the original frame to 320x320.
2. Generate pseudo-targets from high-confidence original predictions.
3. Encode and decode the frame using JPEG Q50.
4. Apply the trained TET to the JPEG reconstruction.
5. Compare JPEG against JPEG + TET using frozen SSDLite.

No detector or TET parameters are updated.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

from tet_vcm.codec import encode_decode_jpeg
from tet_vcm.config import load_config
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
    aggregate_cross_sequence_rows,
    create_phase7a_preview,
    discover_image_paths,
    load_trained_tet,
    select_evenly_spaced_paths,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained TET on an unseen image sequence."
        )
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
        "--source-dir",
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
        "--jpeg-quality",
        type=int,
        default=None,
        help="Override evaluation JPEG quality.",
    )

    parser.add_argument(
        "--training-quality",
        type=int,
        default=None,
        help="Quality used to train the supplied checkpoint.",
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


def letterbox_image(
    image: Image.Image,
    output_size: int,
    fill: tuple[int, int, int] = (114, 114, 114),
) -> Image.Image:
    """Resize while preserving aspect ratio and pad to a square."""

    if output_size <= 0:
        raise ValueError(
            "output_size must be greater than zero."
        )

    image = image.convert("RGB")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError(
            "Input image has an invalid size."
        )

    scale = min(
        output_size / width,
        output_size / height,
    )

    resized_width = max(
        1,
        round(width * scale),
    )

    resized_height = max(
        1,
        round(height * scale),
    )

    resized = image.resize(
        (
            resized_width,
            resized_height,
        ),
        resample=Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (
            output_size,
            output_size,
        ),
        color=fill,
    )

    left = (
        output_size - resized_width
    ) // 2

    top = (
        output_size - resized_height
    ) // 2

    canvas.paste(
        resized,
        (
            left,
            top,
        ),
    )

    return canvas


def pil_to_float_tensor(
    image: Image.Image,
) -> torch.Tensor:
    """Convert an RGB PIL image to CHW float32 in [0,1]."""

    return (
        pil_to_tensor(
            image.convert("RGB")
        )
        .to(torch.float32)
        .div(255.0)
    )


def prediction_to_target(
    prediction: FilteredPrediction,
) -> dict[str, torch.Tensor]:
    """Convert a filtered original prediction into a pseudo-target."""

    if prediction.count <= 0:
        raise ValueError(
            "Cannot create a target from an empty prediction."
        )

    return {
        "boxes": (
            prediction.boxes
            .detach()
            .clone()
            .to(torch.float32)
        ),
        "labels": (
            prediction.labels
            .detach()
            .clone()
            .to(torch.int64)
        ),
    }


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
    raise RuntimeError(
        "This legacy cross-sequence script generates pseudo-targets and is disabled. "
        "Prepare an official COCO ground-truth manifest and use "
        "scripts/evaluate_vvc_qp_sweep.py instead."
    )
    args = parse_args()

    config = load_config(
        resolve_path(args.config)
    )

    phase3 = config["phase3"]
    phase7b = config["phase7b"]
    codec_config = config["codec"]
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
        int(config["project"]["seed"])
    )

    source_dir = resolve_path(
        args.source_dir
        if args.source_dir is not None
        else phase7b["source_dir"]
    )

    checkpoint_path = resolve_path(
        args.checkpoint
        if args.checkpoint is not None
        else phase7b["checkpoint_path"]
    )

    output_dir = resolve_path(
        args.output_dir
        if args.output_dir is not None
        else phase7b["output_dir"]
    )

    summary_path = (
        output_dir
        / "phase7b_summary.json"
    )

    if output_dir.exists():
        if args.overwrite:
            shutil.rmtree(
                output_dir
            )
        elif summary_path.exists():
            raise FileExistsError(
                "Phase 7B output already exists. "
                "Use --overwrite or choose another output directory."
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

    all_paths = discover_image_paths(
        source_dir
    )

    maximum_samples = (
        args.max_samples
        if args.max_samples is not None
        else int(phase7b["max_samples"])
    )

    selected_paths = select_evenly_spaced_paths(
        all_paths,
        maximum_samples,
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

    image_size = int(
        phase7b["image_size"]
    )

    jpeg_quality = (
        int(args.jpeg_quality)
        if args.jpeg_quality is not None
        else int(phase7b["jpeg_quality"])
    )

    if not 1 <= jpeg_quality <= 95:
        raise ValueError(
            "jpeg_quality must be between 1 and 95."
        )

    training_quality = (
        int(args.training_quality)
        if args.training_quality is not None
        else int(config["phase7a"]["training_quality"])
    )
    if not 1 <= training_quality <= 95:
        raise ValueError("training_quality must be between 1 and 95.")

    pseudo_threshold = float(
        phase7b[
            "pseudo_label_score_threshold"
        ]
    )

    prediction_threshold = float(
        phase7b[
            "prediction_score_threshold"
        ]
    )

    max_detections = int(
        phase7b[
            "prediction_max_detections"
        ]
    )

    iou_threshold = float(
        phase7b[
            "retention_iou_threshold"
        ]
    )

    preview_count = int(
        phase7b["preview_count"]
    )

    overlay_gain = float(
        phase7b["overlay_gain"]
    )

    overlay_alpha = float(
        phase7b["overlay_alpha"]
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

    print("========== PHASE 7B CROSS-SEQUENCE ==========")
    print("Training sequence: BasketballPass")
    print(
        "Evaluation sequence:",
        phase7b["sequence_name"],
    )
    print("Source directory:", source_dir)
    print("Total discovered frames:", len(all_paths))
    print("Selected frames:", len(selected_paths))
    print("JPEG quality:", jpeg_quality)
    print("Checkpoint:", checkpoint_path)
    print(
        "Checkpoint iteration:",
        checkpoint.get(
            "iteration",
            "unknown",
        ),
    )
    print("TET shape:", tuple(tet.tile.shape))
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print()

    rows: list[dict[str, Any]] = []
    skipped_frames: list[str] = []

    start_time = time.perf_counter()

    progress = tqdm(
        selected_paths,
        desc="Evaluating unseen sequence",
        unit="frame",
    )

    for frame_path in progress:
        with Image.open(frame_path) as image:
            original_pil = letterbox_image(
                image,
                output_size=image_size,
            )

        original_tensor = pil_to_float_tensor(
            original_pil
        )

        with torch.no_grad():
            original_raw = (
                task_model.predict(
                    [original_tensor]
                )[0]
            )

        pseudo_prediction = filter_prediction(
            original_raw,
            score_threshold=pseudo_threshold,
            max_detections=max_detections,
        )

        if pseudo_prediction.count == 0:
            skipped_frames.append(
                frame_path.name
            )
            continue

        target = prediction_to_target(
            pseudo_prediction
        )

        codec_result = encode_decode_jpeg(
            original_pil,
            quality=jpeg_quality,
            subsampling=subsampling,
            optimize=optimize,
        )

        reconstructed_tensor = pil_to_float_tensor(
            codec_result.reconstructed
        )

        with torch.no_grad():
            enhanced_tensor = tet(
                reconstructed_tensor
            )

            original_loss = (
                task_model.compute_task_loss(
                    images=[original_tensor],
                    targets=[target],
                )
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

            reconstructed_raw = (
                task_model.predict(
                    [reconstructed_tensor]
                )[0]
            )

            enhanced_raw = (
                task_model.predict(
                    [enhanced_tensor]
                )[0]
            )

        reconstructed_prediction = filter_prediction(
            reconstructed_raw,
            score_threshold=prediction_threshold,
            max_detections=max_detections,
        )

        enhanced_prediction = filter_prediction(
            enhanced_raw,
            score_threshold=prediction_threshold,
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
            "frame_name": frame_path.name,
            "source_path": str(frame_path),
            "target_count": int(
                target["boxes"].shape[0]
            ),
            "jpeg_quality": jpeg_quality,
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

        rows.append(row)

        if len(rows) <= preview_count:
            preview = create_phase7a_preview(
                original_tensor=original_tensor,
                reconstructed_tensor=reconstructed_tensor,
                enhanced_tensor=enhanced_tensor,
                original_prediction=pseudo_prediction,
                reconstructed_prediction=(
                    reconstructed_prediction
                ),
                enhanced_prediction=(
                    enhanced_prediction
                ),
                categories=categories,
                jpeg_quality=jpeg_quality,
                overlay_gain=overlay_gain,
                overlay_alpha=overlay_alpha,
            )

            preview.save(
                previews_dir
                / (
                    f"{frame_path.stem}"
                    "_phase7b_4col.png"
                )
            )

    if not rows:
        raise RuntimeError(
            "No frame with non-empty pseudo-targets was evaluated."
        )

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    aggregate = aggregate_cross_sequence_rows(
        rows
    )

    per_frame_path = (
        output_dir
        / "phase7b_per_frame.csv"
    )

    with per_frame_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    skipped_path = (
        output_dir
        / "phase7b_skipped_frames.txt"
    )

    skipped_path.write_text(
        "\n".join(
            skipped_frames
        )
        + (
            "\n"
            if skipped_frames
            else ""
        ),
        encoding="utf-8",
    )

    summary = {
        "training_sequence": "BasketballPass",
        "training_quality": training_quality,
        "evaluation_sequence": (
            phase7b["sequence_name"]
        ),
        "source_dir": str(source_dir),
        "checkpoint_path": str(
            checkpoint_path
        ),
        "checkpoint_iteration": (
            checkpoint.get("iteration")
        ),
        "jpeg_quality": jpeg_quality,
        "discovered_frame_count": len(
            all_paths
        ),
        "selected_frame_count": len(
            selected_paths
        ),
        "evaluated_frame_count": len(
            rows
        ),
        "skipped_frame_count": len(
            skipped_frames
        ),
        "results": aggregate,
        "tet_statistics": tet.statistics(),
        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),
        "elapsed_seconds": elapsed_seconds,
        "metric_note": (
            "Cross-sequence evaluation using pseudo-targets "
            "from original-frame SSDLite predictions and a JPEG "
            "surrogate codec. Source frames were decoded from WebM. "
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
    print("========== PHASE 7B RESULT ==========")
    print(
        "Evaluated frames:",
        aggregate["sample_count"],
    )
    print(
        "JPEG mean task loss:",
        aggregate[
            "mean_reconstructed_total_loss"
        ],
    )
    print(
        "TET mean task loss:",
        aggregate[
            "mean_enhanced_total_loss"
        ],
    )
    print(
        "TET loss improvement:",
        aggregate[
            "mean_tet_total_loss_improvement"
        ],
    )
    print(
        "JPEG retention recall:",
        aggregate[
            "mean_reconstructed_retention_recall"
        ],
    )
    print(
        "TET retention recall:",
        aggregate[
            "mean_enhanced_retention_recall"
        ],
    )
    print(
        "TET retention improvement:",
        aggregate[
            "mean_tet_retention_recall_improvement"
        ],
    )
    print(
        "Loss-improved frames:",
        aggregate[
            "loss_improved_frames"
        ],
    )
    print(
        "Loss-improved fraction:",
        aggregate[
            "loss_improved_fraction"
        ],
    )
    print(
        "Detector trainable parameters:",
        task_model.trainable_parameter_count(),
    )
    print("Per-frame CSV:", per_frame_path)
    print("Summary JSON:", summary_path)
    print("Previews:", previews_dir)
    print(
        "PHASE 7B CROSS-SEQUENCE EVALUATION: PASS"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            "PHASE 7B CROSS-SEQUENCE EVALUATION: "
            f"FAIL: {error}",
            file=sys.stderr,
        )
        raise
