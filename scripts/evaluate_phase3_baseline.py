"""Evaluate original and JPEG Q50 baselines using frozen SSDLite.

Outputs:

- per-frame CSV;
- aggregate summary JSON;
- three-column detection previews;
- no metrics rendered inside preview images.

This evaluation measures pseudo-target retention, not official COCO mAP.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
import sys
import time

import torch
from PIL import Image
from tqdm import tqdm

from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
)
from tet_vcm.detection.preview import (
    category_names_from_labels,
    create_phase3_preview,
)
from tet_vcm.detection.retention import (
    compute_pseudo_target_retention,
    filter_prediction,
)
from tet_vcm.detection.task_model import (
    load_frozen_ssdlite_task_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the Phase 3 frozen-detector baseline."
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

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit evaluated non-empty samples for a smoke test.",
    )

    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_pil_image(
    dataset: ManifestDetectionDataset,
    relative_path: str,
) -> Image.Image:
    """Read one dataset image as RGB."""

    path = (
        dataset.dataset_root
        / relative_path
    )

    with Image.open(path) as image:
        return image.convert("RGB").copy()


def mean_field(
    rows: list[dict[str, float | int | str]],
    field: str,
) -> float:
    """Compute the arithmetic mean of one numeric CSV field."""

    return float(
        fmean(
            float(row[field])
            for row in rows
        )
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

    if args.output_dir is None:
        output_dir = resolve_path(
            phase3["output_dir"]
        )
    else:
        output_dir = resolve_path(
            args.output_dir
        )

    split = str(
        phase3["baseline_split"]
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
            require_non_empty_targets=bool(
                phase3["require_non_empty_targets"]
            ),
        )
    )

    score_threshold = float(
        phase3["prediction_score_threshold"]
    )

    max_detections = int(
        phase3["prediction_max_detections"]
    )

    iou_threshold = float(
        phase3["retention_iou_threshold"]
    )

    preview_count = int(
        phase3["preview_count"]
    )

    previews_dir = output_dir / "previews"

    previews_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows: list[
        dict[str, float | int | str]
    ] = []

    skipped_empty_frames: list[str] = []

    start_time = time.perf_counter()

    progress = tqdm(
        range(len(original_dataset)),
        desc="Evaluating baseline",
        unit="frame",
    )

    for index in progress:
        (
            original_image_tensor,
            original_target,
            original_metadata,
        ) = original_dataset[index]

        (
            reconstructed_image_tensor,
            reconstructed_target,
            reconstructed_metadata,
        ) = reconstructed_dataset[index]

        if (
            original_metadata["frame_name"]
            != reconstructed_metadata["frame_name"]
        ):
            raise AssertionError(
                "Original/reconstructed frame alignment failed."
            )

        frame_name = original_metadata["frame_name"]

        if original_target["boxes"].shape[0] == 0:
            skipped_empty_frames.append(frame_name)
            continue

        if args.max_samples is not None:
            if len(rows) >= args.max_samples:
                break

        with torch.no_grad():
            original_losses = task_model.compute_task_loss(
                images=[original_image_tensor],
                targets=[original_target],
            )

            reconstructed_losses = (
                task_model.compute_task_loss(
                    images=[reconstructed_image_tensor],
                    targets=[reconstructed_target],
                )
            )

        original_prediction_raw = task_model.predict(
            [original_image_tensor]
        )[0]

        reconstructed_prediction_raw = task_model.predict(
            [reconstructed_image_tensor]
        )[0]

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

        original_loss_values = (
            original_losses.as_float_dict()
        )

        reconstructed_loss_values = (
            reconstructed_losses.as_float_dict()
        )

        row = {
            "frame_name": frame_name,
            "frame_index": int(
                original_metadata["frame_index"]
            ),
            "target_count": int(
                original_target["boxes"].shape[0]
            ),

            "original_classification_loss": (
                original_loss_values["classification"]
            ),
            "original_bbox_regression_loss": (
                original_loss_values["bbox_regression"]
            ),
            "original_total_loss": (
                original_loss_values["total"]
            ),

            "reconstructed_classification_loss": (
                reconstructed_loss_values["classification"]
            ),
            "reconstructed_bbox_regression_loss": (
                reconstructed_loss_values["bbox_regression"]
            ),
            "reconstructed_total_loss": (
                reconstructed_loss_values["total"]
            ),

            "total_loss_delta": (
                reconstructed_loss_values["total"]
                - original_loss_values["total"]
            ),

            "original_prediction_count": (
                original_prediction.count
            ),
            "reconstructed_prediction_count": (
                reconstructed_prediction.count
            ),

            "original_retention_recall": (
                original_retention.recall
            ),
            "reconstructed_retention_recall": (
                reconstructed_retention.recall
            ),

            "original_mean_matched_iou": (
                original_retention.mean_matched_iou
            ),
            "reconstructed_mean_matched_iou": (
                reconstructed_retention.mean_matched_iou
            ),

            "original_mean_matched_score": (
                original_retention.mean_matched_score
            ),
            "reconstructed_mean_matched_score": (
                reconstructed_retention.mean_matched_score
            ),
        }

        rows.append(row)

        if len(rows) <= preview_count:
            original_pil = load_pil_image(
                original_dataset,
                original_metadata["original_path"],
            )

            reconstructed_pil = load_pil_image(
                reconstructed_dataset,
                reconstructed_metadata[
                    "reconstructed_path"
                ],
            )

            fixed_labels = [
                int(value)
                for value in original_metadata["labels"]
            ]

            fixed_scores = [
                float(value)
                for value in original_metadata.get(
                    "scores",
                    [1.0] * len(fixed_labels),
                )
            ]

            fixed_names = original_metadata.get(
                "category_names"
            )

            if fixed_names is None:
                fixed_names = category_names_from_labels(
                    fixed_labels,
                    categories,
                )

            preview = create_phase3_preview(
                original_image=original_pil,
                reconstructed_image=reconstructed_pil,
                fixed_boxes=original_metadata["boxes"],
                fixed_labels=fixed_labels,
                fixed_scores=fixed_scores,
                fixed_category_names=fixed_names,
                original_prediction=original_prediction,
                reconstructed_prediction=(
                    reconstructed_prediction
                ),
                categories=categories,
            )

            preview.save(
                previews_dir
                / (
                    f"{Path(frame_name).stem}"
                    "_phase3_preview.png"
                )
            )

    if not rows:
        raise RuntimeError(
            "No non-empty samples were evaluated."
        )

    elapsed_seconds = (
        time.perf_counter()
        - start_time
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "baseline_per_frame.csv"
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
        "evaluated_samples": len(rows),
        "skipped_empty_frames": (
            skipped_empty_frames
        ),
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,

        "mean_original_classification_loss": mean_field(
            rows,
            "original_classification_loss",
        ),

        "mean_reconstructed_classification_loss": mean_field(
            rows,
            "reconstructed_classification_loss",
        ),

        "mean_original_bbox_regression_loss": mean_field(
            rows,
            "original_bbox_regression_loss",
        ),

        "mean_reconstructed_bbox_regression_loss": mean_field(
            rows,
            "reconstructed_bbox_regression_loss",
        ),

        "mean_original_total_loss": mean_field(
            rows,
            "original_total_loss",
        ),

        "mean_reconstructed_total_loss": mean_field(
            rows,
            "reconstructed_total_loss",
        ),

        "mean_total_loss_delta": mean_field(
            rows,
            "total_loss_delta",
        ),

        "mean_original_retention_recall": mean_field(
            rows,
            "original_retention_recall",
        ),

        "mean_reconstructed_retention_recall": mean_field(
            rows,
            "reconstructed_retention_recall",
        ),

        "mean_original_matched_iou": mean_field(
            rows,
            "original_mean_matched_iou",
        ),

        "mean_reconstructed_matched_iou": mean_field(
            rows,
            "reconstructed_mean_matched_iou",
        ),

        "mean_original_matched_score": mean_field(
            rows,
            "original_mean_matched_score",
        ),

        "mean_reconstructed_matched_score": mean_field(
            rows,
            "reconstructed_mean_matched_score",
        ),

        "detector_trainable_parameters": (
            task_model.trainable_parameter_count()
        ),

        "elapsed_seconds": elapsed_seconds,

        "metric_note": (
            "Pseudo-target retention diagnostic; "
            "not official COCO mAP and not paper-equivalent."
        ),
    }

    summary_path = (
        output_dir
        / "baseline_summary.json"
    )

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
        "\n".join(skipped_empty_frames)
        + (
            "\n"
            if skipped_empty_frames
            else ""
        ),
        encoding="utf-8",
    )

    print()
    print("========== PHASE 3 BASELINE RESULT ==========")
    print("Evaluated samples:", len(rows))
    print(
        "Skipped empty frames:",
        len(skipped_empty_frames),
    )
    print(
        "Mean original total loss:",
        summary["mean_original_total_loss"],
    )
    print(
        "Mean reconstructed total loss:",
        summary[
            "mean_reconstructed_total_loss"
        ],
    )
    print(
        "Mean total loss delta:",
        summary["mean_total_loss_delta"],
    )
    print(
        "Original retention recall:",
        summary[
            "mean_original_retention_recall"
        ],
    )
    print(
        "Reconstructed retention recall:",
        summary[
            "mean_reconstructed_retention_recall"
        ],
    )
    print("CSV:", csv_path)
    print("Summary:", summary_path)
    print("Previews:", previews_dir)
    print("PHASE 3 BASELINE EVALUATION: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 3 BASELINE EVALUATION: FAIL: {error}",
            file=sys.stderr,
        )
        raise