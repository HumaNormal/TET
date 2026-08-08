"""Cross-sequence evaluation utilities for Phase 7B."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Any, Sequence


IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def discover_image_paths(
    source_dir: str | Path,
) -> list[Path]:
    """Discover supported image files recursively."""

    directory = Path(source_dir)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Sequence directory not found: {directory}"
        )

    paths = sorted(
        path
        for path in directory.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )

    if not paths:
        raise RuntimeError(
            f"No supported image frames found in: {directory}"
        )

    return paths


def select_evenly_spaced_paths(
    paths: Sequence[Path],
    maximum_samples: int | None,
) -> list[Path]:
    """Select frames evenly across the complete sequence."""

    normalized_paths = list(paths)

    if not normalized_paths:
        raise ValueError(
            "Cannot select samples from an empty path sequence."
        )

    if maximum_samples is None:
        return normalized_paths

    if maximum_samples <= 0:
        raise ValueError(
            "maximum_samples must be greater than zero."
        )

    if len(normalized_paths) <= maximum_samples:
        return normalized_paths

    if maximum_samples == 1:
        return [normalized_paths[0]]

    last_index = len(normalized_paths) - 1

    indices = [
        round(
            sample_index
            * last_index
            / (maximum_samples - 1)
        )
        for sample_index in range(maximum_samples)
    ]

    return [
        normalized_paths[index]
        for index in indices
    ]


def mean_result_field(
    rows: list[dict[str, Any]],
    field: str,
) -> float:
    """Calculate the arithmetic mean of a numeric result field."""

    if not rows:
        raise ValueError(
            "Cannot calculate a mean from empty results."
        )

    try:
        return float(
            fmean(
                float(row[field])
                for row in rows
            )
        )
    except KeyError as error:
        raise KeyError(
            f"Result row is missing required field: {field}"
        ) from error


def aggregate_cross_sequence_rows(
    rows: list[dict[str, Any]],
) -> dict[str, int | float]:
    """Aggregate per-frame Phase 7B results."""

    if not rows:
        raise ValueError(
            "Cannot aggregate empty cross-sequence results."
        )

    loss_improved_frames = sum(
        float(
            row["tet_total_loss_improvement"]
        ) > 0
        for row in rows
    )

    retention_improved_frames = sum(
        float(
            row[
                "tet_retention_recall_improvement"
            ]
        ) > 0
        for row in rows
    )

    retention_worsened_frames = sum(
        float(
            row[
                "tet_retention_recall_improvement"
            ]
        ) < 0
        for row in rows
    )

    return {
        "sample_count": len(rows),

        "mean_encoded_size_bytes": mean_result_field(
            rows,
            "encoded_size_bytes",
        ),

        "mean_bits_per_pixel": mean_result_field(
            rows,
            "bits_per_pixel",
        ),

        "mean_original_total_loss": mean_result_field(
            rows,
            "original_total_loss",
        ),

        "mean_reconstructed_total_loss": mean_result_field(
            rows,
            "reconstructed_total_loss",
        ),

        "mean_enhanced_total_loss": mean_result_field(
            rows,
            "enhanced_total_loss",
        ),

        "mean_tet_total_loss_improvement": mean_result_field(
            rows,
            "tet_total_loss_improvement",
        ),

        "mean_reconstructed_retention_recall": mean_result_field(
            rows,
            "reconstructed_retention_recall",
        ),

        "mean_enhanced_retention_recall": mean_result_field(
            rows,
            "enhanced_retention_recall",
        ),

        "mean_tet_retention_recall_improvement": mean_result_field(
            rows,
            "tet_retention_recall_improvement",
        ),

        "mean_reconstructed_matched_iou": mean_result_field(
            rows,
            "reconstructed_mean_matched_iou",
        ),

        "mean_enhanced_matched_iou": mean_result_field(
            rows,
            "enhanced_mean_matched_iou",
        ),

        "mean_tet_matched_iou_improvement": mean_result_field(
            rows,
            "tet_matched_iou_improvement",
        ),

        "mean_reconstructed_matched_score": mean_result_field(
            rows,
            "reconstructed_mean_matched_score",
        ),

        "mean_enhanced_matched_score": mean_result_field(
            rows,
            "enhanced_mean_matched_score",
        ),

        "mean_tet_matched_score_improvement": mean_result_field(
            rows,
            "tet_matched_score_improvement",
        ),

        "loss_improved_frames": loss_improved_frames,

        "loss_improved_fraction": (
            loss_improved_frames
            / len(rows)
        ),

        "retention_improved_frames": (
            retention_improved_frames
        ),

        "retention_worsened_frames": (
            retention_worsened_frames
        ),
    }