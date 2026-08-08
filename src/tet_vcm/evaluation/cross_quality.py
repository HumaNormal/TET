"""Cross-quality evaluation utilities for Phase 7A."""

from __future__ import annotations

from statistics import fmean
from typing import Any, Iterable


def normalize_jpeg_qualities(
    qualities: Iterable[int],
) -> list[int]:
    """Validate and normalize a JPEG quality sequence."""

    normalized = [
        int(value)
        for value in qualities
    ]

    if not normalized:
        raise ValueError(
            "At least one JPEG quality is required."
        )

    for quality in normalized:
        if not 1 <= quality <= 95:
            raise ValueError(
                "JPEG quality must be between 1 and 95, "
                f"but received {quality}."
            )

    if len(normalized) != len(set(normalized)):
        raise ValueError(
            "JPEG quality list contains duplicate values."
        )

    return normalized


def mean_field(
    rows: list[dict[str, Any]],
    field: str,
) -> float:
    """Calculate the mean of one numeric result field."""

    if not rows:
        raise ValueError(
            "Cannot calculate a mean from an empty row list."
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


def aggregate_quality_rows(
    rows: list[dict[str, Any]],
) -> dict[str, int | float]:
    """Aggregate per-frame results for exactly one JPEG quality."""

    if not rows:
        raise ValueError(
            "Cannot aggregate an empty quality result."
        )

    qualities = {
        int(row["jpeg_quality"])
        for row in rows
    }

    if len(qualities) != 1:
        raise ValueError(
            "Rows from more than one JPEG quality were supplied."
        )

    quality = next(iter(qualities))

    loss_improved_frames = sum(
        float(row["tet_total_loss_improvement"]) > 0
        for row in rows
    )

    retention_improved_frames = sum(
        float(
            row["tet_retention_recall_improvement"]
        ) > 0
        for row in rows
    )

    retention_worsened_frames = sum(
        float(
            row["tet_retention_recall_improvement"]
        ) < 0
        for row in rows
    )

    return {
        "jpeg_quality": quality,
        "sample_count": len(rows),

        "mean_encoded_size_bytes": mean_field(
            rows,
            "encoded_size_bytes",
        ),

        "mean_bits_per_pixel": mean_field(
            rows,
            "bits_per_pixel",
        ),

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