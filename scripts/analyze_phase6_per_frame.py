"""Analyze per-frame trained-TET evaluation results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Phase 5B per-frame results."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "phase5b"
            / "basketballpass_q50"
            / "phase5b_per_frame.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "phase6"
            / "basketballpass_q50_analysis"
        ),
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Phase 5B CSV not found: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def number(
    row: dict[str, str],
    field: str,
) -> float:
    try:
        return float(row[field])
    except KeyError as error:
        raise KeyError(
            f"CSV is missing required field: {field}"
        ) from error


def main() -> None:
    args = parse_args()

    csv_path = resolve_path(args.csv)
    output_dir = resolve_path(args.output_dir)

    rows = load_rows(csv_path)

    if not rows:
        raise RuntimeError(
            "The Phase 5B CSV contains no rows."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    loss_improved = [
        row
        for row in rows
        if number(row, "tet_total_loss_improvement") > 0
    ]

    loss_worsened = [
        row
        for row in rows
        if number(row, "tet_total_loss_improvement") < 0
    ]

    loss_unchanged = [
        row
        for row in rows
        if number(row, "tet_total_loss_improvement") == 0
    ]

    retention_improved = [
        row
        for row in rows
        if number(
            row,
            "tet_retention_recall_improvement",
        ) > 0
    ]

    retention_worsened = [
        row
        for row in rows
        if number(
            row,
            "tet_retention_recall_improvement",
        ) < 0
    ]

    retention_unchanged = [
        row
        for row in rows
        if number(
            row,
            "tet_retention_recall_improvement",
        ) == 0
    ]

    sorted_by_loss = sorted(
        rows,
        key=lambda row: number(
            row,
            "tet_total_loss_improvement",
        ),
        reverse=True,
    )

    best_frames = sorted_by_loss[:5]
    worst_frames = sorted_by_loss[-5:]

    positive_loss_values = [
        number(
            row,
            "tet_total_loss_improvement",
        )
        for row in loss_improved
    ]

    negative_loss_values = [
        number(
            row,
            "tet_total_loss_improvement",
        )
        for row in loss_worsened
    ]

    summary = {
        "source_csv": str(csv_path),
        "evaluated_frames": len(rows),

        "loss_improved_frames": len(loss_improved),
        "loss_worsened_frames": len(loss_worsened),
        "loss_unchanged_frames": len(loss_unchanged),

        "loss_improved_fraction": (
            len(loss_improved) / len(rows)
        ),

        "retention_improved_frames": (
            len(retention_improved)
        ),

        "retention_worsened_frames": (
            len(retention_worsened)
        ),

        "retention_unchanged_frames": (
            len(retention_unchanged)
        ),

        "mean_positive_loss_improvement": (
            fmean(positive_loss_values)
            if positive_loss_values
            else 0.0
        ),

        "mean_negative_loss_improvement": (
            fmean(negative_loss_values)
            if negative_loss_values
            else 0.0
        ),

        "best_frames": [
            {
                "frame_name": row["frame_name"],
                "loss_improvement": number(
                    row,
                    "tet_total_loss_improvement",
                ),
                "retention_improvement": number(
                    row,
                    "tet_retention_recall_improvement",
                ),
                "iou_improvement": number(
                    row,
                    "tet_matched_iou_improvement",
                ),
            }
            for row in best_frames
        ],

        "worst_frames": [
            {
                "frame_name": row["frame_name"],
                "loss_improvement": number(
                    row,
                    "tet_total_loss_improvement",
                ),
                "retention_improvement": number(
                    row,
                    "tet_retention_recall_improvement",
                ),
                "iou_improvement": number(
                    row,
                    "tet_matched_iou_improvement",
                ),
            }
            for row in worst_frames
        ],
    }

    summary_path = (
        output_dir
        / "phase6_per_frame_summary.json"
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

    ranked_path = (
        output_dir
        / "phase6_frames_ranked_by_loss.csv"
    )

    with ranked_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = [
            "rank",
            "frame_name",
            "tet_total_loss_improvement",
            "tet_retention_recall_improvement",
            "tet_matched_iou_improvement",
            "tet_matched_score_improvement",
            "reconstructed_total_loss",
            "enhanced_total_loss",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for rank, row in enumerate(
            sorted_by_loss,
            start=1,
        ):
            writer.writerow(
                {
                    "rank": rank,
                    "frame_name": row["frame_name"],
                    "tet_total_loss_improvement": row[
                        "tet_total_loss_improvement"
                    ],
                    "tet_retention_recall_improvement": row[
                        "tet_retention_recall_improvement"
                    ],
                    "tet_matched_iou_improvement": row[
                        "tet_matched_iou_improvement"
                    ],
                    "tet_matched_score_improvement": row[
                        "tet_matched_score_improvement"
                    ],
                    "reconstructed_total_loss": row[
                        "reconstructed_total_loss"
                    ],
                    "enhanced_total_loss": row[
                        "enhanced_total_loss"
                    ],
                }
            )

    print("========== PHASE 6 PER-FRAME ANALYSIS ==========")
    print("Evaluated frames:", len(rows))

    print(
        "Loss improved:",
        len(loss_improved),
    )

    print(
        "Loss worsened:",
        len(loss_worsened),
    )

    print(
        "Loss unchanged:",
        len(loss_unchanged),
    )

    print(
        "Improved-frame fraction:",
        f"{summary['loss_improved_fraction']:.2%}",
    )

    print(
        "Retention improved:",
        len(retention_improved),
    )

    print(
        "Retention worsened:",
        len(retention_worsened),
    )

    print(
        "Retention unchanged:",
        len(retention_unchanged),
    )

    print("\nBest frames:")

    for item in summary["best_frames"]:
        print(
            item["frame_name"],
            "loss improvement=",
            item["loss_improvement"],
        )

    print("\nWorst frames:")

    for item in summary["worst_frames"]:
        print(
            item["frame_name"],
            "loss improvement=",
            item["loss_improvement"],
        )

    print("\nSummary:", summary_path)
    print("Ranked CSV:", ranked_path)
    print("PHASE 6 PER-FRAME ANALYSIS: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 6 PER-FRAME ANALYSIS: FAIL: {error}",
            file=sys.stderr,
        )
        raise