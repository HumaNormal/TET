"""Aggregate the Q30/Q50/Q75 training-quality sweep and select a PoC optimum."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
QUALITIES = (30, 50, 75)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def select_optimal_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select by equal-weight mean over 3 in-domain Qs and one unseen sequence."""

    if not rows:
        raise ValueError("Quality-sweep summary is empty.")
    return max(rows, key=lambda row: float(row["balanced_mean_improvement"]))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_summary() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matrix: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    for train_q in QUALITIES:
        cross_quality = load_json(
            ROOT
            / f"outputs/quality_sweep/eval_train_q{train_q}/"
            "phase7a_summary.json"
        )
        values = []
        for result in cross_quality["quality_results"]:
            value = float(result["mean_tet_total_loss_improvement"])
            values.append(value)
            matrix.append(
                {
                    "training_quality": train_q,
                    "evaluation": f"BasketballPass_Q{result['jpeg_quality']}",
                    "evaluation_quality": int(result["jpeg_quality"]),
                    "loss_improvement": value,
                    "retention_improvement": float(
                        result["mean_tet_retention_recall_improvement"]
                    ),
                    "improved_fraction": float(result["loss_improved_fraction"]),
                }
            )
        unseen = load_json(
            ROOT
            / f"outputs/quality_sweep/cross_sequence_train_q{train_q}_eval_q50/"
            "phase7b_summary.json"
        )
        unseen_value = float(
            unseen["results"]["mean_tet_total_loss_improvement"]
        )
        matrix.append(
            {
                "training_quality": train_q,
                "evaluation": "FourPeople_Q50",
                "evaluation_quality": 50,
                "loss_improvement": unseen_value,
                "retention_improvement": float(
                    unseen["results"][
                        "mean_tet_retention_recall_improvement"
                    ]
                ),
                "improved_fraction": float(
                    unseen["results"]["loss_improved_fraction"]
                ),
            }
        )
        rankings.append(
            {
                "training_quality": train_q,
                "in_domain_mean_improvement": fmean(values),
                "unseen_sequence_improvement": unseen_value,
                "balanced_mean_improvement": fmean(values + [unseen_value]),
                "worst_case_improvement": min(values + [unseen_value]),
                "positive_in_domain_settings": sum(value > 0 for value in values),
            }
        )
    rankings.sort(
        key=lambda row: float(row["balanced_mean_improvement"]),
        reverse=True,
    )
    for rank, row in enumerate(rankings, start=1):
        row["rank"] = rank
    return matrix, rankings


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_heatmap(matrix: list[dict[str, Any]], path: Path) -> None:
    image = Image.new("RGB", (1700, 1000), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(BOLD, 43)
    text = ImageFont.truetype(FONT, 24)
    bold = ImageFont.truetype(BOLD, 25)
    draw.text((80, 55), "Ma trận quality train × điều kiện test", fill="#0F172A", font=title)
    draw.text(
        (80, 115),
        "Task-loss improvement; dương (xanh) là tốt, âm (đỏ) là xấu",
        fill="#64748B",
        font=text,
    )
    columns = ("BasketballPass_Q30", "BasketballPass_Q50", "BasketballPass_Q75", "FourPeople_Q50")
    lookup = {
        (int(row["training_quality"]), row["evaluation"]): float(
            row["loss_improvement"]
        )
        for row in matrix
    }
    left, top, cell_w, cell_h = 270, 260, 325, 180
    for index, column in enumerate(columns):
        label = column.replace("BasketballPass_", "BP ").replace("FourPeople_", "FP ")
        draw.text((left + index * cell_w + 85, top - 65), label, fill="#0F172A", font=bold)
    bound = max(abs(value) for value in lookup.values())
    for row_index, train_q in enumerate(QUALITIES):
        y = top + row_index * cell_h
        draw.text((70, y + 70), f"Train Q{train_q}", fill="#0F172A", font=bold)
        for column_index, column in enumerate(columns):
            value = lookup[(train_q, column)]
            strength = min(abs(value) / bound, 1.0)
            if value >= 0:
                color = (
                    int(225 - 120 * strength),
                    int(245 - 75 * strength),
                    int(232 - 115 * strength),
                )
            else:
                color = (
                    int(254 - 45 * strength),
                    int(226 - 105 * strength),
                    int(226 - 105 * strength),
                )
            x = left + column_index * cell_w
            draw.rounded_rectangle(
                (x + 8, y + 8, x + cell_w - 8, y + cell_h - 8),
                radius=18,
                fill=color,
            )
            label = f"{value:+.5f}"
            box = draw.textbbox((0, 0), label, font=bold)
            draw.text(
                (x + (cell_w - box[2] + box[0]) / 2, y + 72),
                label,
                fill="#0F172A",
                font=bold,
            )
    draw.text(
        (80, 850),
        "Tiêu chí chọn: trung bình đều 4 cột (3 quality cùng sequence + 1 unseen sequence).",
        fill="#475569",
        font=text,
    )
    image.save(path, dpi=(180, 180))


def main() -> None:
    output = ROOT / "outputs/quality_sweep/summary"
    figures = ROOT / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    matrix, rankings = build_summary()
    optimal = select_optimal_quality(rankings)
    write_csv(output / "quality_sweep_matrix.csv", matrix)
    write_csv(output / "quality_ranking.csv", rankings)
    payload = {
        "selection_criterion": (
            "maximum equal-weight mean task-loss improvement across "
            "BasketballPass Q30/Q50/Q75 and FourPeople Q50"
        ),
        "optimal_training_quality": optimal["training_quality"],
        "rankings": rankings,
        "important_limitation": (
            "PoC optimum for JPEG/SSDLite only; not a codec QP or paper result."
        ),
    }
    (output / "quality_sweep_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    create_heatmap(matrix, figures / "quality_sweep_heatmap.png")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
