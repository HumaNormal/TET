"""Create publication-ready PNG charts from Phase 7A/7B CSV outputs."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "figures"
BLUE = "#1D4ED8"
ORANGE = "#EA580C"
GREEN = "#15803D"
RED = "#B91C1C"
GRAY = "#64748B"
GRID = "#CBD5E1"
DARK = "#0F172A"
FONT_PATH = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
FONT_BOLD_PATH = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(
        str(FONT_BOLD_PATH if bold else FONT_PATH),
        size,
    )


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(image)
    draw.text((85, 55), title, fill=DARK, font=font(44, bold=True))
    draw.text((85, 112), subtitle, fill=GRAY, font=font(23))
    return image, draw


def axes(
    draw: ImageDraw.ImageDraw,
    *,
    left: int = 170,
    top: int = 210,
    right: int = 1710,
    bottom: int = 900,
    y_min: float,
    y_max: float,
    ticks: int = 5,
) -> tuple[int, int, int, int]:
    for index in range(ticks + 1):
        y = bottom - (bottom - top) * index / ticks
        value = y_min + (y_max - y_min) * index / ticks
        draw.line((left, y, right, y), fill=GRID, width=2)
        label = f"{value:.3f}"
        box = draw.textbbox((0, 0), label, font=font(19))
        draw.text(
            (left - 20 - (box[2] - box[0]), y - 11),
            label,
            fill=GRAY,
            font=font(19),
        )
    draw.line((left, top, left, bottom), fill=DARK, width=3)
    draw.line((left, bottom, right, bottom), fill=DARK, width=3)
    return left, top, right, bottom


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def grouped_loss_chart(rows: list[dict[str, str]]) -> None:
    image, draw = canvas(
        "Cross-quality: task loss trung bình",
        "BasketballPass validation, 10 frame/Q; thấp hơn là tốt hơn",
    )
    left, top, right, bottom = axes(draw, y_min=0.0, y_max=2.4)
    group_width = (right - left) / len(rows)
    bar_width = 120
    for index, row in enumerate(rows):
        center = left + group_width * (index + 0.5)
        values = [
            ("JPEG", float(row["mean_reconstructed_total_loss"]), BLUE),
            ("JPEG + TET", float(row["mean_enhanced_total_loss"]), ORANGE),
        ]
        for offset, (name, value, color) in zip((-70, 70), values):
            x0 = center + offset - bar_width / 2
            x1 = center + offset + bar_width / 2
            y = bottom - value / 2.4 * (bottom - top)
            draw.rectangle((x0, y, x1, bottom), fill=color)
            label = f"{value:.4f}"
            box = draw.textbbox((0, 0), label, font=font(20, bold=True))
            draw.text(
                (center + offset - (box[2] - box[0]) / 2, y - 34),
                label,
                fill=color,
                font=font(20, bold=True),
            )
        q_label = f"Q{row['jpeg_quality']}"
        box = draw.textbbox((0, 0), q_label, font=font(24, bold=True))
        draw.text(
            (center - (box[2] - box[0]) / 2, bottom + 20),
            q_label,
            fill=DARK,
            font=font(24, bold=True),
        )
    draw.rectangle((1180, 155, 1210, 180), fill=BLUE)
    draw.text((1225, 151), "JPEG", fill=DARK, font=font(21))
    draw.rectangle((1365, 155, 1395, 180), fill=ORANGE)
    draw.text((1410, 151), "JPEG + TET", fill=DARK, font=font(21))
    image.save(OUTPUT / "cross_quality_task_loss.png", dpi=(180, 180))


def improvement_chart(rows: list[dict[str, str]]) -> None:
    image, draw = canvas(
        "Cross-quality: mức cải thiện do TET",
        "Giá trị dương là cải thiện; giá trị âm là suy giảm",
    )
    y_min, y_max = -0.012, 0.032
    left, top, right, bottom = axes(draw, y_min=y_min, y_max=y_max)
    zero_y = bottom - (0 - y_min) / (y_max - y_min) * (bottom - top)
    draw.line((left, zero_y, right, zero_y), fill=DARK, width=4)
    metrics = [
        ("Task loss", "mean_tet_total_loss_improvement", BLUE),
        ("Matched IoU", "mean_tet_matched_iou_improvement", GREEN),
        ("Matched score", "mean_tet_matched_score_improvement", ORANGE),
    ]
    group_width = (right - left) / len(rows)
    bar_width = 76
    for index, row in enumerate(rows):
        center = left + group_width * (index + 0.5)
        for metric_index, (_, field, color) in enumerate(metrics):
            value = float(row[field])
            x0 = center + (metric_index - 1) * 95 - bar_width / 2
            x1 = x0 + bar_width
            value_y = bottom - (value - y_min) / (y_max - y_min) * (
                bottom - top
            )
            draw.rectangle(
                (x0, min(value_y, zero_y), x1, max(value_y, zero_y)),
                fill=color,
            )
            draw.text(
                (x0 - 4, value_y - 29 if value >= 0 else value_y + 7),
                f"{value:+.4f}",
                fill=color,
                font=font(16, bold=True),
            )
        draw.text(
            (center - 23, bottom + 20),
            f"Q{row['jpeg_quality']}",
            fill=DARK,
            font=font(24, bold=True),
        )
    x = 1040
    for name, _, color in metrics:
        draw.rectangle((x, 155, x + 26, 178), fill=color)
        draw.text((x + 36, 151), name, fill=DARK, font=font(19))
        x += 235
    image.save(OUTPUT / "cross_quality_improvements.png", dpi=(180, 180))


def per_frame_chart(rows: list[dict[str, str]]) -> None:
    image, draw = canvas(
        "FourPeople: cải thiện task loss theo frame",
        "BasketballPass-trained TET trên FourPeople, JPEG Q50; 2/20 frame cải thiện",
    )
    values = [float(row["tet_total_loss_improvement"]) for row in rows]
    bound = max(abs(min(values)), abs(max(values)), 0.025) * 1.18
    left, top, right, bottom = axes(draw, y_min=-bound, y_max=bound)
    zero_y = (top + bottom) / 2
    draw.line((left, zero_y, right, zero_y), fill=DARK, width=4)
    slot = (right - left) / len(rows)
    bar_width = max(14, slot * 0.62)
    for index, value in enumerate(values):
        center = left + slot * (index + 0.5)
        value_y = bottom - (value + bound) / (2 * bound) * (bottom - top)
        color = GREEN if value > 0 else RED
        draw.rectangle(
            (
                center - bar_width / 2,
                min(value_y, zero_y),
                center + bar_width / 2,
                max(value_y, zero_y),
            ),
            fill=color,
        )
        draw.text(
            (center - 12, bottom + 14),
            str(index + 1),
            fill=GRAY,
            font=font(15),
        )
    mean_value = sum(values) / len(values)
    mean_y = bottom - (mean_value + bound) / (2 * bound) * (bottom - top)
    draw.line((left, mean_y, right, mean_y), fill=ORANGE, width=5)
    draw.text(
        (right - 360, mean_y - 35),
        f"Trung bình = {mean_value:+.5f}",
        fill=ORANGE,
        font=font(22, bold=True),
    )
    draw.text((780, 955), "Chỉ số frame đã chọn", fill=DARK, font=font(22))
    image.save(OUTPUT / "cross_sequence_per_frame.png", dpi=(180, 180))


def write_comparison_table(
    quality_rows: list[dict[str, str]],
    sequence_rows: list[dict[str, str]],
) -> None:
    path = OUTPUT / "poc_comparison_table.csv"
    fields = [
        "experiment",
        "setting",
        "samples",
        "rate_bpp",
        "jpeg_task_loss",
        "tet_task_loss",
        "loss_improvement",
        "jpeg_recall",
        "tet_recall",
        "iou_improvement",
        "score_improvement",
        "improved_frames",
    ]
    output_rows = []
    for row in quality_rows:
        output_rows.append(
            {
                "experiment": "cross_quality",
                "setting": f"JPEG_Q{row['jpeg_quality']}",
                "samples": row["sample_count"],
                "rate_bpp": row["mean_bits_per_pixel"],
                "jpeg_task_loss": row["mean_reconstructed_total_loss"],
                "tet_task_loss": row["mean_enhanced_total_loss"],
                "loss_improvement": row["mean_tet_total_loss_improvement"],
                "jpeg_recall": row["mean_reconstructed_retention_recall"],
                "tet_recall": row["mean_enhanced_retention_recall"],
                "iou_improvement": row["mean_tet_matched_iou_improvement"],
                "score_improvement": row["mean_tet_matched_score_improvement"],
                "improved_frames": row["loss_improved_frames"],
            }
        )
    count = len(sequence_rows)
    mean = lambda field: sum(float(row[field]) for row in sequence_rows) / count
    output_rows.append(
        {
            "experiment": "cross_sequence",
            "setting": "FourPeople_Q50",
            "samples": count,
            "rate_bpp": mean("bits_per_pixel"),
            "jpeg_task_loss": mean("reconstructed_total_loss"),
            "tet_task_loss": mean("enhanced_total_loss"),
            "loss_improvement": mean("tet_total_loss_improvement"),
            "jpeg_recall": mean("reconstructed_retention_recall"),
            "tet_recall": mean("enhanced_retention_recall"),
            "iou_improvement": mean("tet_matched_iou_improvement"),
            "score_improvement": mean("tet_matched_score_improvement"),
            "improved_frames": sum(
                float(row["tet_total_loss_improvement"]) > 0
                for row in sequence_rows
            ),
        }
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    quality_rows = read_csv(
        ROOT
        / "outputs/phase7a/basketballpass_cross_quality/"
        "phase7a_quality_summary.csv"
    )
    sequence_rows = read_csv(
        ROOT
        / "outputs/phase7b/fourpeople_q50/"
        "phase7b_per_frame.csv"
    )
    grouped_loss_chart(quality_rows)
    improvement_chart(quality_rows)
    per_frame_chart(sequence_rows)
    write_comparison_table(quality_rows, sequence_rows)
    print(f"Created evaluation visuals in {OUTPUT}")


if __name__ == "__main__":
    main()
