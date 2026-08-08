"""Create report figures for the measured VVC QP sweep."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/vvc_qp_sweep/measurements.csv"
OUTPUT = ROOT / "reports/figures"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
BLUE, ORANGE, DARK, GRAY, GRID = (
    "#1D4ED8",
    "#EA580C",
    "#0F172A",
    "#64748B",
    "#CBD5E1",
)


def ft(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def load():
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (int(row["qp"]), row["method"]): row
        for row in rows
    }


def chart(points) -> None:
    image = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(image)
    draw.text((80, 50), "VVC rate–task curve", fill=DARK, font=ft(46, True))
    draw.text(
        (80, 112),
        "VVenC medium, QPA off; metric = −task loss (cao hơn là tốt hơn)",
        fill=GRAY,
        font=ft(23),
    )
    left, top, right, bottom = 175, 220, 1705, 895
    rates = [float(points[(qp, "anchor")]["bitrate"]) / 1000 for qp in (22, 27, 32, 37)]
    metrics = [
        float(points[(qp, method)]["metric"])
        for qp in (22, 27, 32, 37)
        for method in ("anchor", "test")
    ]
    x_min, x_max = min(rates) * 0.85, max(rates) * 1.07
    y_min, y_max = min(metrics) - 0.08, max(metrics) + 0.08
    for index in range(6):
        y = bottom - index / 5 * (bottom - top)
        value = y_min + index / 5 * (y_max - y_min)
        draw.line((left, y, right, y), fill=GRID, width=2)
        draw.text((70, y - 12), f"{value:.2f}", fill=GRAY, font=ft(18))
    draw.line((left, top, left, bottom), fill=DARK, width=3)
    draw.line((left, bottom, right, bottom), fill=DARK, width=3)
    for index in range(6):
        x = left + index / 5 * (right - left)
        value = x_min + index / 5 * (x_max - x_min)
        draw.text((x - 28, bottom + 18), f"{value:.0f}", fill=GRAY, font=ft(18))
    for method, color, label in (
        ("anchor", BLUE, "VVC anchor"),
        ("test", ORANGE, "VVC + TET Q75"),
    ):
        coords = []
        for qp in (37, 32, 27, 22):
            rate = float(points[(qp, method)]["bitrate"]) / 1000
            metric = float(points[(qp, method)]["metric"])
            x = left + (rate - x_min) / (x_max - x_min) * (right - left)
            y = bottom - (metric - y_min) / (y_max - y_min) * (bottom - top)
            coords.append((x, y))
        draw.line(coords, fill=color, width=6)
        for (x, y), qp in zip(coords, (37, 32, 27, 22)):
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color)
            draw.text((x + 12, y - 26), f"QP{qp}", fill=color, font=ft(18, True))
        lx = 1110 if method == "anchor" else 1365
        draw.line((lx, 168, lx + 45, 168), fill=color, width=6)
        draw.text((lx + 58, 154), label, fill=DARK, font=ft(20))
    draw.text((740, 965), "Bitrate (kbit/s)", fill=DARK, font=ft(23, True))
    image.save(OUTPUT / "vvc_rate_task_curve.png", dpi=(180, 180))


def table(points) -> None:
    fields = [
        "qp",
        "bitrate_kbps",
        "anchor_task_loss",
        "tet_task_loss",
        "task_loss_improvement",
        "decoder_ms_per_frame",
        "tet_ms_per_frame",
        "test_total_ms_per_frame",
    ]
    with (OUTPUT / "vvc_qp_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for qp in (22, 27, 32, 37):
            anchor = points[(qp, "anchor")]
            test = points[(qp, "test")]
            writer.writerow(
                {
                    "qp": qp,
                    "bitrate_kbps": float(anchor["bitrate"]) / 1000,
                    "anchor_task_loss": anchor["task_loss"],
                    "tet_task_loss": test["task_loss"],
                    "task_loss_improvement": test["task_loss_improvement"],
                    "decoder_ms_per_frame": anchor["decoder_only_ms"],
                    "tet_ms_per_frame": test["tet_postprocess_ms"],
                    "test_total_ms_per_frame": test["decode_time_ms"],
                }
            )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    points = load()
    chart(points)
    table(points)
    print(f"Created VVC figures in {OUTPUT}")


if __name__ == "__main__":
    main()
