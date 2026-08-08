"""Run a JPEG rate-quality sanity check and create a 4-column comparison grid.

Columns:
1. Original
2. Reconstructed
3. Difference Map
4. Overlay on Original

Each row corresponds to one JPEG quality setting.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tet_vcm.codec import encode_decode_jpeg
from tet_vcm.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run JPEG surrogate codec sanity checks."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mac_smoke.yaml",
        help="Path to the YAML experiment configuration.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional input image. "
            "A synthetic image is generated when omitted."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory override.",
    )

    return parser.parse_args()


def create_synthetic_image(
    width: int = 320,
    height: int = 320,
    seed: int = 42,
) -> Image.Image:
    """Create a deterministic image with gradients and fine texture."""

    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)

    red = np.tile(x, (height, 1))
    green = np.tile(y[:, None], (1, width))
    blue = 0.55 * red + 0.45 * green

    array = np.stack([red, green, blue], axis=-1)

    image = Image.fromarray(
        np.clip(array, 0, 255).astype(np.uint8),
        mode="RGB",
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (20, 20, 140, 120),
        outline=(255, 255, 255),
        width=4,
    )

    draw.ellipse(
        (175, 30, 295, 150),
        fill=(220, 70, 40),
        outline=(255, 255, 255),
        width=3,
    )

    draw.line(
        (15, 180, 305, 250),
        fill=(20, 20, 20),
        width=5,
    )

    draw.line(
        (15, 250, 305, 180),
        fill=(255, 255, 255),
        width=3,
    )

    rng = np.random.default_rng(seed)

    texture = rng.integers(
        low=0,
        high=256,
        size=(80, 80, 3),
        dtype=np.uint8,
    )

    texture_image = Image.fromarray(texture, mode="RGB")
    image.paste(texture_image, (220, 220))

    draw.text(
        (25, 275),
        "TET JPEG POC",
        fill=(255, 255, 255),
    )

    return image


def load_input_image(
    input_path: Path | None,
    input_size: int,
    seed: int,
) -> tuple[Image.Image, str]:
    """Load a real image or create the synthetic fallback."""

    if input_path is None:
        return (
            create_synthetic_image(
                width=input_size,
                height=input_size,
                seed=seed,
            ),
            "synthetic",
        )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {input_path}"
        )

    with Image.open(input_path) as image:
        rgb_image = image.convert("RGB").copy()

    if rgb_image.size != (input_size, input_size):
        rgb_image = rgb_image.resize(
            (input_size, input_size),
            resample=Image.Resampling.BILINEAR,
        )

    return rgb_image, str(input_path)


def make_difference_map(
    reference: Image.Image,
    reconstructed: Image.Image,
    amplification: float = 4.0,
) -> Image.Image:
    """Create an amplified absolute RGB-difference map."""

    reference_array = np.asarray(reference.convert("RGB"), dtype=np.float32)
    reconstructed_array = np.asarray(reconstructed.convert("RGB"), dtype=np.float32)

    difference = np.abs(reference_array - reconstructed_array)
    difference = np.clip(difference * amplification, 0, 255)

    return Image.fromarray(
        difference.astype(np.uint8),
        mode="RGB",
    )


def make_overlay_on_original(
    reference: Image.Image,
    reconstructed: Image.Image,
    alpha: float = 0.50,
    threshold: float = 8.0,
    amplification: float = 6.0,
) -> Image.Image:
    """Overlay the change regions on top of the original image.

    Larger differences are highlighted in warm colors.
    """

    reference_array = np.asarray(reference.convert("RGB"), dtype=np.float32)
    reconstructed_array = np.asarray(reconstructed.convert("RGB"), dtype=np.float32)

    diff = np.abs(reference_array - reconstructed_array)
    diff_gray = diff.mean(axis=2)

    # Emphasize the difference map
    normalized = np.clip((diff_gray - threshold) * amplification, 0, 255)

    # Warm-color overlay: red/orange
    heat_r = normalized
    heat_g = normalized * 0.45
    heat_b = np.zeros_like(normalized)

    heat = np.stack([heat_r, heat_g, heat_b], axis=-1)

    mask = (normalized > 0).astype(np.float32)[..., None]

    overlay = reference_array * (1.0 - alpha * mask) + heat * (alpha * mask)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay, mode="RGB")


def fit_image(
    image: Image.Image,
    target_size: tuple[int, int],
) -> Image.Image:
    """Resize image to fit inside target_size while preserving aspect ratio."""
    canvas_w, canvas_h = target_size
    image = image.convert("RGB").copy()
    image.thumbnail((canvas_w, canvas_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    x = (canvas_w - image.width) // 2
    y = (canvas_h - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def create_comparison_grid(
    original: Image.Image,
    row_items: list[dict],
    output_path: Path,
) -> None:
    """Create one big 4-column comparison image."""

    font = ImageFont.load_default()

    cell_w = 240
    cell_h = 240

    header_h = 40
    row_title_h = 28
    margin = 16
    gutter = 12

    columns = [
        ("Original", cell_w),
        ("Reconstructed", cell_w),
        ("Difference Map", cell_w),
        ("Overlay on Original", cell_w),
    ]

    num_rows = len(row_items)

    grid_w = margin * 2 + sum(width for _, width in columns) + gutter * (len(columns) - 1)
    grid_h = (
        margin * 2
        + header_h
        + num_rows * (row_title_h + cell_h)
        + gutter * num_rows
    )

    canvas = Image.new("RGB", (grid_w, grid_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    # Column headers
    x = margin
    y = margin
    for title, width in columns:
        draw.rectangle(
            [x, y, x + width, y + header_h],
            fill=(220, 230, 245),
            outline=(100, 120, 150),
        )
        draw.text((x + 10, y + 12), title, fill=(0, 0, 0), font=font)
        x += width + gutter

    current_y = margin + header_h + gutter
    original_fitted = fit_image(original, (cell_w, cell_h))

    for item in row_items:
        quality = item["quality"]
        reconstructed = fit_image(item["reconstructed"], (cell_w, cell_h))
        difference_map = fit_image(item["difference_map"], (cell_w, cell_h))
        overlay = fit_image(item["overlay"], (cell_w, cell_h))

        draw.text(
            (margin, current_y),
            f"Row: JPEG Quality {quality}",
            fill=(0, 0, 0),
            font=font,
        )

        image_y = current_y + row_title_h
        x = margin

        row_images = [
            original_fitted,
            reconstructed,
            difference_map,
            overlay,
        ]

        for img in row_images:
            draw.rectangle(
                [x - 1, image_y - 1, x + cell_w + 1, image_y + cell_h + 1],
                outline=(160, 160, 160),
                fill=None,
            )
            canvas.paste(img, (x, image_y))
            x += cell_w + gutter

        current_y += row_title_h + cell_h + gutter

    canvas.save(output_path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    input_size = int(config["model"]["input_size"])
    seed = int(config["project"]["seed"])

    codec_config = config["codec"]

    qualities = [
        int(value)
        for value in codec_config.get(
            "jpeg_qualities",
            [codec_config["jpeg_quality"]],
        )
    ]

    subsampling = int(codec_config.get("subsampling", 2))
    optimize = bool(codec_config.get("optimize", False))

    if args.output_dir is None:
        codec_output_root = Path(config["paths"]["codec_output_root"])

        if not codec_output_root.is_absolute():
            codec_output_root = PROJECT_ROOT / codec_output_root

        output_dir = codec_output_root / "jpeg_sanity"
    else:
        output_dir = args.output_dir
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    reference, input_description = load_input_image(
        args.input,
        input_size=input_size,
        seed=seed,
    )

    original_path = output_dir / "original.png"
    reference.save(original_path)

    metrics_path = output_dir / "metrics.csv"
    comparison_grid_path = output_dir / "comparison_grid_4col.png"

    rows: list[dict[str, str | int | float]] = []
    grid_rows: list[dict] = []

    print("========== JPEG SURROGATE SANITY CHECK ==========")
    print("Input:", input_description)
    print("Image size:", reference.size)
    print("Subsampling:", subsampling)
    print("Optimize:", optimize)
    print("Output directory:", output_dir)
    print()

    for quality in qualities:
        result = encode_decode_jpeg(
            reference,
            quality=quality,
            subsampling=subsampling,
            optimize=optimize,
        )

        encoded_path = output_dir / f"encoded_q{quality}.jpg"
        reconstructed_path = output_dir / f"reconstructed_q{quality}.png"
        difference_path = output_dir / f"difference_q{quality}.png"
        overlay_path = output_dir / f"overlay_q{quality}.png"

        encoded_path.write_bytes(result.encoded_bytes)
        result.reconstructed.save(reconstructed_path)

        difference_map = make_difference_map(
            reference,
            result.reconstructed,
            amplification=4.0,
        )
        difference_map.save(difference_path)

        overlay = make_overlay_on_original(
            reference,
            result.reconstructed,
            alpha=0.55,
            threshold=8.0,
            amplification=6.0,
        )
        overlay.save(overlay_path)

        rows.append(
            {
                "quality": quality,
                "width": result.width,
                "height": result.height,
                "encoded_size_bytes": result.encoded_size_bytes,
                "bits_per_pixel": result.bits_per_pixel,
                "mse": result.mse,
                "psnr_db": result.psnr_db,
                "subsampling": subsampling,
                "optimize": str(optimize).lower(),
                "source": input_description,
            }
        )

        grid_rows.append(
            {
                "quality": quality,
                "reconstructed": result.reconstructed,
                "difference_map": difference_map,
                "overlay": overlay,
            }
        )

    # Giữ metrics.csv để log nội bộ, nhưng không hiển thị vào ảnh
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "quality",
                "width",
                "height",
                "encoded_size_bytes",
                "bits_per_pixel",
                "mse",
                "psnr_db",
                "subsampling",
                "optimize",
                "source",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    create_comparison_grid(
        original=reference,
        row_items=grid_rows,
        output_path=comparison_grid_path,
    )

    print("Original image:", original_path)
    print("Comparison grid:", comparison_grid_path)
    print("JPEG SANITY CHECK: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"JPEG SANITY CHECK: FAIL: {error}",
            file=sys.stderr,
        )
        raise