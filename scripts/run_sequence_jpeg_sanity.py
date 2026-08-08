"""Run JPEG visualization for every PNG frame in a sequence.

For each frame, this script creates a comparison image containing:

Original | Reconstructed | Difference Map | Overlay on Original

Each row corresponds to one JPEG quality configured in the YAML file.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
import time

from PIL import Image
from tqdm import tqdm

from tet_vcm.codec import encode_decode_jpeg
from tet_vcm.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_jpeg_sanity import (  # noqa: E402
    create_comparison_grid,
    make_difference_map,
    make_overlay_on_original,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process all PNG frames in a sequence."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mac_smoke.yaml",
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing PNG frames.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory.",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="First frame index.",
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Exclusive ending frame index.",
    )

    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Process every Nth frame.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip output files that already exist.",
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def natural_sort_key(path: Path) -> tuple[str, int]:
    match = re.search(r"(\d+)(?!.*\d)", path.stem)

    if match is None:
        return path.stem, -1

    prefix = path.stem[: match.start()]
    number = int(match.group(1))

    return prefix, number


def main() -> None:
    args = parse_args()

    if args.step <= 0:
        raise ValueError("--step must be greater than zero.")

    config_path = resolve_path(args.config)
    input_dir = resolve_path(args.input_dir)
    output_dir = resolve_path(args.output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    config = load_config(config_path)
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

    all_frames = sorted(
        input_dir.glob("*.png"),
        key=natural_sort_key,
    )

    if not all_frames:
        raise FileNotFoundError(
            f"No PNG frames found in: {input_dir}"
        )

    selected_frames = all_frames[
        args.start : args.end : args.step
    ]

    if not selected_frames:
        raise ValueError("No frames selected.")

    grids_dir = output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    completed: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    start_time = time.perf_counter()

    print("========== SEQUENCE JPEG TEST ==========")
    print("Input directory:", input_dir)
    print("Output directory:", output_dir)
    print("Total frames:", len(all_frames))
    print("Selected frames:", len(selected_frames))
    print("JPEG qualities:", qualities)
    print()

    for frame_path in tqdm(
        selected_frames,
        desc="Processing",
        unit="frame",
    ):
        output_path = (
            grids_dir
            / f"{frame_path.stem}_comparison_4col.png"
        )

        if args.resume and output_path.is_file():
            skipped.append(frame_path.name)
            continue

        try:
            with Image.open(frame_path) as image:
                original = image.convert("RGB").copy()

            rows: list[dict[str, object]] = []

            for quality in qualities:
                result = encode_decode_jpeg(
                    original,
                    quality=quality,
                    subsampling=subsampling,
                    optimize=optimize,
                )

                difference_map = make_difference_map(
                    original,
                    result.reconstructed,
                    amplification=4.0,
                )

                overlay = make_overlay_on_original(
                    original,
                    result.reconstructed,
                    alpha=0.55,
                    threshold=8.0,
                    amplification=6.0,
                )

                rows.append(
                    {
                        "quality": quality,
                        "reconstructed": result.reconstructed,
                        "difference_map": difference_map,
                        "overlay": overlay,
                    }
                )

            create_comparison_grid(
                original=original,
                row_items=rows,
                output_path=output_path,
            )

            completed.append(frame_path.name)

        except Exception as error:
            errors.append(
                f"{frame_path.name}: "
                f"{type(error).__name__}: {error}"
            )

    elapsed = time.perf_counter() - start_time

    run_info = [
        "SEQUENCE JPEG TEST",
        f"Created: {datetime.now().isoformat(timespec='seconds')}",
        f"Input directory: {input_dir}",
        f"Output directory: {output_dir}",
        f"Total frames: {len(all_frames)}",
        f"Selected frames: {len(selected_frames)}",
        f"Completed frames: {len(completed)}",
        f"Skipped frames: {len(skipped)}",
        f"Failed frames: {len(errors)}",
        f"Qualities: {qualities}",
        f"Elapsed seconds: {elapsed:.3f}",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "run_info.txt").write_text(
        "\n".join(run_info) + "\n",
        encoding="utf-8",
    )

    (output_dir / "completed_frames.txt").write_text(
        "\n".join(completed) + "\n",
        encoding="utf-8",
    )

    if errors:
        (output_dir / "errors.txt").write_text(
            "\n".join(errors) + "\n",
            encoding="utf-8",
        )

    print()
    print("========== RESULT ==========")
    print("Completed:", len(completed))
    print("Skipped:", len(skipped))
    print("Failed:", len(errors))
    print("Elapsed:", f"{elapsed:.2f} seconds")
    print("Grid directory:", grids_dir)

    if errors:
        print("SEQUENCE TEST: COMPLETED WITH ERRORS")
    else:
        print("SEQUENCE TEST: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"SEQUENCE TEST: FAIL: {error}",
            file=sys.stderr,
        )
        raise