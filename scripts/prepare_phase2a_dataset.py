"""Prepare the Phase 2A mini dataset.

Pipeline for each selected frame:

    source PNG
        -> letterbox 320x320
        -> save processed original
        -> JPEG surrogate encode/decode at Q50
        -> save JPEG bitstream and reconstructed PNG
    -> transform official COCO ground-truth boxes to the processed image
    -> save ground-truth JSON entry
        -> save two-column detection preview
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
from tqdm import tqdm

from tet_vcm.codec import encode_decode_jpeg
from tet_vcm.config import load_config
from tet_vcm.data.letterbox import letterbox_image
from tet_vcm.data.preview import (
    create_original_reconstructed_preview,
)
from tet_vcm.data.letterbox import transform_boxes_xyxy
from tet_vcm.data.official_annotations import CocoGroundTruth


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the Phase 2A mini detection dataset."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mac_smoke.yaml",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory override.",
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        help="Override the configured JPEG quality.",
    )

    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="Limit the number of frames in each split for a smoke test.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be overwritten.",
    )

    return parser.parse_args()


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def build_frame_indices(
    selection: dict[str, int],
) -> list[int]:
    start = int(selection["start"])
    end = int(selection["end"])
    step = int(selection["step"])
    expected_count = int(selection["expected_count"])

    if step <= 0:
        raise ValueError("Frame selection step must be positive.")

    indices = list(
        range(
            start,
            end,
            step,
        )
    )

    if len(indices) != expected_count:
        raise ValueError(
            "Selection count mismatch: "
            f"expected {expected_count}, got {len(indices)}."
        )

    return indices


def prepare_output_directories(
    dataset_root: Path,
    split: str,
) -> dict[str, Path]:
    directories = {
        "original": dataset_root / split / "original",
        "encoded": dataset_root / split / "encoded",
        "reconstructed": dataset_root / split / "reconstructed",
        "previews": dataset_root / split / "previews",
        "manifests": dataset_root / "manifests",
    }

    for directory in directories.values():
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories


def make_relative_path(
    path: Path,
    dataset_root: Path,
) -> str:
    return str(
        path.relative_to(dataset_root)
    )


def prepare_split(
    *,
    split: str,
    frame_indices: list[int],
    source_dir: Path,
    dataset_root: Path,
    frame_name_template: str,
    target_size: tuple[int, int],
    letterbox_fill: tuple[int, int, int],
    jpeg_quality: int,
    subsampling: int,
    optimize: bool,
    ground_truth: CocoGroundTruth,
    overwrite: bool,
) -> dict[str, Any]:
    directories = prepare_output_directories(
        dataset_root=dataset_root,
        split=split,
    )

    samples: list[dict[str, Any]] = []
    empty_annotation_count = 0
    total_annotation_count = 0

    progress = tqdm(
        frame_indices,
        desc=f"Preparing {split}",
        unit="frame",
    )

    for frame_index in progress:
        frame_name = frame_name_template.format(
            index=frame_index,
        )

        source_path = source_dir / frame_name

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Source frame not found: {source_path}"
            )

        output_original_path = (
            directories["original"]
            / frame_name
        )

        encoded_name = (
            f"{Path(frame_name).stem}_q{jpeg_quality}.jpg"
        )

        output_encoded_path = (
            directories["encoded"]
            / encoded_name
        )

        reconstructed_name = (
            f"{Path(frame_name).stem}_q{jpeg_quality}.png"
        )

        output_reconstructed_path = (
            directories["reconstructed"]
            / reconstructed_name
        )

        preview_name = (
            f"{Path(frame_name).stem}_preview.png"
        )

        output_preview_path = (
            directories["previews"]
            / preview_name
        )

        output_paths = [
            output_original_path,
            output_encoded_path,
            output_reconstructed_path,
            output_preview_path,
        ]

        if not overwrite:
            existing = [
                path
                for path in output_paths
                if path.exists()
            ]

            if existing:
                raise FileExistsError(
                    "Output already exists. "
                    "Use --overwrite or select another output directory. "
                    f"First existing path: {existing[0]}"
                )

        with Image.open(source_path) as image:
            source_image = image.convert("RGB").copy()

        letterbox_result = letterbox_image(
            image=source_image,
            target_size=target_size,
            fill=letterbox_fill,
        )

        processed_original = letterbox_result.image

        processed_original.save(
            output_original_path,
        )

        codec_result = encode_decode_jpeg(
            processed_original,
            quality=jpeg_quality,
            subsampling=subsampling,
            optimize=optimize,
        )

        output_encoded_path.write_bytes(
            codec_result.encoded_bytes
        )

        codec_result.reconstructed.save(
            output_reconstructed_path
        )

        annotation = ground_truth.for_filename(frame_name)
        boxes = transform_boxes_xyxy(
            annotation.boxes,
            letterbox_result.metadata,
        ).tolist()
        if len(boxes) != len(annotation.labels):
            raise ValueError(
                f"{frame_name}: an official box became degenerate during letterboxing. "
                "Fix the source annotation instead of dropping it silently."
            )
        total_annotation_count += len(boxes)
        if not boxes:
            empty_annotation_count += 1

        preview = create_original_reconstructed_preview(
            original=processed_original,
            reconstructed=codec_result.reconstructed,
            boxes=boxes,
            labels=annotation.labels,
            scores=[1.0] * len(boxes),
            category_names=annotation.category_names,
        )

        preview.save(
            output_preview_path
        )

        source_relative = source_path.relative_to(
            PROJECT_ROOT
        )

        sample = {
            "image_id": annotation.image_id,
            "frame_name": frame_name,
            "frame_index": int(frame_index),
            "split": split,

            "source_path": str(source_relative),

            "original_path": make_relative_path(
                output_original_path,
                dataset_root,
            ),

            "encoded_path": make_relative_path(
                output_encoded_path,
                dataset_root,
            ),

            "reconstructed_path": make_relative_path(
                output_reconstructed_path,
                dataset_root,
            ),

            "preview_path": make_relative_path(
                output_preview_path,
                dataset_root,
            ),

            "source_size": [
                letterbox_result.metadata.source_width,
                letterbox_result.metadata.source_height,
            ],

            "processed_size": [
                letterbox_result.metadata.target_width,
                letterbox_result.metadata.target_height,
            ],

            "letterbox": letterbox_result.metadata.to_dict(),

            "codec": {
                "type": "jpeg_surrogate",
                "quality": jpeg_quality,
                "subsampling": subsampling,
                "optimize": optimize,
                "encoded_size_bytes": codec_result.encoded_size_bytes,
                "bits_per_pixel": codec_result.bits_per_pixel,
            },

            "boxes": boxes,
            "labels": annotation.labels,
            "category_names": annotation.category_names,
            "label_source": "official_ground_truth",
        }

        samples.append(sample)

    metadata = {
        "dataset_name": "basketballpass_phase2a",
        "split": split,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "sample_count": len(samples),
        "source_sequence": str(
            source_dir.relative_to(PROJECT_ROOT)
        ),
        "target_size": list(target_size),
        "codec": "jpeg_surrogate",
        "jpeg_quality": jpeg_quality,
        "annotation_source": "official_ground_truth",
        "annotation_format": "COCO instances",
        "annotation_file": str(ground_truth.path),
        "total_ground_truth_annotations": total_annotation_count,
        "empty_annotation_frames": empty_annotation_count,
    }

    manifest = {
        "metadata": metadata,
        "samples": samples,
    }

    manifest_path = (
        directories["manifests"]
        / f"{split}.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "manifest_path": manifest_path,
        "sample_count": len(samples),
        "total_annotation_count": total_annotation_count,
        "empty_annotation_count": empty_annotation_count,
    }


def main() -> None:
    args = parse_args()

    config_path = resolve_project_path(
        args.config
    )

    config = load_config(
        config_path
    )

    phase2a = config["phase2a"]
    runtime = config["runtime"]
    codec = config["codec"]

    source_dir = resolve_project_path(
        phase2a["source_sequence_dir"]
    )

    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Source sequence directory not found: {source_dir}"
        )

    if args.output_dir is None:
        dataset_root = resolve_project_path(
            phase2a["output_dataset_dir"]
        )
    else:
        dataset_root = resolve_project_path(
            args.output_dir
        )

    manifest_dir = dataset_root / "manifests"

    if manifest_dir.exists() and not args.overwrite:
        existing_manifests = list(
            manifest_dir.glob("*.json")
        )

        if existing_manifests:
            raise FileExistsError(
                "Existing manifest found. "
                "Use --overwrite or choose another --output-dir."
            )

    target_size = (
        int(phase2a["target_width"]),
        int(phase2a["target_height"]),
    )

    letterbox_fill = tuple(
        int(value)
        for value in phase2a["letterbox_fill"]
    )

    if len(letterbox_fill) != 3:
        raise ValueError(
            "letterbox_fill must contain three RGB values."
        )

    jpeg_quality = (
        int(args.jpeg_quality)
        if args.jpeg_quality is not None
        else int(phase2a["jpeg_quality"])
    )
    if not 1 <= jpeg_quality <= 95:
        raise ValueError("--jpeg-quality must be in [1, 95].")

    subsampling = int(
        codec.get(
            "subsampling",
            2,
        )
    )

    optimize = bool(
        codec.get(
            "optimize",
            False,
        )
    )

    ground_truth_config = phase2a.get("ground_truth")
    if not isinstance(ground_truth_config, dict):
        raise ValueError("phase2a.ground_truth is required; pseudo-label generation is disabled.")
    annotation_file = ground_truth_config.get("annotations")
    if not annotation_file:
        raise ValueError("phase2a.ground_truth.annotations must point to an official COCO instances JSON.")
    ground_truth = CocoGroundTruth(resolve_project_path(annotation_file))

    train_indices = build_frame_indices(
        phase2a["train_selection"]
    )

    validation_indices = build_frame_indices(
        phase2a["validation_selection"]
    )

    if set(train_indices) & set(validation_indices):
        raise ValueError(
            "Train and validation frame indices overlap."
        )

    if args.max_per_split is not None:
        if args.max_per_split <= 0:
            raise ValueError(
                "--max-per-split must be positive."
            )

        train_indices = train_indices[
            : args.max_per_split
        ]

        validation_indices = validation_indices[
            : args.max_per_split
        ]

    frame_name_template = str(
        phase2a["frame_name_template"]
    )

    print("========== PHASE 2A DATASET PREPARATION ==========")
    print("Config:", config_path)
    print("Source sequence:", source_dir)
    print("Dataset root:", dataset_root)
    print("Train frames:", len(train_indices))
    print("Validation frames:", len(validation_indices))
    print("Target size:", target_size)
    print("JPEG quality:", jpeg_quality)
    print("Ground-truth annotations:", ground_truth.path)
    print()

    train_result = prepare_split(
        split="train",
        frame_indices=train_indices,
        source_dir=source_dir,
        dataset_root=dataset_root,
        frame_name_template=frame_name_template,
        target_size=target_size,
        letterbox_fill=letterbox_fill,
        jpeg_quality=jpeg_quality,
        subsampling=subsampling,
        optimize=optimize,
        ground_truth=ground_truth,
        overwrite=args.overwrite,
    )

    validation_result = prepare_split(
        split="validation",
        frame_indices=validation_indices,
        source_dir=source_dir,
        dataset_root=dataset_root,
        frame_name_template=frame_name_template,
        target_size=target_size,
        letterbox_fill=letterbox_fill,
        jpeg_quality=jpeg_quality,
        subsampling=subsampling,
        optimize=optimize,
        ground_truth=ground_truth,
        overwrite=args.overwrite,
    )

    summary = {
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "dataset_root": str(dataset_root),
        "train": {
            "sample_count": train_result["sample_count"],
            "total_ground_truth_annotations": train_result[
                "total_annotation_count"
            ],
            "empty_annotation_frames": train_result[
                "empty_annotation_count"
            ],
            "manifest": str(
                train_result["manifest_path"]
            ),
        },
        "validation": {
            "sample_count": validation_result["sample_count"],
            "total_ground_truth_annotations": validation_result[
                "total_annotation_count"
            ],
            "empty_annotation_frames": validation_result[
                "empty_annotation_count"
            ],
            "manifest": str(
                validation_result["manifest_path"]
            ),
        },
        "annotation_source": "official_ground_truth",
        "annotation_file": str(ground_truth.path),
    }

    summary_path = dataset_root / "summary.json"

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
    print("========== PHASE 2A RESULT ==========")
    print(
        "Train samples:",
        train_result["sample_count"],
    )
    print(
        "Train ground-truth annotations:",
        train_result["total_annotation_count"],
    )
    print(
        "Train empty annotation frames:",
        train_result["empty_annotation_count"],
    )
    print(
        "Validation samples:",
        validation_result["sample_count"],
    )
    print(
        "Validation ground-truth annotations:",
        validation_result["total_annotation_count"],
    )
    print(
        "Validation empty annotation frames:",
        validation_result["empty_annotation_count"],
    )
    print("Summary:", summary_path)
    print("PHASE 2A PREPARATION: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 2A PREPARATION: FAIL: {error}",
            file=sys.stderr,
        )
        raise
