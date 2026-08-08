"""Validate the processed Phase 2A mini dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from tet_vcm.config import load_config
from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
    detection_collate_fn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Phase 2A dataset."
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

    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def validate_dataset(
    dataset: ManifestDetectionDataset,
    expected_width: int,
    expected_height: int,
) -> dict:
    label_counter: Counter[int] = Counter()
    empty_count = 0

    for index in range(len(dataset)):
        image, target, metadata = dataset[index]

        if image.dtype != torch.float32:
            raise AssertionError(
                f"Image {index} is not float32."
            )

        if tuple(image.shape) != (
            3,
            expected_height,
            expected_width,
        ):
            raise AssertionError(
                f"Invalid image shape at index {index}: "
                f"{tuple(image.shape)}"
            )

        if image.min().item() < 0.0:
            raise AssertionError(
                f"Image {index} contains values below 0."
            )

        if image.max().item() > 1.0:
            raise AssertionError(
                f"Image {index} contains values above 1."
            )

        boxes = target["boxes"]
        labels = target["labels"]

        if boxes.shape[0] != labels.shape[0]:
            raise AssertionError(
                f"Box/label mismatch at index {index}."
            )

        if boxes.numel() == 0:
            empty_count += 1
        else:
            if not torch.all(
                boxes[:, 0] >= 0
            ):
                raise AssertionError(
                    f"Negative x1 at index {index}."
                )

            if not torch.all(
                boxes[:, 1] >= 0
            ):
                raise AssertionError(
                    f"Negative y1 at index {index}."
                )

            if not torch.all(
                boxes[:, 2] <= expected_width
            ):
                raise AssertionError(
                    f"x2 outside image at index {index}."
                )

            if not torch.all(
                boxes[:, 3] <= expected_height
            ):
                raise AssertionError(
                    f"y2 outside image at index {index}."
                )

            if not torch.all(
                boxes[:, 2] > boxes[:, 0]
            ):
                raise AssertionError(
                    f"Degenerate box width at index {index}."
                )

            if not torch.all(
                boxes[:, 3] > boxes[:, 1]
            ):
                raise AssertionError(
                    f"Degenerate box height at index {index}."
                )

        for label in labels.tolist():
            label_counter[int(label)] += 1

        original_path = (
            dataset.dataset_root
            / metadata["original_path"]
        )

        reconstructed_path = (
            dataset.dataset_root
            / metadata["reconstructed_path"]
        )

        preview_path = (
            dataset.dataset_root
            / metadata["preview_path"]
        )

        for path in [
            original_path,
            reconstructed_path,
            preview_path,
        ]:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing Phase 2A file: {path}"
                )

    return {
        "sample_count": len(dataset),
        "empty_count": empty_count,
        "label_counter": label_counter,
    }


def main() -> None:
    args = parse_args()
    config = load_config(
        resolve_path(args.config)
    )

    phase2a = config["phase2a"]

    if args.dataset_dir is None:
        dataset_root = resolve_path(
            phase2a["output_dataset_dir"]
        )
    else:
        dataset_root = resolve_path(
            args.dataset_dir
        )

    train_manifest = (
        dataset_root
        / "manifests"
        / "train.json"
    )

    validation_manifest = (
        dataset_root
        / "manifests"
        / "validation.json"
    )

    train_dataset = ManifestDetectionDataset(
        train_manifest,
        image_source="reconstructed",
        return_metadata=True,
    )

    validation_dataset = ManifestDetectionDataset(
        validation_manifest,
        image_source="reconstructed",
        return_metadata=True,
    )

    expected_width = int(
        phase2a["target_width"]
    )

    expected_height = int(
        phase2a["target_height"]
    )

    train_result = validate_dataset(
        train_dataset,
        expected_width=expected_width,
        expected_height=expected_height,
    )

    validation_result = validate_dataset(
        validation_dataset,
        expected_width=expected_width,
        expected_height=expected_height,
    )

    train_frames = {
        sample["frame_name"]
        for sample in train_dataset.samples
    }

    validation_frames = {
        sample["frame_name"]
        for sample in validation_dataset.samples
    }

    overlap = (
        train_frames
        & validation_frames
    )

    if overlap:
        raise AssertionError(
            f"Train/validation overlap: {sorted(overlap)}"
        )

    # Test one real DataLoader batch.
    loader_dataset = ManifestDetectionDataset(
        train_manifest,
        image_source="reconstructed",
        return_metadata=False,
    )

    loader = DataLoader(
        loader_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    images, targets = next(
        iter(loader)
    )

    if len(images) != 1:
        raise AssertionError(
            "Unexpected image batch size."
        )

    if len(targets) != 1:
        raise AssertionError(
            "Unexpected target batch size."
        )

    print("========== PHASE 2A DATASET CHECK ==========")
    print("Dataset root:", dataset_root)
    print("Train samples:", train_result["sample_count"])
    print("Validation samples:", validation_result["sample_count"])
    print("Train empty frames:", train_result["empty_count"])
    print(
        "Validation empty frames:",
        validation_result["empty_count"],
    )
    print(
        "Train label counts:",
        dict(train_result["label_counter"]),
    )
    print(
        "Validation label counts:",
        dict(validation_result["label_counter"]),
    )
    print("Train/validation overlap:", len(overlap))
    print("Batch image shape:", tuple(images[0].shape))
    print("Batch boxes shape:", tuple(targets[0]["boxes"].shape))
    print("PHASE 2A DATASET CHECK: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"PHASE 2A DATASET CHECK: FAIL: {error}",
            file=sys.stderr,
        )
        raise