"""PyTorch dataset that reads Phase 2A JSON manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


ImageSource = Literal["original", "reconstructed"]


class ManifestDetectionDataset(Dataset):
    """Load processed images and official detection targets from a manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_source: ImageSource = "reconstructed",
        return_metadata: bool = False,
        require_official_ground_truth: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        if image_source not in {"original", "reconstructed"}:
            raise ValueError(
                "image_source must be 'original' or 'reconstructed'."
            )

        self.image_source = image_source
        self.return_metadata = return_metadata

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        if "metadata" not in manifest:
            raise ValueError("Manifest is missing 'metadata'.")

        if "samples" not in manifest:
            raise ValueError("Manifest is missing 'samples'.")

        self.metadata: dict[str, Any] = manifest["metadata"]
        self.samples: list[dict[str, Any]] = manifest["samples"]
        if require_official_ground_truth:
            if self.metadata.get("annotation_source") != "official_ground_truth":
                raise ValueError(
                    "Manifest is not official ground truth; pseudo-label manifests are disabled."
                )
            invalid = [
                sample.get("frame_name", "<unknown>")
                for sample in self.samples
                if sample.get("label_source") != "official_ground_truth"
            ]
            if invalid:
                raise ValueError(
                    "Manifest contains a non-ground-truth label "
                    f"(first: {invalid[0]})."
                )

        # Manifests are stored in:
        # dataset_root/manifests/train.json
        self.dataset_root = self.manifest_path.parent.parent

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        index: int,
    ):
        sample = self.samples[index]

        path_key = (
            "original_path"
            if self.image_source == "original"
            else "reconstructed_path"
        )

        image_path = self.dataset_root / sample[path_key]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Processed image not found: {image_path}"
            )

        with Image.open(image_path) as pil_image:
            rgb_image = pil_image.convert("RGB").copy()

        image = pil_to_tensor(rgb_image)
        image = image.to(dtype=torch.float32).div(255.0)

        boxes_data = sample.get("boxes", [])
        labels_data = sample.get("labels", [])

        if boxes_data:
            boxes = torch.tensor(
                boxes_data,
                dtype=torch.float32,
            ).reshape(-1, 4)
        else:
            boxes = torch.zeros(
                (0, 4),
                dtype=torch.float32,
            )

        if labels_data:
            labels = torch.tensor(
                labels_data,
                dtype=torch.int64,
            )
        else:
            labels = torch.zeros(
                (0,),
                dtype=torch.int64,
            )

        if boxes.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Box/label count mismatch in sample: {sample['frame_name']}"
            )

        if boxes.numel() > 0:
            area = (
                (boxes[:, 2] - boxes[:, 0])
                * (boxes[:, 3] - boxes[:, 1])
            )
        else:
            area = torch.zeros(
                (0,),
                dtype=torch.float32,
            )

        iscrowd = torch.zeros(
            (boxes.shape[0],),
            dtype=torch.int64,
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(
                [int(sample["image_id"])],
                dtype=torch.int64,
            ),
            "area": area,
            "iscrowd": iscrowd,
        }

        if self.return_metadata:
            return image, target, sample

        return image, target


def detection_collate_fn(batch):
    """Keep variable-length detection targets as Python lists."""

    images, targets = zip(*batch)
    return list(images), list(targets)
