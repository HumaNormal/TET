import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from tet_vcm.data.manifest_dataset import (
    ManifestDetectionDataset,
    detection_collate_fn,
)


def create_test_manifest(
    root: Path,
) -> Path:
    image_dir = (
        root
        / "train"
        / "reconstructed"
    )

    manifest_dir = (
        root
        / "manifests"
    )

    image_dir.mkdir(
        parents=True,
    )

    manifest_dir.mkdir(
        parents=True,
    )

    image_path = (
        image_dir
        / "frame_0000_q50.png"
    )

    Image.new(
        "RGB",
        (320, 320),
        color=(40, 80, 120),
    ).save(image_path)

    manifest = {
        "metadata": {
            "dataset_name": "test",
            "split": "train",
            "sample_count": 1,
            "annotation_source": "official_ground_truth",
        },
        "samples": [
            {
                "image_id": 0,
                "frame_name": "frame_0000.png",
                "reconstructed_path": (
                    "train/reconstructed/"
                    "frame_0000_q50.png"
                ),
                "original_path": (
                    "train/reconstructed/"
                    "frame_0000_q50.png"
                ),
                "boxes": [
                    [10.0, 20.0, 100.0, 200.0]
                ],
                "labels": [1],
                "label_source": "official_ground_truth",
            }
        ],
    }

    manifest_path = (
        manifest_dir
        / "train.json"
    )

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return manifest_path


def test_manifest_dataset_reads_detection_target(
    tmp_path: Path,
) -> None:
    manifest_path = create_test_manifest(
        tmp_path
    )

    dataset = ManifestDetectionDataset(
        manifest_path,
        image_source="reconstructed",
    )

    assert len(dataset) == 1

    image, target = dataset[0]

    assert image.shape == (
        3,
        320,
        320,
    )

    assert image.dtype == torch.float32

    assert target["boxes"].shape == (
        1,
        4,
    )

    assert target["labels"].dtype == torch.int64

    assert target["labels"].tolist() == [1]

    assert target["area"].shape == (1,)

    assert target["iscrowd"].tolist() == [0]


def test_detection_collate_fn(
    tmp_path: Path,
) -> None:
    manifest_path = create_test_manifest(
        tmp_path
    )

    dataset = ManifestDetectionDataset(
        manifest_path
    )

    batch = [
        dataset[0],
        dataset[0],
    ]

    images, targets = detection_collate_fn(
        batch
    )

    assert len(images) == 2
    assert len(targets) == 2


def test_manifest_dataset_rejects_pseudo_labels(tmp_path: Path) -> None:
    manifest_path = create_test_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["metadata"]["annotation_source"] = "pseudo_label"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="pseudo-label"):
        ManifestDetectionDataset(manifest_path)
