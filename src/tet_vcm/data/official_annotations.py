"""COCO detection annotations for ground-truth-only local experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GroundTruth:
    """One image's official detection annotations in source-image coordinates."""

    image_id: int
    boxes: list[list[float]]
    labels: list[int]
    category_names: list[str]


class CocoGroundTruth:
    """Read a COCO instances JSON and fail when an image has no annotation entry."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Official annotation file not found: {self.path}")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("COCO annotation file must contain a JSON object.")
        images = payload.get("images")
        annotations = payload.get("annotations")
        categories = payload.get("categories")
        if not all(isinstance(value, list) for value in (images, annotations, categories)):
            raise ValueError("COCO annotation file requires images, annotations, and categories arrays.")

        self._categories = {
            int(category["id"]): str(category["name"])
            for category in categories
            if "id" in category and "name" in category
        }
        if not self._categories:
            raise ValueError("COCO annotation file contains no valid categories.")
        self._images_by_name: dict[str, int] = {}
        for image in images:
            if "id" not in image or "file_name" not in image:
                raise ValueError("Every COCO image requires id and file_name.")
            name = Path(str(image["file_name"])).name
            if name in self._images_by_name:
                raise ValueError(f"Duplicate COCO image filename: {name}")
            self._images_by_name[name] = int(image["id"])
        self._annotations: dict[int, list[dict]] = {image_id: [] for image_id in self._images_by_name.values()}
        for annotation in annotations:
            if annotation.get("iscrowd", 0):
                continue
            image_id = int(annotation.get("image_id", -1))
            category_id = int(annotation.get("category_id", -1))
            bbox = annotation.get("bbox")
            if image_id not in self._annotations or category_id not in self._categories:
                continue
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError("Every COCO annotation bbox must be [x, y, width, height].")
            self._annotations[image_id].append(annotation)

    def for_filename(self, filename: str) -> GroundTruth:
        name = Path(filename).name
        if name not in self._images_by_name:
            raise KeyError(f"Official annotation is missing image filename: {name}")
        image_id = self._images_by_name[name]
        boxes: list[list[float]] = []
        labels: list[int] = []
        names: list[str] = []
        for annotation in self._annotations[image_id]:
            x, y, width, height = (float(value) for value in annotation["bbox"])
            if width <= 0 or height <= 0:
                continue
            category_id = int(annotation["category_id"])
            boxes.append([x, y, x + width, y + height])
            labels.append(category_id)
            names.append(self._categories[category_id])
        return GroundTruth(image_id=image_id, boxes=boxes, labels=labels, category_names=names)
