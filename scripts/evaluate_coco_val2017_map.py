"""Evaluate a frozen detector on local COCO 2017 validation with COCOeval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

from tet_vcm.config import load_config
from tet_vcm.detection.task_model import load_frozen_ssdlite_task_model


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/coco_val2017.yaml")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="Optional diagnostic limit. A limited run is not a COCO Val2017 benchmark result.",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB")).float().div(255.0)


def predictions_to_coco(prediction: dict[str, torch.Tensor], image_id: int) -> list[dict[str, float | int | list[float]]]:
    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()
    rows: list[dict[str, float | int | list[float]]] = []
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = (float(value) for value in box.tolist())
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            continue
        rows.append({
            "image_id": image_id,
            "category_id": int(label),
            "bbox": [x1, y1, width, height],
            "score": float(score),
        })
    return rows


def main() -> None:
    args = parse_args()
    config = load_config(resolve(args.config))
    settings = config["coco_evaluation"]
    image_dir = resolve(args.image_dir or settings["image_dir"])
    annotations = resolve(args.annotations or settings["annotation_file"])
    output_dir = resolve(args.output_dir or settings["output_dir"])
    if not image_dir.is_dir():
        raise FileNotFoundError(f"COCO image directory not found: {image_dir}")
    if not annotations.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {annotations}")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max-images must be positive.")

    torch.set_num_threads(int(config["runtime"].get("cpu_threads", 2)))
    torch.manual_seed(int(config["project"]["seed"]))
    coco_gt = COCO(str(annotations))
    image_ids = sorted(coco_gt.getImgIds())
    if args.max_images is not None:
        image_ids = image_ids[:args.max_images]
    missing = [
        image["file_name"]
        for image in coco_gt.loadImgs(image_ids)
        if not (image_dir / image["file_name"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} COCO images are missing (first: {missing[0]}).")

    task_model, _ = load_frozen_ssdlite_task_model(device="cpu")
    detections: list[dict[str, float | int | list[float]]] = []
    started = time.perf_counter()
    for image in tqdm(coco_gt.loadImgs(image_ids), desc="COCO Val2017 mAP", unit="image"):
        prediction = task_model.predict([image_tensor(image_dir / image["file_name"])])[0]
        detections.extend(predictions_to_coco(prediction, int(image["id"])))
    elapsed_seconds = time.perf_counter() - started

    output_dir.mkdir(parents=True, exist_ok=True)
    detections_path = output_dir / "bbox_detections.json"
    detections_path.write_text(json.dumps(detections), encoding="utf-8")
    coco_dt = coco_gt.loadRes(str(detections_path))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")
    result = {
        "dataset": "COCO_2017_val",
        "images_evaluated": len(image_ids),
        "official_benchmark_result": len(image_ids) == len(coco_gt.getImgIds()),
        "task_model": settings["task_model"],
        "task_metric": settings["metric"],
        "metric_protocol": settings["metric_protocol"],
        "annotation_file": str(annotations),
        "image_dir": str(image_dir),
        "detections": len(detections),
        "elapsed_seconds": elapsed_seconds,
        **{name: float(evaluator.stats[index]) for index, name in enumerate(names)},
    }
    summary_path = output_dir / "coco_bbox_map_summary.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
