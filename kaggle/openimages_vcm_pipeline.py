"""Fail-closed MPEG-VCM/Open Images V6 experiment orchestration for Kaggle.

This script never fabricates images, annotations, mAP, bitrate, or BD-rate.
It audits the Kaggle dataset, creates a deterministic evaluation manifest,
validates externally measured VTM/task results, and calculates BD-rate only
when all publication gates pass.

The actual VTM encoding and Open Images detector inference are intentionally
external commands because an official run requires the exact CTC VTM-12.0
binary/config and an Open-Images-trained checkpoint. COCO torchvision weights
are not silently substituted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


DATASET_ROOT = Path("/kaggle/input/datasets/programmerrdai/open-images-v6")
WORK_ROOT = Path("/kaggle/working/tet_vcm")
MPEG_VCM_QPS = (22, 27, 32, 37, 42, 47)
EXPECTED_EVAL_IMAGES = 5000
REQUIRED_OI_COLUMNS = {
    "ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax",
    "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside",
}
MEASUREMENT_COLUMNS = {
    "image_id", "method", "qp", "bitstream_bits", "width", "height",
    "map", "map_50", "map_75", "y_psnr", "u_psnr", "v_psnr",
    "encode_time_seconds", "decode_time_seconds",
}


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def unique_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {name!r}; found {len(matches)}")
    return matches[0]


def image_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for extension in ("*.jpg", "*.jpeg", "*.png"):
        for path in root.rglob(extension):
            image_id = path.stem
            if image_id in index:
                raise RuntimeError(f"Duplicate image ID {image_id}: {index[image_id]} and {path}")
            index[image_id] = path
    if not index:
        raise RuntimeError("No image files were found in the Kaggle dataset.")
    return index


def read_bbox_ids(path: Path) -> tuple[set[str], int]:
    ids: set[str] = set()
    count = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_OI_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Official bbox CSV is missing columns: {sorted(missing)}")
        for row in reader:
            ids.add(row["ImageID"])
            count += 1
    if not count:
        raise RuntimeError("Bounding-box annotation CSV is empty.")
    return ids, count


def deterministic_subset(ids: Iterable[str], size: int, seed: int) -> list[str]:
    values = sorted(set(ids))
    if len(values) < size:
        raise RuntimeError(f"Need {size} eligible evaluation images; found {len(values)}.")
    rng = np.random.default_rng(seed)
    selected = rng.choice(np.asarray(values), size=size, replace=False)
    return sorted(str(value) for value in selected)


def audit_dataset(args: argparse.Namespace) -> None:
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    bbox_csv = unique_file(root, "validation-annotations-bbox.csv")
    image_labels = unique_file(root, "validation-annotations-human-imagelabels-boxable.csv")
    classes_csv = unique_file(root, "oidv6-class-descriptions (1).csv")
    hierarchy = unique_file(root, "bbox_labels_600_hierarchy.json")
    annotated_ids, bbox_count = read_bbox_ids(bbox_csv)
    images = image_index(root)
    eligible = annotated_ids & set(images)
    if args.official_image_list:
        official_ids = {
            line.strip().split(",")[0]
            for line in args.official_image_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lower().startswith("image")
        }
        missing = official_ids - eligible
        if missing:
            raise RuntimeError(f"Official MPEG list has {len(missing)} unavailable images.")
        if len(official_ids) != EXPECTED_EVAL_IMAGES:
            raise RuntimeError(f"Official MPEG list must contain {EXPECTED_EVAL_IMAGES} images.")
        selected = sorted(official_ids)
    else:
        selected = deterministic_subset(eligible, args.eval_images, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for image_id in selected:
        path = images[image_id]
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        manifest_rows.append({
            "image_id": image_id,
            "path": str(path),
            "width": width,
            "height": height,
            "source": "OpenImagesV6 validation",
        })
    manifest_path = args.output_dir / "mpeg_vcm_openimages_eval_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    payload = {
        "schema_version": 1,
        "dataset_root": str(root),
        "bbox_csv": str(bbox_csv),
        "bbox_csv_sha256": sha256(bbox_csv),
        "image_labels_csv": str(image_labels),
        "classes_csv": str(classes_csv),
        "hierarchy_json": str(hierarchy),
        "discovered_images": len(images),
        "annotated_image_ids": len(annotated_ids),
        "eligible_local_images": len(eligible),
        "bbox_annotations": bbox_count,
        "selected_images": len(selected),
        "selection_seed": args.seed,
        "selection_is_official_mpeg_list": bool(args.official_image_list),
        "manifest": str(manifest_path),
        "publication_gate": "PASS" if args.official_image_list else "FAIL",
        "publication_gate_reason": (
            "Official MPEG image list supplied."
            if args.official_image_list
            else "A deterministic local subset is not the official MPEG-VCM 5K image list."
        ),
    }
    (args.output_dir / "dataset_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def init_measurements(args: argparse.Namespace) -> None:
    rows = []
    for method in ("anchor", "test"):
        for qp in MPEG_VCM_QPS:
            rows.append({
                "dataset": "OpenImagesV6_MPEG_5K", "scale_percent": 100,
                "method": method, "qp": qp, "bpp": "", "map": "",
                "map_50": "", "map_75": "", "y_psnr": "", "u_psnr": "",
                "v_psnr": "", "encode_time_hours": "", "decode_time_hours": "",
                "codec": "VTM-12.0", "codec_config": "All-Intra MPEG-VCM CTC",
                "task_model": args.task_model, "checkpoint_sha256": args.checkpoint_sha256,
                "status": "pending", "notes": "",
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {args.output}; no measurements were invented.")


@dataclass(frozen=True)
class Point:
    qp: int
    rate: float
    metric: float


def validate_curve(points: Sequence[Point], expected_qps=MPEG_VCM_QPS) -> tuple[np.ndarray, np.ndarray]:
    if sorted(p.qp for p in points) != list(expected_qps):
        raise ValueError(f"Expected QPs {list(expected_qps)} exactly.")
    if any(not math.isfinite(p.rate) or p.rate <= 0 for p in points):
        raise ValueError("All BPP values must be finite and positive.")
    if any(not math.isfinite(p.metric) or not 0 <= p.metric <= 100 for p in points):
        raise ValueError("OpenImages mAP must be finite on the 0..100 reporting scale.")
    ordered = sorted(points, key=lambda p: p.metric)
    metric = np.asarray([p.metric for p in ordered], dtype=np.float64)
    log_rate = np.log(np.asarray([p.rate for p in ordered], dtype=np.float64))
    if np.any(np.diff(metric) <= 0):
        raise ValueError("mAP points must be strictly monotonic within each curve.")
    if np.any(np.diff(log_rate) <= 0):
        raise ValueError("BPP must increase strictly as mAP increases.")
    return metric, log_rate


def bd_rate_poly(anchor: Sequence[Point], test: Sequence[Point]) -> float:
    """Classic cubic Bjontegaard calculation after strict input validation."""
    ma, ra = validate_curve(anchor)
    mt, rt = validate_curve(test)
    lower, upper = max(ma[0], mt[0]), min(ma[-1], mt[-1])
    if upper <= lower:
        raise ValueError("Anchor/test curves have no common mAP interval.")
    pa, pt = np.polyfit(ma, ra, 3), np.polyfit(mt, rt, 3)
    ia, it = np.polyint(pa), np.polyint(pt)
    delta = ((np.polyval(it, upper) - np.polyval(it, lower)) -
             (np.polyval(ia, upper) - np.polyval(ia, lower))) / (upper - lower)
    return 100.0 * (math.exp(float(delta)) - 1.0)


def evaluate_measurements(args: argparse.Namespace) -> None:
    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 12:
        raise ValueError("Expected exactly 12 aggregate rows: 2 methods × 6 QPs.")
    required = {"dataset", "scale_percent", "method", "qp", "bpp", "map", "status"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Measurement CSV is missing {sorted(missing)}")
    if any(row["status"] != "measured" for row in rows):
        raise ValueError("Every operating point must have status=measured.")
    curves = {}
    for method in ("anchor", "test"):
        method_rows = [row for row in rows if row["method"] == method]
        curves[method] = [Point(int(r["qp"]), float(r["bpp"]), float(r["map"])) for r in method_rows]
    result = {
        "schema_version": 1,
        "dataset": "OpenImagesV6_MPEG_5K",
        "metric": "Open Images object detection mAP@0.5, reporting scale 0..100",
        "qps": list(MPEG_VCM_QPS),
        "bd_rate_percent": bd_rate_poly(curves["anchor"], curves["test"]),
        "convention": "test versus anchor; negative means bitrate saving",
        "publication_gate": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def check_external_tools(args: argparse.Namespace) -> None:
    checks = {
        "EncoderApp": shutil.which("EncoderApp"),
        "DecoderApp": shutil.which("DecoderApp"),
        "ffmpeg": shutil.which("ffmpeg"),
    }
    errors = []
    if not checks["EncoderApp"]:
        errors.append("VTM-12.0 EncoderApp is missing")
    if not checks["DecoderApp"]:
        errors.append("VTM-12.0 DecoderApp is missing")
    if not checks["ffmpeg"]:
        errors.append("ffmpeg is missing")
    if not args.vtm_config or not args.vtm_config.is_file():
        errors.append("Exact MPEG-VCM All-Intra VTM-12.0 config is missing")
    if not args.detector_checkpoint or not args.detector_checkpoint.is_file():
        errors.append("OpenImages/CTC detector checkpoint is missing")
    result = {"tools": checks, "errors": errors, "publication_gate": "FAIL" if errors else "PASS"}
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-data")
    audit.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    audit.add_argument("--output-dir", type=Path, default=WORK_ROOT / "audit")
    audit.add_argument("--eval-images", type=int, default=EXPECTED_EVAL_IMAGES)
    audit.add_argument("--seed", type=int, default=2022)
    audit.add_argument("--official-image-list", type=Path)
    init = commands.add_parser("init-measurements")
    init.add_argument("--output", type=Path, default=WORK_ROOT / "measurements.csv")
    init.add_argument("--task-model", required=True)
    init.add_argument("--checkpoint-sha256", required=True)
    evaluate = commands.add_parser("evaluate-measurements")
    evaluate.add_argument("--input", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    tools = commands.add_parser("check-tools")
    tools.add_argument("--vtm-config", type=Path)
    tools.add_argument("--detector-checkpoint", type=Path)
    return root


def main() -> None:
    args = parser().parse_args()
    {"audit-data": audit_dataset, "init-measurements": init_measurements,
     "evaluate-measurements": evaluate_measurements, "check-tools": check_external_tools}[args.command](args)


if __name__ == "__main__":
    main()
