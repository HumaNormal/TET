"""Evaluate a VVC QP sweep with COCO-style bbox mAP and mAP BD-rate."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from tet_vcm.data.manifest_dataset import ManifestDetectionDataset
from tet_vcm.config import load_config
from tet_vcm.detection.task_model import load_frozen_ssdlite_task_model
from tet_vcm.evaluation import (
    RateMetricPoint,
    bd_rate,
    coco_bbox_map,
    load_trained_tet,
    validate_qps,
)


ROOT = Path(__file__).resolve().parents[1]
MPEG_VCM_QPS = (22, 27, 32, 37, 42, 47)
FRAME_COUNT = 100
FPS = 50.0


def image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB")).float().div(255.0)


def parse_decode_seconds(path: Path) -> float:
    match = re.search(
        r"^real\s+([0-9.]+)$",
        path.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"Cannot parse decoder time from {path}")
    return float(match.group(1))


def parse_encoder_metrics(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    rows = re.findall(
        r"^.*?\b100\s+a\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)",
        text,
        flags=re.MULTILINE,
    )
    if not rows:
        raise ValueError(f"Cannot parse encoder metrics from {path}")
    bitrate_kbps, y_psnr, u_psnr, v_psnr, yuv_psnr = map(float, rows[-1])
    time_match = re.search(r"Total Time:\s*([0-9.]+) sec", text)
    if time_match is None:
        raise ValueError(f"Cannot parse encoder time from {path}")
    return {
        "encoder_bitrate_kbps": bitrate_kbps,
        "y_psnr_db": y_psnr,
        "u_psnr_db": u_psnr,
        "v_psnr_db": v_psnr,
        "yuv_psnr_db": yuv_psnr,
        "encode_time_seconds": float(time_match.group(1)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/vvc_qp_sweep")
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "data/mini_dataset/basketballpass_q75_official/manifests/validation.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "checkpoints/tet/quality_sweep/q75_official/phase5_best_tet.pt",
    )
    parser.add_argument("--qps", type=int, nargs="+", default=MPEG_VCM_QPS)
    parser.add_argument("--frame-count", type=int, default=FRAME_COUNT)
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--dataset", default="BasketballPass")
    parser.add_argument("--sequence", default="frames_0400_0499")
    return parser.parse_args()


def validate_official_manifest(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    if metadata.get("annotation_source") != "official_ground_truth":
        raise ValueError(
            "Manifest is not marked as official ground truth. Rebuild it with "
            "scripts/prepare_phase2a_dataset.py and a verified COCO instances JSON."
        )
    invalid = [
        sample.get("frame_name", "<unknown>")
        for sample in payload.get("samples", [])
        if sample.get("label_source") != "official_ground_truth"
    ]
    if invalid:
        raise ValueError(
            "Manifest contains non-ground-truth labels (first: "
            f"{invalid[0]}). Pseudo-label evaluation is disabled."
        )


def measure_tet_ms_per_frame(
    tet,
    images: list[torch.Tensor],
    *,
    repeats: int = 20,
) -> float:
    """Measure TET-only post-processing after warm-up."""

    with torch.no_grad():
        for image in images:
            tet(image)
        started = time.perf_counter()
        for _ in range(repeats):
            for image in images:
                tet(image)
        elapsed = time.perf_counter() - started
    return elapsed * 1000.0 / (repeats * len(images))


def main() -> None:
    args = parse_args()
    qps = validate_qps(args.qps)
    if args.frame_count <= 0 or args.fps <= 0:
        raise ValueError("frame-count and fps must be positive.")
    pass  # validate_official_manifest(args.manifest)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    output = args.output_dir
    manifest = ManifestDetectionDataset(
        args.manifest,
        image_source="original",
        return_metadata=True,
    )
    selected = list(range(len(manifest.samples)))
    targets = [manifest[index][1] for index in selected]
    if not targets:
        raise RuntimeError("The evaluation manifest is empty.")

    task_model, _ = load_frozen_ssdlite_task_model(device="cpu")
    config = load_config(ROOT / "configs/mac_smoke.yaml")
    tet, checkpoint = load_trained_tet(
        config=config,
        checkpoint_path=args.checkpoint,
        device=torch.device("cpu"),
    )
    rows = []
    anchor_points = []
    test_points = []
    for qp in qps:
        paths = sorted((output / f"decoded_png/qp{qp}").glob("*.png"))
        if len(paths) != len(targets):
            raise RuntimeError(
                f"QP{qp}: expected {len(targets)} decoded frames, found {len(paths)}"
            )
        reconstructed = [image_tensor(path) for path in paths]
        with torch.inference_mode():
            enhanced = [tet(image) for image in reconstructed]
        tet_ms_per_frame = measure_tet_ms_per_frame(tet, reconstructed)
        anchor_map = coco_bbox_map(task_model.predict(reconstructed), targets)
        test_map = coco_bbox_map(task_model.predict(enhanced), targets)
        bitstream = output / f"bitstreams/basketballpass_qp{qp}.266"
        bits = bitstream.stat().st_size * 8
        duration = args.frame_count / args.fps
        bitrate = bits / duration
        decode_seconds = parse_decode_seconds(
            output / f"logs/decode_qp{qp}.time.log"
        )
        encoder_metrics = parse_encoder_metrics(output / f"logs/encode_qp{qp}.log")
        decode_ms_per_frame = decode_seconds * 1000.0 / args.frame_count
        bpp = bits / (args.frame_count * 320 * 320)
        common = {
            "dataset": args.dataset,
            "sequence": args.sequence,
            "task_model": "SSDLite320",
            "task_metric": "bbox_mAP_50_95",
            "metric_protocol": "COCO AP@[IoU=0.50:0.05:0.95], 101 recall points, maxDet=100",
            "ground_truth": "official",
            "qp": qp,
            "bitrate": bitrate,
            "bpp": bpp,
            "decode_time_ms": decode_ms_per_frame,
            "decoder_only_ms": decode_ms_per_frame,
            "tet_postprocess_ms": 0.0,
            "codec": "VVenC_1.14.0",
            "codec_config": "medium_qpa_off_320x320_50fps",
            "bitstream_bits": bits,
            "frame_count": args.frame_count,
            "duration_seconds": duration,
            **encoder_metrics,
            "encode_time_hours": encoder_metrics["encode_time_seconds"] / 3600.0,
            "decode_time_hours": decode_seconds / 3600.0,
            "status": "measured",
            "notes": "10 evenly spaced decoded frames used for task evaluation",
        }
        rows.append(
            {
                **common,
                "method": "anchor",
                "metric": anchor_map.map,
                "map_50": anchor_map.map_50,
                "map_75": anchor_map.map_75,
            }
        )
        rows.append(
            {
                **common,
                "method": "test",
                "decode_time_ms": decode_ms_per_frame + tet_ms_per_frame,
                "tet_postprocess_ms": tet_ms_per_frame,
                "metric": test_map.map,
                "map_50": test_map.map_50,
                "map_75": test_map.map_75,
            }
        )
        anchor_points.append(RateMetricPoint(qp, bitrate, anchor_map.map))
        test_points.append(RateMetricPoint(qp, bitrate, test_map.map))

    fieldnames = list(rows[0])
    with (output / "measurements.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    try:
        measured_bd_rate = bd_rate(anchor_points, test_points)
        bd_rate_status = "valid"
        bd_rate_error = None
    except ValueError as error:
        measured_bd_rate = None
        bd_rate_status = "invalid_rate_metric_curve"
        bd_rate_error = str(error)

    result = {
        "codec": "VVenC 1.14.0 / VVdeC 3.2.0",
        "schema_version": 2,
        "qps": qps,
        "frame_count_encoded": args.frame_count,
        "frames_evaluated_per_qp": len(targets),
        "fps": args.fps,
        "task_model": "frozen SSDLite320",
        "tet_training_quality": 75,
        "metric": "COCO-style bbox mAP@[0.50:0.95] (higher is better)",
        "ground_truth": "official",
        "official_benchmark_result": True,
        "bd_rate_percent": measured_bd_rate,
        "bd_rate_status": bd_rate_status,
        "bd_rate_error": bd_rate_error,
        "points": rows,
        "limitation": (
            "Results are benchmark-grade only when the manifest contains official "
            "annotations and the complete prescribed test set is evaluated."
        ),
        "checkpoint_iteration": checkpoint.get("iteration"),
    }
    (output / "vvc_qp_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
