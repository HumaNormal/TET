"""Create a MPEG-VCM-style flat summary from the measured JSON payload."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "scale_percent", "dataset", "sequence", "qp",
    "reference_bpp", "reference_map", "reference_map_50", "reference_map_75",
    "reference_y_psnr", "reference_u_psnr", "reference_v_psnr",
    "reference_enc_time_h", "reference_dec_time_h",
    "test_bpp", "test_map", "test_map_50", "test_map_75",
    "test_y_psnr", "test_u_psnr", "test_v_psnr",
    "test_enc_time_h", "test_dec_time_h", "enc_ratio", "dec_ratio",
    "bd_rate_map_percent", "bd_rate_status", "ground_truth", "official_result",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=100)
    return parser.parse_args()


def create_rows(payload: dict, scale: int) -> list[dict]:
    points = payload["points"]
    rows = []
    for qp in payload["qps"]:
        anchor = next(row for row in points if row["qp"] == qp and row["method"] == "anchor")
        test = next(row for row in points if row["qp"] == qp and row["method"] == "test")
        anchor_dec_h = anchor["decode_time_hours"]
        test_dec_h = test["decode_time_ms"] * anchor["frame_count"] / 3_600_000.0
        rows.append({
            "scale_percent": scale,
            "dataset": anchor["dataset"], "sequence": anchor["sequence"], "qp": qp,
            "reference_bpp": anchor["bpp"], "reference_map": anchor["metric"],
            "reference_map_50": anchor["map_50"], "reference_map_75": anchor["map_75"],
            "reference_y_psnr": anchor["y_psnr_db"], "reference_u_psnr": anchor["u_psnr_db"],
            "reference_v_psnr": anchor["v_psnr_db"],
            "reference_enc_time_h": anchor["encode_time_hours"],
            "reference_dec_time_h": anchor_dec_h,
            "test_bpp": test["bpp"], "test_map": test["metric"],
            "test_map_50": test["map_50"], "test_map_75": test["map_75"],
            "test_y_psnr": "", "test_u_psnr": "", "test_v_psnr": "",
            "test_enc_time_h": anchor["encode_time_hours"], "test_dec_time_h": test_dec_h,
            "enc_ratio": 1.0,
            "dec_ratio": test_dec_h / anchor_dec_h if anchor_dec_h else None,
            "bd_rate_map_percent": payload["bd_rate_percent"],
            "bd_rate_status": payload["bd_rate_status"],
            "ground_truth": payload["ground_truth"],
            "official_result": payload["official_benchmark_result"],
        })
    return rows


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = create_rows(payload, args.scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps({
        "schema": "mpeg-vcm-summary-v1", "rows": rows,
        "warnings": [
            "PoC proxy: pseudo-labels and 10 sampled task frames.",
            "Test PSNR is unavailable because TET output is not encoded as a full YUV sequence.",
            payload.get("bd_rate_error"),
        ],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
