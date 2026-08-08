"""Compute task-metric BD-rate and decode-time overhead from a tidy CSV.

Required columns:
    dataset, task_model, task_metric, method, qp, bitrate, metric
Optional column:
    sequence, decode_time_ms

Each (dataset, task_model, method) curve must contain at least four distinct
QP points.  ``bitrate`` may use any unit, provided it is consistent within a
comparison.  ``metric`` must increase when task quality improves.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tet_vcm.evaluation.bd_rate import (
    RateMetricPoint,
    bd_rate,
    summarize_decode_times,
)


REQUIRED_COLUMNS = {
    "dataset",
    "task_model",
    "task_metric",
    "method",
    "qp",
    "bitrate",
    "metric",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate PCHIP BD-rate for task-performance curves."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--anchor", default="anchor")
    parser.add_argument("--test", default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-standard-qps", action="store_true",
        help="Require the canonical four-point set 22,27,32,37.",
    )
    parser.add_argument(
        "--qp-profile", choices=("any", "jvet4", "mpeg-vcm6"), default="any",
        help="Require any valid set, JVET {22,27,32,37}, or MPEG-VCM {22,...,47}.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV contains no operating points.")
    return rows


def group_rows(
    rows: list[dict[str, str]],
) -> dict[tuple[str, str, str, str, str], list[dict[str, str]]]:
    groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (
            row["dataset"],
            row.get("sequence", "all") or "all",
            row["task_model"],
            row["task_metric"],
            row["method"],
        )
        groups.setdefault(key, []).append(row)
    return groups


def points(rows: list[dict[str, str]]) -> list[RateMetricPoint]:
    return [
        RateMetricPoint(
            qp=int(row["qp"]),
            bitrate=float(row["bitrate"]),
            metric=float(row["metric"]),
        )
        for row in rows
    ]


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    groups = group_rows(rows)
    comparisons: list[dict[str, Any]] = []
    dataset_tasks = sorted({(key[0], key[1], key[2], key[3]) for key in groups})

    for dataset, sequence, task_model, task_metric in dataset_tasks:
        anchor_key = (dataset, sequence, task_model, task_metric, args.anchor)
        test_key = (dataset, sequence, task_model, task_metric, args.test)
        if anchor_key not in groups or test_key not in groups:
            raise ValueError(
                f"{dataset}/{sequence}/{task_model} must contain methods "
                f"{args.anchor!r} and {args.test!r}."
            )
        anchor_rows = groups[anchor_key]
        test_rows = groups[test_key]
        anchor_qps = sorted(int(row["qp"]) for row in anchor_rows)
        test_qps = sorted(int(row["qp"]) for row in test_rows)
        if anchor_qps != test_qps:
            raise ValueError("Anchor and test must use identical QP points.")
        qp_profile = "jvet4" if args.require_standard_qps else args.qp_profile
        expected_qps = {
            "jvet4": [22, 27, 32, 37],
            "mpeg-vcm6": [22, 27, 32, 37, 42, 47],
        }.get(qp_profile)
        if expected_qps is not None and anchor_qps != expected_qps:
            raise ValueError(
                f"Expected {qp_profile} QPs {expected_qps}, received {anchor_qps}."
            )
        if "map" in task_metric.lower():
            metric_values = [float(row["metric"]) for row in anchor_rows + test_rows]
            if any(value < 0.0 or value > 1.0 for value in metric_values):
                raise ValueError("mAP values must use the [0,1] scale.")
        try:
            measured_bd_rate = bd_rate(points(anchor_rows), points(test_rows))
            bd_status = "valid"
            bd_error = None
        except ValueError as error:
            measured_bd_rate = None
            bd_status = "invalid_rate_metric_curve"
            bd_error = str(error)
        result: dict[str, Any] = {
            "dataset": dataset,
            "sequence": sequence,
            "task_model": task_model,
            "task_metric": task_metric,
            "anchor": args.anchor,
            "test": args.test,
            "anchor_qps": anchor_qps,
            "test_qps": test_qps,
            "bd_rate_percent": measured_bd_rate,
            "bd_rate_status": bd_status,
            "bd_rate_error": bd_error,
        }

        if all(
            row.get("decode_time_ms", "").strip()
            for row in anchor_rows + test_rows
        ):
            anchor_time = summarize_decode_times(
                float(row["decode_time_ms"]) for row in anchor_rows
            )
            test_time = summarize_decode_times(
                float(row["decode_time_ms"]) for row in test_rows
            )
            result["anchor_decode_time"] = asdict(anchor_time)
            result["test_decode_time"] = asdict(test_time)
            result["decode_time_overhead_percent"] = (
                100.0
                * (test_time.mean_ms / anchor_time.mean_ms - 1.0)
                if anchor_time.mean_ms > 0
                else None
            )
        comparisons.append(result)

    payload = {
        "schema_version": 2,
        "bd_rate_convention": (
            "test versus anchor; negative values denote bitrate saving"
        ),
        "interpolation": "PCHIP over natural-log bitrate",
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
