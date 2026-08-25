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
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument(
        "--tet-mode",
        action="store_true",
        help=(
            "Require TET post-processing provenance: anchor and test must use "
            "the identical measured bitstream at every QP."
        ),
    )
    return parser.parse_args(argv)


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


def validate_tet_bitstream_provenance(
    anchor_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
) -> None:
    """Verify the zero-side-information rate model used by TET.

    TET is applied after decoding, so it must not create a second encoded
    stream. Anchor and test at the same QP therefore share bitstream size,
    duration, and the bitrate derived from those measured values.
    """

    test_by_qp = {int(row["qp"]): row for row in test_rows}
    for anchor in anchor_rows:
        qp = int(anchor["qp"])
        test = test_by_qp[qp]
        try:
            anchor_bits = int(anchor["bitstream_bits"])
            test_bits = int(test["bitstream_bits"])
            anchor_duration = float(anchor["duration_seconds"])
            test_duration = float(test["duration_seconds"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "--tet-mode requires bitstream_bits and duration_seconds for "
                f"both methods at QP{qp}."
            ) from error
        if (
            anchor_bits <= 0
            or test_bits <= 0
            or anchor_duration <= 0
            or test_duration <= 0
        ):
            raise ValueError(
                "--tet-mode requires positive bitstream_bits and "
                f"duration_seconds at QP{qp}."
            )
        if anchor_bits != test_bits or not math.isclose(
            anchor_duration, test_duration, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(
                f"TET anchor/test must share one encoded bitstream at QP{qp}; "
                "bitstream_bits or duration_seconds differs."
            )
        measured_rate = anchor_bits / anchor_duration
        for method, row in (("anchor", anchor), ("test", test)):
            if not math.isclose(
                float(row["bitrate"]), measured_rate, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"{method} bitrate at QP{qp} does not equal "
                    "bitstream_bits / duration_seconds."
                )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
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
        if args.tet_mode:
            validate_tet_bitstream_provenance(anchor_rows, test_rows)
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
        if args.tet_mode:
            result["rate_provenance"] = (
                "shared measured bitstream_bits / duration_seconds; "
                "TET side information = 0"
            )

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
        "tet_mode": args.tet_mode,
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
