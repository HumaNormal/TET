"""Create and validate a BD-rate measurement sheet.

This utility deliberately separates an experiment plan from measured values.
It never invents bitrate, task metric, or decoder timing.

Examples
--------
Create the report-equivalent template::

    python scripts/prepare_measurements.py init \
      --output measurements.csv

Set one measured operating point::

    python scripts/prepare_measurements.py set \
      --input measurements.csv \
      --dataset JVET-CTC_OpenImages \
      --task-model RetinaNet \
      --method anchor --qp 22 \
      --bitrate 1234567 --metric 0.381 \
      --decode-time-ms 12.4

Validate completeness before BD-rate evaluation::

    python scripts/prepare_measurements.py validate \
      --input measurements.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable


FIELDNAMES = [
    "dataset",
    "sequence",
    "task_model",
    "task_metric",
    "method",
    "qp",
    "bitrate",
    "metric",
    "decode_time_ms",
    "codec",
    "codec_config",
    "bitstream_bits",
    "frame_count",
    "duration_seconds",
    "status",
    "notes",
]

DEFAULT_EXPERIMENTS = [
    ("JVET-CTC_OpenImages", "all", "RetinaNet", "bbox_mAP"),
    ("JVET-CTC_OpenImages", "all", "Faster_R-CNN", "bbox_mAP"),
    ("JVET-CTC_OpenImages", "all", "Mask_R-CNN", "segm_mAP"),
    ("SFU-HW", "REPLACE_WITH_SEQUENCE", "REPLACE_WITH_TASK_MODEL", "REPLACE_WITH_METRIC"),
]
DEFAULT_METHODS = ("anchor", "test")
DEFAULT_QPS = (22, 27, 32, 37)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create or validate a rate--task measurement CSV."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init_parser = commands.add_parser("init")
    init_parser.add_argument("--output", type=Path, required=True)
    init_parser.add_argument("--qps", type=int, nargs="+", default=DEFAULT_QPS)
    init_parser.add_argument(
        "--codec",
        default="REPLACE_WITH_CODEC",
        help="Codec name/build identifier recorded in every row.",
    )
    init_parser.add_argument(
        "--codec-config",
        default="REPLACE_WITH_CTC_CONFIG",
    )
    init_parser.add_argument("--overwrite", action="store_true")

    set_parser = commands.add_parser("set")
    set_parser.add_argument("--input", type=Path, required=True)
    set_parser.add_argument("--dataset", required=True)
    set_parser.add_argument("--sequence", default=None)
    set_parser.add_argument("--task-model", required=True)
    set_parser.add_argument("--method", required=True)
    set_parser.add_argument("--qp", type=int, required=True)
    set_parser.add_argument("--bitrate", type=float, default=None)
    set_parser.add_argument("--metric", type=float, required=True)
    set_parser.add_argument("--decode-time-ms", type=float, default=None)
    set_parser.add_argument("--bitstream-bits", type=int, default=None)
    set_parser.add_argument("--frame-count", type=int, default=None)
    set_parser.add_argument("--duration-seconds", type=float, default=None)
    set_parser.add_argument("--notes", default=None)

    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("--input", type=Path, required=True)
    validate_parser.add_argument(
        "--allow-missing-decode-time",
        action="store_true",
    )
    return parser


def validate_qp_list(qps: Iterable[int]) -> list[int]:
    values = [int(qp) for qp in qps]
    if len(values) < 4:
        raise ValueError("At least four distinct QPs are required.")
    if len(values) != len(set(values)):
        raise ValueError("QP list contains duplicates.")
    if any(qp < 0 or qp > 63 for qp in values):
        raise ValueError("Every QP must be in [0, 63].")
    return sorted(values)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(FIELDNAMES) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        return list(reader)


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def init_sheet(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} already exists; pass --overwrite to replace it."
        )
    qps = validate_qp_list(args.qps)
    rows = []
    for dataset, sequence, task_model, task_metric in DEFAULT_EXPERIMENTS:
        for method in DEFAULT_METHODS:
            for qp in qps:
                rows.append(
                    {
                        "dataset": dataset,
                        "sequence": sequence,
                        "task_model": task_model,
                        "task_metric": task_metric,
                        "method": method,
                        "qp": str(qp),
                        "bitrate": "",
                        "metric": "",
                        "decode_time_ms": "",
                        "codec": args.codec,
                        "codec_config": args.codec_config,
                        "bitstream_bits": "",
                        "frame_count": "",
                        "duration_seconds": "",
                        "status": "pending",
                        "notes": "",
                    }
                )
    write_rows(args.output, rows)
    print(f"Created {args.output} with {len(rows)} pending operating points.")


def _positive(name: str, value: float | int | None) -> None:
    if value is not None and (not math.isfinite(float(value)) or value <= 0):
        raise ValueError(f"{name} must be finite and greater than zero.")


def set_measurement(args: argparse.Namespace) -> None:
    _positive("bitrate", args.bitrate)
    _positive("bitstream_bits", args.bitstream_bits)
    _positive("frame_count", args.frame_count)
    _positive("duration_seconds", args.duration_seconds)
    if not math.isfinite(args.metric):
        raise ValueError("metric must be finite.")
    if args.decode_time_ms is not None and (
        not math.isfinite(args.decode_time_ms) or args.decode_time_ms < 0
    ):
        raise ValueError("decode-time-ms must be finite and non-negative.")
    if args.bitrate is None:
        if args.bitstream_bits is None:
            raise ValueError(
                "Provide --bitrate, or provide --bitstream-bits with "
                "--duration-seconds for video."
            )
        if args.duration_seconds is None:
            raise ValueError(
                "--duration-seconds is required to derive video bitrate."
            )
        bitrate = args.bitstream_bits / args.duration_seconds
    else:
        bitrate = args.bitrate

    rows = read_rows(args.input)
    matches = [
        row
        for row in rows
        if row["dataset"] == args.dataset
        and row["task_model"] == args.task_model
        and row["method"] == args.method
        and int(row["qp"]) == args.qp
        and (args.sequence is None or row["sequence"] == args.sequence)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one matching row, found {len(matches)}. "
            "Add --sequence when the sheet contains multiple sequences."
        )
    row = matches[0]
    row["bitrate"] = f"{bitrate:.12g}"
    row["metric"] = f"{args.metric:.12g}"
    if args.decode_time_ms is not None:
        row["decode_time_ms"] = f"{args.decode_time_ms:.12g}"
    if args.bitstream_bits is not None:
        row["bitstream_bits"] = str(args.bitstream_bits)
    if args.frame_count is not None:
        row["frame_count"] = str(args.frame_count)
    if args.duration_seconds is not None:
        row["duration_seconds"] = f"{args.duration_seconds:.12g}"
    if args.notes is not None:
        row["notes"] = args.notes
    row["status"] = "measured"
    write_rows(args.input, rows)
    print(
        f"Updated {args.dataset}/{row['sequence']}/{args.task_model}/"
        f"{args.method}/QP{args.qp}."
    )


def validate_sheet(
    path: Path,
    *,
    allow_missing_decode_time: bool,
) -> None:
    rows = read_rows(path)
    errors: list[str] = []
    keys: set[tuple[str, ...]] = set()
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for line_number, row in enumerate(rows, start=2):
        key = (
            row["dataset"],
            row["sequence"],
            row["task_model"],
            row["method"],
            row["qp"],
        )
        if key in keys:
            errors.append(f"line {line_number}: duplicate operating point")
        keys.add(key)
        group = (
            row["dataset"],
            row["sequence"],
            row["task_model"],
            row["method"],
        )
        groups.setdefault(group, []).append(row)
        for field in ("bitrate", "metric"):
            if not row[field].strip():
                errors.append(f"line {line_number}: missing {field}")
        if row["bitrate"].strip():
            try:
                if not math.isfinite(float(row["bitrate"])) or float(row["bitrate"]) <= 0:
                    errors.append(f"line {line_number}: bitrate must be finite and positive")
            except ValueError:
                errors.append(f"line {line_number}: invalid bitrate")
        if row["metric"].strip():
            try:
                metric = float(row["metric"])
                if not math.isfinite(metric):
                    errors.append(f"line {line_number}: metric must be finite")
                if "map" in row["task_metric"].lower() and not 0.0 <= metric <= 1.0:
                    errors.append(f"line {line_number}: mAP must use the [0,1] scale")
            except ValueError:
                errors.append(f"line {line_number}: invalid metric")
        if not allow_missing_decode_time and not row["decode_time_ms"].strip():
            errors.append(f"line {line_number}: missing decode_time_ms")
        if row["status"] != "measured":
            errors.append(f"line {line_number}: status is {row['status']!r}")

    for group, group_rows in groups.items():
        try:
            validate_qp_list(int(row["qp"]) for row in group_rows)
        except ValueError as error:
            errors.append(f"{'/'.join(group)}: {error}")

    experiment_groups: dict[tuple[str, str, str], dict[str, set[int]]] = {}
    for row in rows:
        experiment = (row["dataset"], row["sequence"], row["task_model"])
        experiment_groups.setdefault(experiment, {}).setdefault(row["method"], set()).add(int(row["qp"]))
    for experiment, methods in experiment_groups.items():
        if set(methods) != {"anchor", "test"}:
            errors.append(f"{'/'.join(experiment)}: exactly anchor and test methods are required")
        elif methods["anchor"] != methods["test"]:
            errors.append(f"{'/'.join(experiment)}: anchor/test QP sets differ")

    if errors:
        preview = "\n".join(f"- {error}" for error in errors[:30])
        remaining = len(errors) - min(len(errors), 30)
        suffix = f"\n... and {remaining} more" if remaining else ""
        raise ValueError(
            f"Measurement sheet is not ready ({len(errors)} errors):\n"
            f"{preview}{suffix}"
        )
    print(f"PASS: {path} contains {len(rows)} complete operating points.")


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "init":
        init_sheet(args)
    elif args.command == "set":
        set_measurement(args)
    else:
        validate_sheet(
            args.input,
            allow_missing_decode_time=args.allow_missing_decode_time,
        )


if __name__ == "__main__":
    main()
