"""Populate the official-style XLSM template without replacing its layout/VBA."""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
from pathlib import Path

from openpyxl import load_workbook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.template, args.output)
    workbook = load_workbook(args.output, keep_vba=True, data_only=False)
    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"

    sheet = workbook["Object_Detection"]
    sheet["D1"] = "Reference: VVenC 1.14.0 PoC anchor"
    sheet["M1"] = "Test: VVenC 1.14.0 + TET Q75"
    points = payload["points"]
    decode_ratios = []
    for row, qp in enumerate(payload["qps"], 3):
        anchor = next(p for p in points if p["qp"] == qp and p["method"] == "anchor")
        test = next(p for p in points if p["qp"] == qp and p["method"] == "test")
        anchor_dec_h = anchor["decode_time_hours"]
        test_dec_h = test["decode_time_ms"] * anchor["frame_count"] / 3_600_000.0
        decode_ratio = test_dec_h / anchor_dec_h
        decode_ratios.append(decode_ratio)
        values = {
            "A": 1 if row == 3 else None,
            "B": "BasketballPass PoC proxy" if row == 3 else None,
            "C": qp,
            "D": anchor["bpp"], "E": 100 * anchor["metric"],
            "F": anchor["y_psnr_db"], "G": anchor["u_psnr_db"],
            "H": anchor["v_psnr_db"], "I": "--",
            "J": anchor["encode_time_hours"], "K": anchor_dec_h,
            "M": test["bpp"], "N": 100 * test["metric"],
            "O": "--", "P": "--", "Q": "--", "R": "--",
            "S": anchor["encode_time_hours"], "T": test_dec_h,
            "U": 1.0, "V": decode_ratio,
            "X": "N/A", "Y": "--", "Z": "N/A", "AA": "N/A",
            "AB": "N/A", "AC": "N/A",
        }
        for column, value in values.items():
            sheet[f"{column}{row}"] = value

    # Mark every unmeasured object-detection block as intentionally unused.
    for row in range(9, 75):
        for column in range(13, 30):
            sheet.cell(row, column).value = None
    sheet["B75"] = "100% scale — BasketballPass PoC proxy"
    for cell in ("X75", "Y75", "Z75", "AA75", "AB75", "AC75"):
        sheet[cell] = "N/A"
    sheet["U75"] = 1.0
    sheet["V75"] = geometric_mean(decode_ratios)
    for row in range(76, 88):
        for column in range(19, 30):
            sheet.cell(row, column).value = "N/A"

    summary = workbook["Summary"]
    summary["N3"] = "PoC reference"
    summary["N4"] = "VVenC + TET Q75"
    summary["N6"] = platform.processor() or platform.machine()
    summary["N7"] = "CPU evaluation"
    summary["N8"] = "N/A"
    summary["B4"] = "100% Scale — BasketballPass PoC proxy"
    summary["C4"] = "N/A"
    summary["D4"] = "--"
    for cell in ("E4", "F4", "G4", "H4"):
        summary[cell] = "N/A"
    summary["I4"] = 1.0
    summary["J4"] = geometric_mean(decode_ratios)
    for row in list(range(5, 13)) + list(range(17, 24)) + list(range(28, 35)):
        for column in range(3, 11):
            summary.cell(row, column).value = "N/A"
    summary["B13"] = (
        "BD-rate unavailable: non-monotonic rate–mAP curve; pseudo-label proxy, "
        "10 task frames, not an official MPEG-VCM benchmark."
    )

    workbook.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
