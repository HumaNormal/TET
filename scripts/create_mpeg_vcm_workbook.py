"""Generate a formatted MPEG-VCM-style evaluation workbook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


CYAN = "C6F5F7"
GREEN = "D9EAD3"
NAVY = "17365D"
ORANGE = "FCE5CD"
GRAY = "E7E6E6"
THIN = Side(style="thin", color="404040")


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def style_header(cell, fill=NAVY) -> None:
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.font = Font(color="FFFFFF", bold=True)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def style_body(cell, fill=None) -> None:
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)
    cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
    cell.alignment = Alignment(horizontal="center", vertical="center")


def make_object_detection(ws, payload: dict) -> None:
    ws.title = "Object_Detection"
    ws.freeze_panes = "A3"
    ws.merge_cells("A1:C1")
    ws["A1"] = "Experiment"
    ws.merge_cells("D1:L1")
    ws["D1"] = "Reference: VVenC 1.14.0 (PoC anchor)"
    ws.merge_cells("M1:U1")
    ws["M1"] = "Test: VVenC + TET Q75"
    ws.merge_cells("V1:AA1")
    ws["V1"] = "Comparison"
    for cell in (ws["A1"], ws["D1"], ws["M1"], ws["V1"]):
        style_header(cell)

    headers = [
        "Scale", "Dataset", "QP", "BPP", "mAP@[.50:.95]", "mAP@.50", "mAP@.75",
        "Y PSNR", "U PSNR", "V PSNR", "Enc T [h]", "Dec T [h]",
        "BPP", "mAP@[.50:.95]", "mAP@.50", "mAP@.75", "Y PSNR", "U PSNR",
        "V PSNR", "Enc T [h]", "Dec T [h]", "EncR", "DecR", "BD-rate mAP",
        "Status", "Official",
    ]
    for col, name in enumerate(headers, 1):
        ws.cell(2, col, name)
        style_header(ws.cell(2, col))

    points = payload["points"]
    for offset, qp in enumerate(payload["qps"], 3):
        anchor = next(p for p in points if p["qp"] == qp and p["method"] == "anchor")
        test = next(p for p in points if p["qp"] == qp and p["method"] == "test")
        test_dec_h = test["decode_time_ms"] * anchor["frame_count"] / 3_600_000
        values = [
            "100%" if offset == 3 else "", anchor["dataset"], qp,
            anchor["bpp"], anchor["metric"], anchor["map_50"], anchor["map_75"],
            anchor["y_psnr_db"], anchor["u_psnr_db"], anchor["v_psnr_db"],
            anchor["encode_time_hours"], anchor["decode_time_hours"],
            test["bpp"], test["metric"], test["map_50"], test["map_75"],
            None, None, None, anchor["encode_time_hours"], test_dec_h,
            f'=IFERROR(T{offset}/K{offset},"N/A")',
            f'=IFERROR(U{offset}/L{offset},"N/A")',
            "N/A" if payload["bd_rate_percent"] is None else payload["bd_rate_percent"] / 100,
            payload["bd_rate_status"], "YES" if payload["official_benchmark_result"] else "NO",
        ]
        for col, value in enumerate(values, 1):
            cell = ws.cell(offset, col, value)
            style_body(cell, CYAN if 4 <= col <= 21 else None)
        for col in (4, 13):
            ws.cell(offset, col).number_format = "0.000000"
        for col in (5, 6, 7, 14, 15, 16):
            ws.cell(offset, col).number_format = "0.000000"
        for col in (8, 9, 10, 17, 18, 19):
            ws.cell(offset, col).number_format = "0.0000"
        for col in (11, 12, 20, 21):
            ws.cell(offset, col).number_format = "0.0000000"
        for col in (22, 23, 24):
            ws.cell(offset, col).number_format = "0.00%"

    last = 2 + len(payload["qps"])
    ws.merge_cells(start_row=last + 2, start_column=1, end_row=last + 2, end_column=26)
    warning = ws.cell(last + 2, 1)
    warning.value = (
        "VALIDATION: PoC proxy using pseudo-labels and 10 sampled task frames. "
        f"BD-rate={payload['bd_rate_status']}: {payload.get('bd_rate_error')}. "
        "Test PSNR is N/A because a complete post-TET YUV sequence was not produced."
    )
    warning.fill = PatternFill("solid", fgColor=ORANGE)
    warning.alignment = Alignment(wrap_text=True, vertical="center")
    warning.font = Font(bold=True, color="9C0006")
    ws.row_dimensions[last + 2].height = 45

    widths = {1: 10, 2: 20, 3: 8, 24: 14, 25: 28, 26: 10}
    for col in range(1, 27):
        ws.column_dimensions[get_column_letter(col)].width = widths.get(col, 13)
    ws.auto_filter.ref = f"A2:Z{last}"


def make_summary(ws, payload: dict) -> None:
    ws.title = "Summary"
    ws["A1"] = "MPEG-VCM Evaluation Summary"
    ws.merge_cells("A1:F1")
    style_header(ws["A1"])
    rows = [
        ("Status", "POC PROXY — NOT AN OFFICIAL MPEG BENCHMARK"),
        ("Codec", payload["codec"]),
        ("QP profile", ", ".join(map(str, payload["qps"]))),
        ("Task metric", payload["metric"]),
        ("Ground truth", payload["ground_truth"]),
        ("Encoded frames", payload["frame_count_encoded"]),
        ("Task frames/QP", payload["frames_evaluated_per_qp"]),
        ("BD-rate mAP", "N/A" if payload["bd_rate_percent"] is None else payload["bd_rate_percent"]),
        ("BD-rate status", payload["bd_rate_status"]),
        ("Validation error", payload.get("bd_rate_error")),
    ]
    for row, (name, value) in enumerate(rows, 3):
        ws.cell(row, 1, name)
        ws.cell(row, 2, value)
        style_body(ws.cell(row, 1), GRAY)
        style_body(ws.cell(row, 2), ORANGE if row in (3, 11, 12) else GREEN)
        ws.cell(row, 1).font = Font(bold=True)
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 92


def make_rd_curve(ws, payload: dict) -> None:
    ws.title = "R-D Curve"
    headers = ["QP", "Anchor BPP", "Anchor mAP", "Test BPP", "Test mAP"]
    for col, header in enumerate(headers, 1):
        ws.cell(1, col, header)
        style_header(ws.cell(1, col))
    for row, qp in enumerate(payload["qps"], 2):
        anchor = next(p for p in payload["points"] if p["qp"] == qp and p["method"] == "anchor")
        test = next(p for p in payload["points"] if p["qp"] == qp and p["method"] == "test")
        for col, value in enumerate((qp, anchor["bpp"], anchor["metric"], test["bpp"], test["metric"]), 1):
            ws.cell(row, col, value)
            style_body(ws.cell(row, col))
    chart = ScatterChart()
    chart.title = "Rate–mAP curve (PoC proxy)"
    chart.x_axis.title = "BPP"
    chart.y_axis.title = "mAP@[.50:.95]"
    last = 1 + len(payload["qps"])
    chart.series.append(Series(
        Reference(ws, min_col=3, min_row=2, max_row=last),
        Reference(ws, min_col=2, min_row=2, max_row=last),
        title="Anchor",
    ))
    chart.series.append(Series(
        Reference(ws, min_col=5, min_row=2, max_row=last),
        Reference(ws, min_col=4, min_row=2, max_row=last),
        title="VVC+TET",
    ))
    ws.add_chart(chart, "G2")
    for col in range(1, 6):
        ws.column_dimensions[get_column_letter(col)].width = 16


def make_metadata(ws, payload: dict) -> None:
    ws.title = "Metadata"
    ws.append(["Field", "Value"])
    for cell in ws[1]:
        style_header(cell)
    metadata = {
        "schema_version": payload["schema_version"], "codec": payload["codec"],
        "task_model": payload["task_model"], "metric": payload["metric"],
        "ground_truth": payload["ground_truth"],
        "official_benchmark_result": payload["official_benchmark_result"],
        "limitation": payload["limitation"],
    }
    for key, value in metadata.items():
        ws.append([key, str(value)])
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 110


def main() -> None:
    parsed = args()
    payload = json.loads(parsed.input.read_text(encoding="utf-8"))
    workbook = Workbook()
    make_summary(workbook.active, payload)
    make_object_detection(workbook.create_sheet(), payload)
    make_rd_curve(workbook.create_sheet(), payload)
    make_metadata(workbook.create_sheet(), payload)
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(parsed.output)
    load_workbook(parsed.output, data_only=False).close()
    print(parsed.output)


if __name__ == "__main__":
    main()
