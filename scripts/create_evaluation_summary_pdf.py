"""Create a Vietnamese PDF report from the measured MPEG-VCM-style results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workbook-name", default="Revised3_Reporting_template_filled.xlsm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    pdfmetrics.registerFont(TTFont("ArialVN", FONT))
    pdfmetrics.registerFont(TTFont("ArialVNBold", FONT_BOLD))
    styles = getSampleStyleSheet()
    normal = ParagraphStyle("VN", parent=styles["BodyText"], fontName="ArialVN", fontSize=9.5, leading=14, spaceAfter=7)
    heading = ParagraphStyle("H", parent=styles["Heading2"], fontName="ArialVNBold", textColor=colors.HexColor("#164E78"), spaceBefore=8, spaceAfter=8)
    title = ParagraphStyle("T", parent=styles["Title"], fontName="ArialVNBold", fontSize=20, leading=25, textColor=colors.HexColor("#164E78"), alignment=TA_CENTER)
    small = ParagraphStyle("S", parent=normal, fontSize=7.5, leading=10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.output), pagesize=landscape(A4), leftMargin=1.3*cm, rightMargin=1.3*cm, topMargin=1.2*cm, bottomMargin=1.2*cm,
                            title="Tóm tắt đánh giá TET-VCM theo MPEG-VCM")
    story = [
        Paragraph("BÁO CÁO TÓM TẮT ĐÁNH GIÁ TET–VCM", title),
        Paragraph("Dựa trên Revised3 MPEG-VCM Reporting Template", ParagraphStyle("Sub", parent=normal, alignment=TA_CENTER, fontSize=11)),
        Spacer(1, 8),
        Paragraph("Kết luận điều hành", heading),
        Paragraph(
            "Pipeline đã mã hóa và giải mã thực bằng VVenC 1.14.0/VVdeC 3.2.0 tại sáu QP "
            "22, 27, 32, 37, 42 và 47; đo BPP, bbox mAP, AP50, AP75, Y/U/V-PSNR và thời gian. "
            "TET cải thiện proxy mAP tại cả sáu điểm. Tuy nhiên BD-rate theo mAP không hợp lệ vì "
            "đường anchor không đơn điệu: mAP tại QP37 cao hơn QP32 dù bitrate thấp hơn. Vì vậy báo "
            "cáo giữ BD-rate ở N/A và không dùng con số task-loss BD-rate cũ.", normal),
        Paragraph(
            "Đây là PoC proxy, không phải benchmark MPEG-VCM chính thức: chỉ có BasketballPass, "
            "10 frame đánh giá task và pseudo-label SSDLite. Workbook đầu ra giữ nguyên định dạng "
            f"và VBA của template, tên file: {args.workbook_name}.", normal),
        Paragraph("1. Pipeline đánh giá", heading),
    ]
    pipeline = [
        ["Bước", "Đầu vào / thao tác", "Đầu ra / kiểm tra"],
        ["1. Chuẩn hóa", "100 frame BasketballPass, letterbox 320×320, YUV420, 50 fps", "Chuỗi YUV đầu vào cố định"],
        ["2. Mã hóa", "VVenC 1.14.0, medium, QPA off, 2 threads, CRA, intra period 48", "Bitstream QP 22/27/32/37/42/47"],
        ["3. Giải mã", "VVdeC 3.2.0", "100 frame/QP và decoder-only time"],
        ["4. Task", "Frozen SSDLite320; anchor và reconstructed+TET Q75", "bbox mAP@[.50:.95], AP50, AP75"],
        ["5. Quality/rate", "Bitstream size và VVenC distortion summary", "BPP, Y/U/V/YUV-PSNR"],
        ["6. So sánh", "PCHIP trên ln(rate) trong miền mAP chung", "BD-rate hoặc N/A nếu curve không hợp lệ"],
    ]
    table = Table(pipeline, colWidths=[2.7*cm, 11.2*cm, 10.8*cm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0,0), (-1,-1), "ArialVN"), ("FONTNAME", (0,0), (-1,0), "ArialVNBold"),
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#164E78")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .4, colors.grey), ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("FONTSIZE", (0,0), (-1,-1), 8), ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#EAF3F8")),
    ]))
    story += [table, PageBreak(), Paragraph("2. Kết quả định lượng", heading)]

    data = [["QP", "BPP", "Anchor mAP", "TET mAP", "ΔmAP", "AP50 A/T", "AP75 A/T", "Y/U/V-PSNR (dB)", "DecR"]]
    ratios = []
    for qp in payload["qps"]:
        a = next(p for p in payload["points"] if p["qp"] == qp and p["method"] == "anchor")
        t = next(p for p in payload["points"] if p["qp"] == qp and p["method"] == "test")
        ratio = t["decode_time_ms"] / a["decode_time_ms"]
        ratios.append(ratio)
        data.append([
            qp, f"{a['bpp']:.6f}", f"{a['metric']:.6f}", f"{t['metric']:.6f}", f"{t['metric']-a['metric']:+.6f}",
            f"{a['map_50']:.4f}/{t['map_50']:.4f}", f"{a['map_75']:.4f}/{t['map_75']:.4f}",
            f"{a['y_psnr_db']:.2f}/{a['u_psnr_db']:.2f}/{a['v_psnr_db']:.2f}", f"{ratio:.3f}×",
        ])
    result_table = Table(data, colWidths=[1.2*cm,2.1*cm,2.3*cm,2.3*cm,2*cm,3.1*cm,3.1*cm,4.1*cm,1.6*cm])
    result_table.setStyle(TableStyle([
        ("FONTNAME", (0,0), (-1,-1), "ArialVN"), ("FONTNAME", (0,0), (-1,0), "ArialVNBold"),
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#164E78")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .4, colors.grey), ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("FONTSIZE", (0,0), (-1,-1), 7.8), ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#C6F5F7")),
    ]))
    story += [result_table, Spacer(1,10), Paragraph("3. Diễn giải so sánh", heading)]
    story += [
        Paragraph("• TET tăng proxy mAP ở 6/6 QP. Mức tăng lớn nhất xuất hiện tại QP27: +0.123180 mAP; nhỏ nhất tại QP47: +0.001630 mAP.", normal),
        Paragraph("• Chất lượng tín hiệu giảm đều theo QP như kỳ vọng: Y-PSNR từ 43.62 dB tại QP22 xuống 27.91 dB tại QP47; BPP giảm từ 0.183144 xuống 0.006291.", normal),
        Paragraph("• AP50 gần bão hòa tại QP22, trong khi AP75 thấp hơn đáng kể; điều này cho thấy định vị hộp ở IoU cao nhạy với nén hơn khả năng phát hiện thô.", normal),
        Paragraph("• DecR lớn hơn 1 vì test gồm VVdeC + TET. Runtime chỉ đo một lượt decoder/QP nên chưa đủ để tuyên bố độ phức tạp MPEG chính thức.", normal),
        Paragraph("• BD-rate mAP: N/A. Điểm QP32→QP37 vi phạm tính đơn điệu, nhiều khả năng do chỉ đánh giá 10 frame và dùng pseudo-label. Không được loại điểm tùy ý để tạo BD-rate.", normal),
        Paragraph("4. Điều kiện để có kết quả MPEG-VCM chính thức", heading),
        Paragraph(
            "Cần chạy đúng OpenImagesV6/FLIR/TVD/SFU-HW và annotation chính thức; task model/weights theo CTC; "
            "VTM-12 anchor hoặc anchor được CTC hiện hành chỉ định; toàn bộ tập test tại các scale được yêu cầu; "
            "test YUV đầy đủ để đo PSNR; nhiều lần lặp runtime có warm-up; sau đó mới tổng hợp BD-rate/BD-mAP và Pareto trong workbook.", normal),
        Paragraph("Kết luận báo cáo", heading),
        Paragraph(
            "Kết quả hiện tại chứng minh pipeline kỹ thuật hoạt động và TET cải thiện metric proxy trên đoạn thử. "
            "Nó chưa chứng minh bitrate saving theo MPEG-VCM. Kết luận khoa học phù hợp là: có tín hiệu cải thiện task, "
            "nhưng chưa đủ dữ liệu để xác nhận coding gain hoặc khả năng tổng quát hóa benchmark.", normal),
    ]
    doc.build(story)
    print(args.output)


if __name__ == "__main__":
    main()
