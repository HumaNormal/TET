import csv

# Dữ liệu chính xác được trích xuất từ bảng yêu cầu
results = [
    {"QP": 22, "kbit_s": 937.696, "L_A": 1.62763, "L_T": 1.60419, "Decode_ms": 4.20, "TET_ms": 4.33},
    {"QP": 27, "kbit_s": 456.876, "L_A": 1.75634, "L_T": 1.73668, "Decode_ms": 4.10, "TET_ms": 2.59},
    {"QP": 32, "kbit_s": 225.156, "L_A": 2.25377, "L_T": 2.20435, "Decode_ms": 4.00, "TET_ms": 2.33},
    {"QP": 37, "kbit_s": 116.824, "L_A": 2.46207, "L_T": 2.42129, "Decode_ms": 3.10, "TET_ms": 1.19},
]

print(f"{'QP':<4} | {'kbit/s':<9} | {'L_A':<7} | {'L_T':<7} | {'Δ L':<7} | {'Decode ms':<9} | {'TET ms':<7} | {'Tổng test ms':<12}")
print("-" * 83)

csv_data = []
for row in results:
    # Tự động tính toán các cột Delta và Tổng thời gian
    delta_l = row["L_A"] - row["L_T"]
    total_ms = row["Decode_ms"] + row["TET_ms"]
    
    # In ra Terminal
    print(f"{row['QP']:<4} | {row['kbit_s']:<9.3f} | {row['L_A']:<7.5f} | {row['L_T']:<7.5f} | {delta_l:<7.5f} | {row['Decode_ms']:<9.2f} | {row['TET_ms']:<7.2f} | {total_ms:<12.2f}")
    
    # Chuẩn bị dữ liệu ghi ra file CSV
    csv_data.append({
        "QP": row["QP"],
        "kbit/s": row["kbit_s"],
        "L_A": row["L_A"],
        "L_T": row["L_T"],
        "Delta_L": round(delta_l, 5),
        "Decode_ms": row["Decode_ms"],
        "TET_ms": row["TET_ms"],
        "Tong_test_ms": round(total_ms, 2)
    })

# Xuất ra file CSV
csv_file = "vvc_tet_loss_summary.csv"
with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=csv_data[0].keys())
    writer.writeheader()
    writer.writerows(csv_data)

print(f"\n[Thành công] Đã xuất bảng dữ liệu ra file: {csv_file}")
