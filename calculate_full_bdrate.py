import numpy as np

def bjontegaard_delta_rate(R1, PSNR1, R2, PSNR2):
    """Tính BD-Rate chuẩn xác bằng nội suy đa thức bậc 3"""
    lR1, lR2 = np.log(R1), np.log(R2)
    
    p1 = np.polyfit(PSNR1, lR1, 3)
    p2 = np.polyfit(PSNR2, lR2, 3)
    
    min_int = max(min(PSNR1), min(PSNR2))
    max_int = min(max(PSNR1), max(PSNR2))
    
    if min_int > max_int: 
        return None
        
    p_int1, p_int2 = np.polyint(p1), np.polyint(p2)
    int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
    int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    
    avg_exp_diff = (int2 - int1) / (max_int - min_int)
    return (np.exp(avg_exp_diff) - 1) * 100

# ==========================================
# 1. DỮ LIỆU ĐẦU VÀO (MOCK DATA HOẶC REAL DATA)
# Bạn hãy thay thế bằng số liệu thực tế khi chạy thật
# ==========================================

# Dữ liệu Anchor (Ví dụ: JPEG/HEVC)
anchor_bitrates = [1.5, 1.1, 0.8, 0.5]
anchor_map      = [0.2126, 0.2010, 0.1850, 0.1500] # mAP @[0.5:0.95]
anchor_ap50     = [0.3510, 0.3400, 0.3200, 0.2800] # mAP @0.50
anchor_ap75     = [0.2250, 0.2100, 0.1900, 0.1550] # mAP @0.75

# Dữ liệu VVC (Nén bằng VVC)
vvc_bitrates    = [0.9, 0.6, 0.4, 0.25]
vvc_map         = [0.2120, 0.2005, 0.1840, 0.1480]
vvc_ap50        = [0.3500, 0.3390, 0.3180, 0.2750]
vvc_ap75        = [0.2240, 0.2090, 0.1880, 0.1520]

# ==========================================
# 2. TÍNH TOÁN BD-RATE CHO TỪNG CHỈ SỐ
# ==========================================
bd_rate_map = bjontegaard_delta_rate(anchor_bitrates, anchor_map, vvc_bitrates, vvc_map)
bd_rate_ap50 = bjontegaard_delta_rate(anchor_bitrates, anchor_ap50, vvc_bitrates, vvc_ap50)
bd_rate_ap75 = bjontegaard_delta_rate(anchor_bitrates, anchor_ap75, vvc_bitrates, vvc_ap75)

# ==========================================
# 3. IN BÁO CÁO KẾT QUẢ
# ==========================================
print(f"\n{'='*55}")
print(f"{'BÁO CÁO BD-RATE TỔNG HỢP (mAP, AP50, AP75)':^55}")
print(f"{'='*55}")
print(f"{'Chỉ số':<15} | {'BD-Rate (%)':<15} | {'Đánh giá'}")
print(f"{'-'*55}")

metrics = [
    ("mAP (0.5:0.95)", bd_rate_map),
    ("AP50 (IoU=0.50)", bd_rate_ap50),
    ("AP75 (IoU=0.75)", bd_rate_ap75)
]

for name, bd in metrics:
    if bd is not None:
        eval_str = "Tiết kiệm dung lượng" if bd < 0 else "Tăng dung lượng"
        print(f"{name:<15} | {bd:<15.2f} | {eval_str}")
    else:
        print(f"{name:<15} | {'N/A (Lỗi giao cắt)':<15} | Không đủ dữ liệu")

print(f"{'='*55}\n")
