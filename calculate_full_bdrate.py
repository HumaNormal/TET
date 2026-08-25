import numpy as np

def bjontegaard_delta_rate(R1, PSNR1, R2, PSNR2):
    """Tính BD-Rate chuẩn xác bằng nội suy đa thức bậc 3"""
    # Chuyển list sang numpy array để tránh lỗi khi thực hiện phép toán
    R1, PSNR1 = np.array(R1), np.array(PSNR1)
    R2, PSNR2 = np.array(R2), np.array(PSNR2)
    
    lR1, lR2 = np.log(R1), np.log(R2)
    
    # Fit đa thức (Polynominal curve fitting)
    p1 = np.polyfit(PSNR1, lR1, 3)
    p2 = np.polyfit(PSNR2, lR2, 3)
    
    # Tìm vùng giao nhau hợp lệ của mAP
    min_int = max(min(PSNR1), min(PSNR2))
    max_int = min(max(PSNR1), max(PSNR2))
    
    if min_int > max_int: 
        return None
        
    # Tích phân
    p_int1, p_int2 = np.polyint(p1), np.polyint(p2)
    int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
    int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    
    # Tính chênh lệch
    avg_exp_diff = (int2 - int1) / (max_int - min_int)
    return (np.exp(avg_exp_diff) - 1) * 100


def evaluate_vcm_performance(anchor_bitrates, anchor_maps, test_bitrates, test_maps, test_name="VVC", anchor_name="Anchor"):
    """
    Hàm đánh giá và in kết quả VCM.
    Cho phép truyền tham số động thay vì hardcode.
    """
    print(f"\nĐang tính toán BjøntegaardĐể loại bỏ việc hardcode (gắn cứng) dữ liệu và làm cho mã nguồn linh hoạt hơn, chúng ta nên tách phần dữ liệu đầu vào ra khỏi logic tính toán. Đối với các bài toán đánh giá Video Coding for Machines (VCM), dữ liệu thường được xuất ra từ các file log hoặc file CSV sau khi chạy thực nghiệm.

Dưới đây là phiên bản đã được cấu trúc lại. Mã nguồn mới cho phép bạn truyền dữ liệu trực tiếp vào thông qua hàm, hoặc đọc từ một cấu trúc dữ liệu bên ngoài (như JSON, CSV) để bạn có thể dễ dàng chạy vòng lặp đánh giá nhiều model hoặc nhiều mức QP (Quantization Parameter) khác nhau.

### Mã nguồn đã được tối ưu hóa

```python
import numpy as np
import json # Thêm thư viện để đọc dữ liệu ngoại

def bjontegaard_delta_rate(R1, mAP1, R2, mAP2):
    """Tính BD-Rate chuẩn xác bằng nội suy đa thức bậc 3 cho VCM (Dùng mAP thay cho PSNR)"""
    # Xử lý trường hợp mảng trống hoặc không cùng kích thước
    if len(R1) < 4 or len(R2) < 4:
        raise ValueError("BD-Rate yêu cầu ít nhất 4 điểm dữ liệu cho mỗi đường cong.")
        
    lR1, lR2 = np.log(R1), np.log(R2)
    
    # Fit đa thức (Polynominal curve fitting) bậc 3
    p1 = np.polyfit(mAP1, lR1, 3)
    p2 = np.polyfit(mAP2, lR2, 3)
    
    # Tìm vùng giao nhau hợp lệ của mAP
    min_int = max(min(mAP1), min(mAP2))
    max_int = min(max(mAP1), max(mAP2))
    
    if min_int > max_int: 
        print("Cảnh báo: Không có vùng mAP giao nhau giữa Anchor và Test.")
        return None
        
    # Tích phân
    p_int1, p_int2 = np.polyint(p1), np.polyint(p2)
    int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
    int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    
    # Tính chênh lệch
    avg_exp_diff = (int2 - int1) / (max_int - min_int)
    return (np.exp(avg_exp_diff) - 1) * 100

def evaluate_vcm_performance(anchor_data, test_data, test_name="VVC"):
    """
    Hàm đánh giá linh hoạt, nhận đầu vào là dictionary chứa bitrates và maps.
    """
    anchor_bitrates = anchor_data['bitrates']
    anchor_maps = anchor_data['maps']
    
    test_bitrates = test_data['bitrates']
    test_maps = test_data['maps']

    print(f"\nĐang tính toán Bjøntegaard Delta Rate cho {test_name}...")
    bd_rate = bjontegaard_delta_rate(anchor_bitrates, anchor_maps, test_bitrates, test_maps)

    print("="*60)
    print(f"KẾT QUẢ ĐÁNH GIÁ VCM (Video Coding for Machines)")
    print("="*60)
    print(f"- Anchor max mAP : {max(anchor_maps):.4f}")
    print(f"- {test_name} max mAP    : {max(test_maps):.4f}")
    
    if bd_rate is not None:
        print(f"- Chỉ số BD-Rate : {bd_rate:.2f} %")
        print("-" * 60)
        if bd_rate < 0:
            print(f"👉 KẾT LUẬN: {test_name} TIẾT KIỆM được {-bd_rate:.2f}% bitrate")
            print(f"   so với Anchor ở cùng một mức độ chính xác mAP.")
        else:
            print(f"👉 KẾT LUẬN: {test_name} TỐN THÊM {bd_rate:.2f}% bitrate")
            print(f"   so với Anchor ở cùng một mức độ chính xác mAP.")
    else:
        print("👉 KẾT LUẬN: Không thể tính BD-Rate do đường cong mAP không giao nhau.")
    print("="*60)

# ==========================================
# CÁCH SỬ DỤNG VỚI DỮ LIỆU ĐỘNG
# ==========================================
if __name__ == "__main__":
    
    # Cách 1: Nạp dữ liệu từ các biến (thường được parse từ file log thực nghiệm)
    my_anchor_results = {
        "bitrates": [1.5, 1.1, 0.8, 0.5],
        "maps": [0.2126, 0.2010, 0.1850, 0.1500]
    }
    
    my_vvc_results = {
        "bitrates": [0.9, 0.6, 0.4, 0.25],
        "maps": [0.2120, 0.2005, 0.1840, 0.1480]
    }
    
    # Chạy đánh giá
    evaluate_vcm_performance(my_anchor_results, my_vvc_results, test_name="VVC_Proposed")

    # ------------------------------------------
    # Cách 2: (Gợi ý) Nếu bạn có file JSON lưu kết quả, bạn có thể nạp như sau:
    # ------------------------------------------
    """
    with open('experiment_results.json', 'r') as f:
        results = json.load(f)
        
    evaluate_vcm_performance(
        anchor_data=results['jpeg_anchor'], 
        test_data=results['my_new_model'],
        test_name=results['my_new_model']['name']
    )
    """