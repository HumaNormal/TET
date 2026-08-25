import numpy as np
import json
import argparse

def bjontegaard_delta_rate(R1, PSNR1, R2, PSNR2):
    R1, PSNR1 = np.array(R1), np.array(PSNR1)
    R2, PSNR2 = np.array(R2), np.array(PSNR2)
    
    if len(R1) < 4 or len(R2) < 4:
        return None
        
    lR1, lR2 = np.log(R1), np.log(R2)
    p1 = np.polyfit(PSNR1, lR1, 3)
    p2 = np.polyfit(PSNR2, lR2, 3)
    
    min_int = max(min(PSNR1), min(PSNR2))
    max_int = min(max(PSNR1), max(PSNR2))
    
    if min_int >= max_int: 
        return None
        
    p_int1, p_int2 = np.polyint(p1), np.polyint(p2)
    int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
    int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    
    avg_exp_diff = (int2 - int1) / (max_int - min_int)
    return (np.exp(avg_exp_diff) - 1) * 100

def main(result_file):
    try:
        with open(result_file, 'r') as f:
            data = json.load(f)
            
        anchor_bitrates = data['anchor']['bitrates']
        anchor_maps     = data['anchor']['map']
        tet_bitrates    = data['tet']['bitrates']
        tet_maps        = data['tet']['map']
        
    except Exception as e:
        print(f"Lỗi đọc dữ liệu: {e}")
        return

    print("\nĐang tính toán Bjøntegaard Delta Rate...")
    bd_rate = bjontegaard_delta_rate(anchor_bitrates, anchor_maps, tet_bitrates, tet_maps)

    print("="*50)
    print(f"KẾT QUẢ ĐÁNH GIÁ VCM (Video Coding for Machines)")
    print("="*50)
    print(f"- Anchor max mAP : {max(anchor_maps):.4f}")
    print(f"- TET max mAP    : {max(tet_maps):.4f}")
    
    if bd_rate is not None:
        print(f"- Chỉ số BD-Rate : {bd_rate:.2f} %")
        print("-" * 50)
        print(f"👉 KẾT LUẬN: Phương pháp TET {'tiết kiệm' if bd_rate < 0 else 'tốn thêm'} {abs(bd_rate):.2f}% dung lượng")
        print(f"   so với Anchor mà vẫn giữ nguyên độ chính xác mAP.")
    else:
        print(f"- Chỉ số BD-Rate : Không xác định (đường cong không giao nhau)")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/final_pipeline_summary.json", help="Đường dẫn đến file JSON")
    args = parser.parse_args()
    main(args.input)