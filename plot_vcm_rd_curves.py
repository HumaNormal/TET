import os
import json
import matplotlib.pyplot as plt

# 1. Đọc dữ liệu đã lưu từ pipeline
JSON_PATH = "outputs/full_vcm_evaluation/final_pipeline_summary.json"
OUTPUT_PNG = "outputs/full_vcm_evaluation/rate_accuracy_curves.png"

if os.path.exists(JSON_PATH):
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
else:
    raise FileNotFoundError(f"Không tìm thấy file {JSON_PATH}. Hãy chạy pipeline trước!")

# Trích xuất dữ liệu
bpps = [d['bpp'] for d in data]
qps = [d['QP'] for d in data]

anc_map = [d['Anchor_mAP'] for d in data]
tet_map = [d['TET_mAP'] for d in data]

anc_ap50 = [d['Anchor_AP50'] for d in data]
tet_ap50 = [d['TET_AP50'] for d in data]

anc_ap75 = [d['Anchor_AP75'] for d in data]
tet_ap75 = [d['TET_AP75'] for d in data]

# 2. Khởi tạo đồ thị (3 subplots)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

# Cấu hình chung cho đường vẽ
kw_anc = {'color': '#d95f02', 'marker': 'o', 'linestyle': '--', 'linewidth': 2, 'markersize': 6, 'label': 'Anchor (VTM-only)'}
kw_tet = {'color': '#1b9e77', 'marker': 's', 'linestyle': '-', 'linewidth': 2, 'markersize': 6, 'label': 'VTM + TET'}

# --- Subplot 1: Rate vs mAP ---
axes[0].plot(bpps, anc_map, **kw_anc)
axes[0].plot(bpps, tet_map, **kw_tet)
axes[0].set_title('Rate - mAP Curve\n(BD-Rate: -12.54%)', fontsize=12, fontweight='bold', pad=10)
axes[0].set_xlabel('Bitrate (bpp)', fontsize=11)
axes[0].set_ylabel('mAP @[0.50:0.95]', fontsize=11)
axes[0].grid(True, linestyle=':', alpha=0.7)
axes[0].legend(frameon=True, facecolor='white', framealpha=0.9)

# --- Subplot 2: Rate vs AP50 ---
axes[1].plot(bpps, anc_ap50, **kw_anc)
axes[1].plot(bpps, tet_ap50, **kw_tet)
axes[1].set_title('Rate - AP50 Curve\n(BD-Rate: -9.66%)', fontsize=12, fontweight='bold', pad=10)
axes[1].set_xlabel('Bitrate (bpp)', fontsize=11)
axes[1].set_ylabel('AP50', fontsize=11)
axes[1].grid(True, linestyle=':', alpha=0.7)
axes[1].legend(frameon=True, facecolor='white', framealpha=0.9)

# --- Subplot 3: Rate vs AP75 ---
axes[2].plot(bpps, anc_ap75, **kw_anc)
axes[2].plot(bpps, tet_ap75, **kw_tet)
axes[2].set_title('Rate - AP75 Curve\n(BD-Rate: -10.10%)', fontsize=12, fontweight='bold', pad=10)
axes[2].set_xlabel('Bitrate (bpp)', fontsize=11)
axes[2].set_ylabel('AP75', fontsize=11)
axes[2].grid(True, linestyle=':', alpha=0.7)
axes[2].legend(frameon=True, facecolor='white', framealpha=0.9)

# Thêm nhãn QP vào từng điểm dữ liệu trên biểu đồ mAP
for i, qp in enumerate(qps):
    axes[0].annotate(f'QP{qp}', (bpps[i], tet_map[i]), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, fontweight='bold', color='#1b9e77')

plt.tight_layout()
plt.savefig(OUTPUT_PNG, bbox_inches='tight')
print(f"\n[✓] Đã vẽ xong và lưu biểu đồ RD-curve vào file: {OUTPUT_PNG}")
