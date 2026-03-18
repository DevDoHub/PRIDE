import os
import subprocess
from datetime import datetime, timezone, timedelta
# 中国当前时间
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

base_cmd = [
    "python3", "tools/test.py",
    "--config_file", "configs/meta_multi_expert.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "TEST.WEIGHT", "('/root/reid-strong-baseline/meta_multi_expert-20260307-1642/resnet50_model_110.pth')",
]


# --- Baseline: TT-AFC pipeline, both steps OFF ---
print("\n" + "="*60)
print("Ablation 0: Baseline (both OFF)")
print("="*60)
subprocess.run(base_cmd + [
    "TEST.TT_AFC_ENABLED", "True",
    "TEST.TT_AFC_BN_CALIBRATION", "True",
    "TEST.TT_AFC_NEIGHBOR_REFINE", "False",
    "OUTPUT_DIR", f"./logs/meta_multi_expert-ttt-{current_time}/",
    "TEST.TT_AFC_QE_ALPHA", "0.8",
    "TEST.TT_AFC_TOP_K", "7",
    'TEST.TT_AFC_BETA', "45.2",
])

# print("\n" + "="*60)
# print("不开启TT-AFC，直接测试")
# print("="*60)
# subprocess.run(base_cmd + [
#     "TEST.TT_AFC_ENABLED", "False",
#     "TEST.TT_AFC_BN_CALIBRATION", "False",
#     "TEST.TT_AFC_NEIGHBOR_REFINE", "False",
#     "OUTPUT_DIR", f"./logs/meta_multi_expert-fff-{current_time}/",
# ])


# # --- Baseline: TT-AFC pipeline, both steps OFF ---
# print("\n" + "="*60)
# print("Ablation 0: Baseline (both OFF)")
# print("="*60)
# subprocess.run(base_cmd + [
#     "TEST.TT_AFC_ENABLED", "True",
#     "TEST.TT_AFC_BN_CALIBRATION", "False",
#     "TEST.TT_AFC_NEIGHBOR_REFINE", "False",
#     "OUTPUT_DIR", f"./logs/meta_multi_expert-tff-{current_time}/",
# ])

# # --- Query Expansion ONLY (sweep alpha) ---
# for alpha in [0.2, 0.3, 0.5, 0.7]:
#     print("\n" + "="*60)
#     print(f"QE only: alpha={alpha}, top_k=10")
#     print("="*60)
#     subprocess.run(base_cmd + [
#         "TEST.TT_AFC_ENABLED", "True",
#         "TEST.TT_AFC_BN_CALIBRATION", "False",
#         "TEST.TT_AFC_NEIGHBOR_REFINE", "True",
#         "TEST.TT_AFC_QE_ALPHA", str(alpha),
#         "TEST.TT_AFC_TOP_K", "10",
#         "OUTPUT_DIR", f"./logs/meta_multi_expert-tft-{alpha}-10-{current_time}/",
#     ])

# # --- QE with different top_k ---
# for k in [3, 5, 10, 20]:
#     print("\n" + "="*60)
#     print(f"QE only: alpha=0.3, top_k={k}")
#     print("="*60)
#     subprocess.run(base_cmd + [
#         "TEST.TT_AFC_ENABLED", "True",
#         "TEST.TT_AFC_BN_CALIBRATION", "False",
#         "TEST.TT_AFC_NEIGHBOR_REFINE", "True",
#         "TEST.TT_AFC_QE_ALPHA", "0.3",
#         "TEST.TT_AFC_TOP_K", str(k),
#         "OUTPUT_DIR", f"./logs/meta_multi_expert-tft-0.3-{k}-{current_time}/",
#     ])
