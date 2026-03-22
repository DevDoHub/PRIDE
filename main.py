"""
Multi-Expert Domain-Invariant Re-ID — 项目入口

目标：用多专家方式学习域不变特征，在 MSMT17+CUHK-SYSU+CUHK03 上训练，Market-1501 上测试。
方法评价原则：必须在相同 backbone (ResNet-50) 下对比。

训练阶段：3 个域专家有意义（各自学域特定分布）
推理阶段：直接用 agg（域不变聚合特征）
"""
import os
import subprocess
from datetime import datetime, timezone, timedelta

# 中国当前时间
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ============================================================
# 训练: MSMT17 + CUHK-SYSU + CUHK03 → Market-1501
# ============================================================
command = [
    "python3", "tools/train.py",
    "--config_file", "configs/meta_multi_expert.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "OUTPUT_DIR", f"./logs/meta_multi_expert-{current_time}/",
]
subprocess.run(command)

# ============================================================
# 测试（取消注释后使用）
# ============================================================
# LOG_DIR = "./logs/meta_multi_expert-XXXXXXXX-XXXX"
# cmd = [
#     "python3", "tools/test.py",
#     "--config_file", "configs/meta_multi_expert.yml",
#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('market1501')",
#     "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
#     "MODEL.PRETRAIN_CHOICE", "('self')",
#     "TEST.WEIGHT", f"('{LOG_DIR}/resnet50_model_120.pth')",
# ]
# subprocess.run(cmd)

# cmd = [
#     "python3",
#     "tools/test.py",
#     "--config_file", "configs/softmax_triplet_with_center.yml",

#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('cuhk03')",
#     "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
#     "MODEL.PRETRAIN_CHOICE", "('self')",
#     "TEST.WEIGHT", "('/root/reid-strong-baseline/logs/meta_multi_expert-20260129-1557/resnet50_model_90.pth')",
# ]
# subprocess.run(cmd)
