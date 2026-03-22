"""
V2_DCH+: Domain-Conditioned Head + Circle Loss + Metric Dropout + Cross-domain Mining

基于V2_DCH，三重改进解决triplet loss坍塌问题:
  P0: Circle Loss 替代 TripletLoss — 自适应权重，永不坍塌
  P1: Metric Dropout — 对度量学习特征施加dropout，打破已满足的配对
  P2: Cross-domain Circle Loss — 仅挖掘跨域负样本对，强制域对齐

模型: 与V2_DCH完全相同 (ResNet-50 + MixStyle + 1 agg + K expert heads)
推理: 与V2_DCH完全相同 (标准 ResNet-50 + BNNeck → 2048-d)
"""
import os
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ============================================================
# 训练: MSMT17 + CUHK-SYSU + CUHK03 → Market-1501
# ============================================================
command = [
    "python3", "tools/train.py",
    "--config_file", "configs/multi_domain_dch_plus.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "OUTPUT_DIR", f"./logs/v2_dch_plus-{current_time}/",
]
subprocess.run(command)

# ============================================================
# 测试（取消注释后使用）
# ============================================================
# LOG_DIR = "./logs/v2_dch_plus-XXXXXXXX-XXXX"
# cmd = [
#     "python3", "tools/test.py",
#     "--config_file", "configs/multi_domain_dch_plus.yml",
#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('market1501')",
#     "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
#     "MODEL.PRETRAIN_CHOICE", "('self')",
#     "TEST.WEIGHT", f"('{LOG_DIR}/resnet50_v2_model_120.pth')",
# ]
# subprocess.run(cmd)
