"""
V2: Domain-Residual Decomposition (DRD) — 项目入口

共享 ResNet-50 backbone + MixStyle
+ K domain adapter (stop-gradient) + domain expert heads
+ 1 agg head

训练: MSMT17 + CUHK-SYSU + CUHK03，测试: Market-1501 (zero-shot DG)

核心原理 (信息瓶颈):
    adapter 吸收域特定残差 r_k ← 梯度不回传到backbone
    backbone 收到的梯度自然是域不变的
    残差正则 ||r_k||² 迫使adapter保持最小化 → backbone最大化域不变信息

推理: 仅用 agg BNNeck → 2048-d (adapter与expert丢弃)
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
    "--config_file", "configs/multi_domain_dg.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "OUTPUT_DIR", f"./logs/v2_drd-{current_time}/",
]
subprocess.run(command)

# ============================================================
# 测试（取消注释后使用）
# ============================================================
# LOG_DIR = "./logs/v2_dsh-XXXXXXXX-XXXX"
# cmd = [
#     "python3", "tools/test.py",
#     "--config_file", "configs/multi_domain_dg.yml",
#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('market1501')",
#     "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
#     "MODEL.PRETRAIN_CHOICE", "('self')",
#     "TEST.WEIGHT", f"('{LOG_DIR}/resnet50_v2_model_120.pth')",
# ]
# subprocess.run(cmd)
