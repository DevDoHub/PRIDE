"""
验证实验3: 三头同域 (Three Heads Same Domain)
==============================================

目的: 区分 "多头结构正则化" vs "域多样性带来的梯度差异"

设置:
  - 3个Expert全部在MSMT17数据上训练
  - MSMT17数据复制3份, 假装是3个不同域 (domain 0/1/2)
  - 多头结构完全保留 (3 Expert + Agg + EMD + momentum清除 等全部保留)
  - 唯一区别: 数据来自同一个真实分布

对照:
  - Exp-1: 正常多域 (MS+CS+C3) → 68.4%
  - Exp-3: 同域三头 (MS+MS+MS) → ???

判读:
  - Exp-3 ≈ Exp-1 → 多头正则化是核心, 域多样性不重要
  - Exp-3 << Exp-1 → 域多样性是核心
"""

import os
import sys
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print(f"=" * 70)
print(f"验证实验3: Three Heads Same Domain (MSMT17 x3)")
print(f"时间: {current_time}")
print(f"=" * 70)

# 使用标准训练入口
command = [
    "python3", "tools/train.py",
    "--config_file", "configs/verify_three_head_same_domain.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('single_domain_three_head')",
    "OUTPUT_DIR", f"./logs/verify_three_head_same_domain-{current_time}/",
]

subprocess.run(command)
