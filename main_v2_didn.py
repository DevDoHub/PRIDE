"""
V2_DIDN: Domain-Identity Disentangled Normalization for DG-ReID

核心创新:
  IN无差别剥离所有通道统计量（含身份信息），DIDN通过输入依赖的门控选择性恢复
  身份相关统计量，并用对抗域损失（GRL）确保恢复的部分不含域信息。

公式:
  x_out = IN(x) * (gamma + g_sigma * sigma) + (beta + g_mu * mu)
  g = gate_net([mu, sigma]) ∈ [0,1]^{2C}
  L_adv = CE(domain_cls(GRL(s * g)), domain_label)

特例: g→0 = IN, g→1 = identity (BN/IN是DIDN的极端情况)

vs 现有工作:
  - IN: 无条件剥离所有统计量
  - IBN-Net: 硬切半通道, 无学习
  - MixStyle: 随机混合, 仅训练时
  - SNR: 不区分域/身份风格
  - DIDN: 学习门控 + 对抗驱动 → 选择性保留身份统计量

预期: mAP > 67.3% (DCH+IN baseline)
"""
import os
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

command = [
    "python3", "tools/train.py",
    "--config_file", "configs/multi_domain_didn.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17full_cuhksysu_cuhk03full_market1501')",
    "OUTPUT_DIR", f"./logs/v2_didn-full-{current_time}/",
]
subprocess.run(command)
