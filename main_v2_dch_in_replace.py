"""
V2_DCH+IN_replace: DCH backbone layer4 纯IN替换BN (完全对齐META)

关键改动:
  layer4的每个Bottleneck中，BN全部替换为InstanceNorm2d(affine=True)
  包括downsample路径的BN也替换为IN
  与META的Bottleneck_agg_in完全一致

对比:
  - DCH baseline: layer4全BN → mAP=64.4%
  - DCH+IN (BN+IN post): BN后串联IN，downsample仍BN → 训练中
  - DCH+IN (replace): 纯IN替换，对齐META → 本实验
  - META: layer4纯IN → mAP=67.4%

预期: 如果META的优势确实来自layer4 IN，本实验应接近67.4%
训练时间: ~10h (同DCH baseline)
"""
import os
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

command = [
    "python3", "tools/train.py",
    "--config_file", "configs/multi_domain_dch_in_replace.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17_market1501_cuhksysu_cuhk03')",
    "OUTPUT_DIR", f"./logs/v2_dch_in_replace-{current_time}/",
]
subprocess.run(command)
