"""
V2_DCH+IN: DCH backbone layer4 加 InstanceNorm (BN后)

关键改动: 
  layer4的每个Bottleneck中，在BN后追加InstanceNorm (affine=True)
  BN → IN 的组合: BN负责batch统计+学习affine → IN在此基础上strip per-sample域风格
  
对标V1 META: META的agg branch layer4直接用InstanceNorm替换BN
  本方案更保守: 保留BN的梯度稳定作用，IN只做域风格剥离
  
预期: mAP从64.4% (DCH baseline) 提升至接近67.4% (META)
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
    "--config_file", "configs/multi_domain_dch_in.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17_market1501_cuhksysu_cuhk03')",
    "OUTPUT_DIR", f"./logs/v2_dch_in-{current_time}/",
]
subprocess.run(command)
