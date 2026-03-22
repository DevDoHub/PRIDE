#!/usr/bin/env python3
"""V3: DomainRoutedBN + MixStyle + Domain-Conditioned Heads"""
import os, sys, datetime

timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
output_dir = f"./logs/v3-{timestamp}/"

cmd = (
    f"python3 tools/train.py"
    f" --config_file configs/multi_domain_v3.yml"
    f" MODEL.DEVICE_ID \"('0')\""
    f" MODEL.PRETRAIN_CHOICE imagenet"
    f" MODEL.PRETRAIN_PATH /root/reid-strong-baseline/resnet50-19c8e357.pth"
    f" DATASETS.NAMES \"('msmt17_cuhksysu_cuhk03_market1501')\""
    f" OUTPUT_DIR {output_dir}"
)

print(f"[V3] Output: {output_dir}")
print(f"[V3] Command: {cmd}")
os.system(cmd)