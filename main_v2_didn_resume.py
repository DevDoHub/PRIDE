"""

Resume DIDN training from Ep100 checkpoint (1143 run).

Fixes applied:
1. AMP center_loss bug: optimizer_center.step() now guarded by scaler inf detection
2. Backbone freeze skipped on resume (start_epoch > 0)
3. Checkpoint loading handles full objects (not just state_dicts)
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
    "MODEL.PRETRAIN_CHOICE", "self",
    "MODEL.PRETRAIN_PATH", "./logs/v2_didn-20260325-1143/resnet50_model_100.pth",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "OUTPUT_DIR", f"./logs/v2_didn_resume-{current_time}/",
]
subprocess.run(command)
