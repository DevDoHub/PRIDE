import os
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

command = [
    "python", "-u", "tools/train.py",
    "--config_file", "configs/multi_domain_vit_didn.yml",
    "MODEL.DEVICE_ID", "('0')",
    "OUTPUT_DIR", f"./logs/v2_vit_didn-{current_time}/",
]
subprocess.run(command)
