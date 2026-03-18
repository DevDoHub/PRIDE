import os
import subprocess
from datetime import datetime, timezone, timedelta
# 中国当前时间
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# MS+CS+C3→M

# # 训练命令
# command = [
#     "python3", "tools/train.py",
#     "--config_file", "configs/softmax_triplet_with_center_MMC.yml",
#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
#     "OUTPUT_DIR", f"./logs/msmt17_cuhksysu_cuhk03_market1501_resnet50_model_120-{current_time}/",
# ]

# # 执行训练命令
# subprocess.run(command)


import os
import subprocess

# # 设置CUDA可见设备
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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


# 训练命令
command = [
    "python3", "tools/train.py",
    "--config_file", "configs/meta_multi_expert.yml",
    "MODEL.DEVICE_ID", "('0')",
    # "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    # "DATASETS.NAMES", "('market1501_cuhksysu_cuhk03_msmt17')",
    "DATASETS.NAMES", "('msmt17_cuhksysu_market1501_cuhk03')",
    "OUTPUT_DIR", f"./logs/meta_multi_expert-{current_time}/",
    
]

# 执行训练命令
subprocess.run(command)
