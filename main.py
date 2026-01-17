import os
import subprocess

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# 训练命令
command = [
    "python3", "tools/train.py",
    "--config_file", "configs/softmax_triplet_with_center_MMC.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('msmt17_cuhk03_market1501')",
    "OUTPUT_DIR", "./logs/market-cuhk-msmt_resnet50_model_120/",
]

# 执行训练命令
subprocess.run(command)
# import os
# import subprocess

# # 设置CUDA可见设备
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# cmd = [
#     "python3",
#     "tools/test.py",
#     "--config_file", "configs/softmax_triplet_with_center.yml",

#     "MODEL.DEVICE_ID", "('0')",
#     "DATASETS.NAMES", "('msmt17')",
#     "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
#     "MODEL.PRETRAIN_CHOICE", "('self')",
#     "TEST.WEIGHT", "('/root/reid-strong-baseline/logs/market-cuhk-msmt_resnet50_model_120/resnet50_model_120.pth')",
# ]
# subprocess.run(cmd)
