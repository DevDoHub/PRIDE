
import os
import subprocess

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

cmd = [
    "python3", "tools/test.py",
    "--config_file", "configs/softmax_triplet_with_center_MMC.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('msmt17')",
    # "DATASETS.NAMES", "('cuhk03')",
    # "DATASETS.NAMES", "('market1501')",
    "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
    "MODEL.PRETRAIN_CHOICE", "('self')",
    "TEST.WEIGHT", "('/root/reid-strong-baseline/msmt17_cuhksysu_cuhk03_market1501_resnet50_model_120-20260311-0019/resnet50_model_120.pth')",
]
subprocess.run(cmd)
