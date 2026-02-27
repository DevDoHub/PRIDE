import os
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

# 使用 2 块 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

# DDP 训练命令

# command = [
#     "torchrun", "--nproc_per_node=2",
#     "tools/train.py",
#     "--config_file", "configs/meta_multi_expert.yml",
#     "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
#     # "DATASETS.NAMES", "('luperson_part_sda')",
#     "SOLVER.IMS_PER_BATCH", "256",
#     "SOLVER.BASE_LR", "0.16",
#     "SOLVER.MAX_EPOCHS", "120",
#     "SOLVER.WARMUP_ITERS", "250",
#     "SOLVER.FREEZE_BACKBONE_ITERS", "250",
#     "OUTPUT_DIR", f"./logs/meta_multi_expert_ddp-{current_time}/",
#     "SEED", "None",
#     "CUDNN_BENCHMARK", "True"
# ]


command = [
    "torchrun", "--nproc_per_node=2",
    "tools/train.py",
    "--config_file", "configs/meta_multi_expert.yml",
    # "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    # "DATASETS.NAMES", "('luperson_part_sda')",
    "DATASETS.NAMES", "('luperson_part_sda_mini')",
    "SOLVER.IMS_PER_BATCH", "8",
    "SOLVER.BASE_LR", "0.16",
    "SOLVER.MAX_EPOCHS", "120",
    "SOLVER.WARMUP_ITERS", "2000",
    "SOLVER.FREEZE_BACKBONE_ITERS", "250",
    "OUTPUT_DIR", f"./logs/meta_multi_expert_ddp-{current_time}/",
    "SEED", "None",  
    "CUDNN_BENCHMARK", "True"
]

subprocess.run(command)
