import os
import re
import subprocess
import time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

WEIGHT    = '/root/reid-strong-baseline/logs/v2_didn-cuhk-20260404-2000/resnet50_model_110.pth'
DATA_ROOT = '/root/reid-strong-baseline/data'

cmd = [
    "python3", "tools/test.py",
    "--config_file", "configs/multi_domain_didn.yml",
    "MODEL.DEVICE_ID", "('0')",
    "DATASETS.NAMES", "('cuhk03')",
    "DATASETS.ROOT_DIR", f"('{DATA_ROOT}')",
    "MODEL.PRETRAIN_CHOICE", "('self')",
    "TEST.WEIGHT", f"('{WEIGHT}')",
    "TEST.TT_AFC_BN_CALIBRATION", "True",
    "TEST.TT_AFC_BETA", "0.2",
    "TEST.TT_AFC_NEIGHBOR_REFINE", "False",
    "TEST.RE_RANKING", "('no')",
]

print(f"WEIGHT: {WEIGHT}")
print(f"Dataset: cuhk03")

t0 = time.time()
result = subprocess.run(cmd, capture_output=True, text=True)
elapsed = time.time() - t0
output = result.stdout + result.stderr
print(output)
print(f"Time   : {elapsed:.1f}s")
m_r1  = re.search(r'Rank-1\s*:\s*([\d.]+)%', output)
m_map = re.search(r'mAP\s*:\s*([\d.]+)%', output)

print(f"{'='*40}")
print(f"Rank-1 : {m_r1.group(1)}%" if m_r1 else "Rank-1 : N/A")
print(f"mAP    : {m_map.group(1)}%" if m_map else "mAP    : N/A")
print(f"{'='*40}")
