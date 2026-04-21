
import os
import re
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

WEIGHT   = '/root/reid-strong-baseline/logs/v2_didn-all-20260414-1857/resnet50_model_100.pth'
DATA_ROOT = '/root/reid-strong-baseline/data'
NUM_TRIALS = 10
SEEDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

rank1_list = []
map_list   = []

for trial_idx, split_id in enumerate(SEEDS):
    cmd = [
        "python3", "tools/test.py",
        "--config_file", "configs/multi_domain_didn.yml",
        "MODEL.DEVICE_ID", "('0')",
        "DATASETS.NAMES", "('prid2011')",
        "DATASETS.ROOT_DIR", f"('{DATA_ROOT}')",
        "MODEL.PRETRAIN_CHOICE", "('self')",
        "TEST.WEIGHT", f"('{WEIGHT}')",
        "TEST.SPLIT_ID", str(split_id),
    ]
    print(f"\n===== Trial {trial_idx + 1}/{NUM_TRIALS} (seed={split_id}) =====")
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr
    print(output)

    m_r1  = re.search(r'Rank-1\s*:\s*([\d.]+)%', output)
    m_map = re.search(r'mAP\s*:\s*([\d.]+)%', output)

    if m_r1:
        r1 = float(m_r1.group(1))
        rank1_list.append(r1)
    if m_map:
        mp = float(m_map.group(1))
        map_list.append(mp)

    r1_str  = f"{r1:.1f}%"  if m_r1  else "N/A"
    map_str = f"{mp:.1f}%"  if m_map else "N/A"
    print(f"  >> Trial {trial_idx + 1}  Rank-1: {r1_str}  mAP: {map_str}")

print(f"\n{'='*40}")
if rank1_list:
    print(f"10-trial Rank-1 : {[f'{v:.1f}' for v in rank1_list]}")
    print(f"Average Rank-1  : {sum(rank1_list)/len(rank1_list):.2f}%")
if map_list:
    print(f"10-trial mAP    : {[f'{v:.1f}' for v in map_list]}")
    print(f"Average mAP     : {sum(map_list)/len(map_list):.2f}%")
print(f"{'='*40}")

