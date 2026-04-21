import os
import re
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

WEIGHT    = '/root/reid-strong-baseline/logs/v2_didn-all-20260414-1857/resnet50_model_110.pth'
DATA_ROOT = '/root/reid-strong-baseline/data'

# 10-trial VIPeR protocol:
#   5 random 316/316 splits × 2 (normal + swapped) = 10 evaluations
#   split_id = seed*2 + swap_flag
#     seed      0-4  → which random partition
#     swap_flag 0/1  → 0=test-half as eval, 1=train-half as eval
SPLIT_IDS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]  # 0,1,2,...,9

rank1_list = []
map_list   = []

for split_id in SPLIT_IDS:
    seed      = split_id 
    swap_flag = split_id %  2
    swap_str  = "swapped" if swap_flag else "normal"

    cmd = [
        "python3", "tools/test.py",
        "--config_file", "configs/multi_domain_didn.yml",
        "MODEL.DEVICE_ID", "('0')",
        "DATASETS.NAMES", "('viper')",
        "DATASETS.ROOT_DIR", f"('{DATA_ROOT}')",
        "MODEL.PRETRAIN_CHOICE", "('self')",
        "TEST.WEIGHT", f"('{WEIGHT}')",
        "TEST.SPLIT_ID", str(split_id),
    ]
    trial_num = split_id + 1
    print(f"\n===== Trial {trial_num}/10  seed={seed}  mode={swap_str} =====")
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
    print(f"  >> Trial {trial_num}  Rank-1: {r1_str}  mAP: {map_str}")

print(f"\n{'='*40}")
if rank1_list:
    print(f"10-trial Rank-1 : {[f'{v:.1f}' for v in rank1_list]}")
    print(f"Average Rank-1  : {sum(rank1_list)/len(rank1_list):.2f}%")
if map_list:
    print(f"10-trial mAP    : {[f'{v:.1f}' for v in map_list]}")
    print(f"Average mAP     : {sum(map_list)/len(map_list):.2f}%")
print(f"{'='*40}")
