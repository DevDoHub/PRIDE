#!/usr/bin/env python3
"""
Debug script to check actual dataset statistics
"""
import sys
sys.path.append('/root/reid-strong-baseline')

from data.datasets import MSMT17, CUHKSYSU, CUHK03, Market1501

# Check MSMT17
print("=" * 60)
print("Checking MSMT17...")
msmt17 = MSMT17(root='/root/reid-strong-baseline/data', verbose=False)
print(f"MSMT17 num_train_pids: {msmt17.num_train_pids}")
print(f"MSMT17 num_train_imgs: {msmt17.num_train_imgs}")

# Check CUHK-SYSU
print("\n" + "=" * 60)
print("Checking CUHK-SYSU...")
try:
    cuhksysu = CUHKSYSU(root='/root/reid-strong-baseline/data', verbose=False)
    print(f"CUHK-SYSU num_train_pids: {cuhksysu.num_train_pids}")
    print(f"CUHK-SYSU num_train_imgs: {cuhksysu.num_train_imgs}")
except Exception as e:
    print(f"Error loading CUHK-SYSU: {e}")

# Check CUHK03
print("\n" + "=" * 60)
print("Checking CUHK03...")
try:
    cuhk03 = CUHK03(root='/root/reid-strong-baseline/data', verbose=False)
    print(f"CUHK03 num_train_pids: {cuhk03.num_train_pids}")
    print(f"CUHK03 num_train_imgs: {cuhk03.num_train_imgs}")
except Exception as e:
    print(f"Error loading CUHK03: {e}")

# Check Market1501
print("\n" + "=" * 60)
print("Checking Market1501...")
try:
    market = Market1501(root='/root/reid-strong-baseline/data', verbose=False)
    print(f"Market1501 num_query_pids: {market.num_query_pids}")
    print(f"Market1501 num_gallery_pids: {market.num_gallery_pids}")
except Exception as e:
    print(f"Error loading Market1501: {e}")

# Check combined dataset
print("\n" + "=" * 60)
print("Checking combined dataset...")
from data.datasets import MSMT17_CUHKSYSU_CUHK03_Market1501
combined = MSMT17_CUHKSYSU_CUHK03_Market1501(root='/root/reid-strong-baseline/data', verbose=True)

print(f"\nDomain-specific classes: {combined.domain_num_classes}")
print(f"Total train PIDs: {combined.num_train_pids}")
