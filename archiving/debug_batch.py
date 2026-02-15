#!/usr/bin/env python3
"""
Debug script to check batch composition
"""

import sys
import os
import torch
from config import cfg
from data import make_data_loader

# Load config
cfg.merge_from_file('configs/meta_multi_expert.yml')
cfg.freeze()

# Make data loader
train_loader, _, _, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)

print("=" * 80)
print("Dataset Statistics:")
print(f"  Total classes (global): {num_classes}")
print(f"  Number of domains: {num_domains}")
print(f"  Domain-specific classes: {domain_num_classes}")
print("=" * 80)

# Check first few batches
print("\nChecking first 5 batches:")
for batch_idx, batch in enumerate(train_loader):
    if batch_idx >= 5:
        break
    
    imgs, target, target_agg, domain_label = batch
    
    print(f"\nBatch {batch_idx}:")
    print(f"  Batch size: {imgs.shape[0]}")
    print(f"  Domain: {torch.unique(domain_label).tolist()}")
    print(f"  Unique PIDs (original): {torch.unique(target).numel()}")
    print(f"  PID range (original): [{target.min().item()}, {target.max().item()}]")
    print(f"  Unique PIDs (global): {torch.unique(target_agg).numel()}")
    print(f"  PID range (global): [{target_agg.min().item()}, {target_agg.max().item()}]")
    print(f"  Expected classifier dim for domain {domain_label[0].item()}: {domain_num_classes[domain_label[0].item()]}")
    print(f"  Max PID vs Classifier dim: {target.max().item()} vs {domain_num_classes[domain_label[0].item()]}")
    
    # Check if PIDs are within valid range
    domain = domain_label[0].item()
    max_pid_in_batch = target.max().item()
    classifier_dim = domain_num_classes[domain]
    
    if max_pid_in_batch >= classifier_dim:
        print(f"  ⚠️  WARNING: PID {max_pid_in_batch} exceeds classifier dim {classifier_dim}!")
    else:
        print(f"  ✓ PIDs are within valid range")

print("\n" + "=" * 80)
