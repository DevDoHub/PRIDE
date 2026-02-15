#!/usr/bin/env python3
"""
Debug script to check loss components during training
"""

import sys
import os
import torch
from config import cfg
from data import make_data_loader
from modeling import build_model
from layers import make_loss_with_center

# Load config
cfg.merge_from_file('configs/meta_multi_expert.yml')
cfg.SOLVER.IMS_PER_BATCH = 64
cfg.freeze()

# Make data loader
train_loader, _, _, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)

# Build model
model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
model = model.cuda()
model.train()

# Build loss
loss_fn, center_criterion = make_loss_with_center(cfg, num_classes)

print("=" * 80)
print("Testing forward pass and loss calculation...")
print("=" * 80)

# Get one batch
for batch_idx, batch in enumerate(train_loader):
    if batch_idx >= 1:  # Only test first batch
        break
    
    imgs, target, target_agg, domain_label = batch
    imgs = imgs.cuda()
    target = target.cuda()
    target_agg = target_agg.cuda()
    domain_label = domain_label.cuda()
    
    print(f"\nBatch info:")
    print(f"  Batch size: {imgs.shape[0]}")
    print(f"  Domain: {domain_label[0].item()}")
    print(f"  Unique PIDs (original): {torch.unique(target).numel()}")
    print(f"  Unique PIDs (global): {torch.unique(target_agg).numel()}")
    
    # Forward pass
    with torch.no_grad():
        output_dict = model(imgs, domain_label)
    
    score_expert = output_dict['score_expert']
    score_final = output_dict['score_final']
    score_agg = output_dict['score_agg']
    feat_expert = output_dict['feat_expert']
    feat_final = output_dict['feat_final']
    feat_agg = output_dict['feat_agg']
    
    print(f"\nOutput shapes:")
    print(f"  score_expert: {score_expert.shape}")
    print(f"  score_final: {score_final.shape}")
    print(f"  score_agg: {score_agg.shape}")
    print(f"  feat_expert: {feat_expert.shape}")
    print(f"  feat_final: {feat_final.shape}")
    print(f"  feat_agg: {feat_agg.shape}")
    
    # Calculate accuracy
    acc_expert = (score_expert.max(1)[1] == target).float().mean()
    acc_final = (score_final.max(1)[1] == target_agg).float().mean()  # Use target_agg!
    acc_agg = (score_agg.max(1)[1] == target_agg).float().mean()
    
    print(f"\nAccuracies:")
    print(f"  Expert: {acc_expert.item():.4f}")
    print(f"  F_final: {acc_final.item():.4f}")
    print(f"  Aggregation: {acc_agg.item():.4f}")
    
    # Check score distributions
    print(f"\nScore statistics (expert):")
    print(f"  Mean: {score_expert.mean().item():.4f}")
    print(f"  Std: {score_expert.std().item():.4f}")
    print(f"  Max: {score_expert.max().item():.4f}")
    print(f"  Min: {score_expert.min().item():.4f}")
    
    # Calculate loss (manually to see components)
    from torch.nn import functional as F
    from layers.triplet_loss import TripletLoss
    from layers import CrossEntropyLabelSmooth
    
    xent = CrossEntropyLabelSmooth(num_classes=num_classes)
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    
    loss_cls_expert = xent(score_expert, target)
    loss_triplet_expert = triplet(feat_expert, target)[0]
    loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
    
    print(f"\nLoss components:")
    print(f"  loss_cls_expert: {loss_cls_expert.item():.4f}")
    print(f"  loss_triplet_expert: {loss_triplet_expert.item():.4f}")
    print(f"  loss_center: {loss_center.item():.4f}")
    
    # Check classifier weights
    if domain_label[0].item() == 0:
        print(f"\nExpert1 classifier weight stats:")
        print(f"  Mean: {model.classifier_expert1.weight.mean().item():.6f}")
        print(f"  Std: {model.classifier_expert1.weight.std().item():.6f}")
    
    break

print("\n" + "=" * 80)
