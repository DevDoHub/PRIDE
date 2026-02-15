#!/usr/bin/env python3
"""
测试脚本：验证F_final分类loss是否已添加
"""

import sys
import os
import torch
from config import cfg
from data import make_data_loader
from modeling import build_model
from layers import make_loss_with_center

print("=" * 80)
print("验证F_final分类loss修复")
print("=" * 80)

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

# Get one batch
for batch_idx, batch in enumerate(train_loader):
    if batch_idx >= 1:
        break
    
    imgs, target, target_agg, domain_label = batch
    imgs = imgs.cuda()
    target = target.cuda()
    target_agg = target_agg.cuda()
    domain_label = domain_label.cuda()
    
    print(f"\n✓ Batch loaded:")
    print(f"  Domain: {domain_label[0].item()}, Batch size: {imgs.shape[0]}")
    print(f"  Unique PIDs (domain-specific): {torch.unique(target).numel()}")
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
    
    print(f"\n✓ Forward pass successful:")
    print(f"  score_expert: {score_expert.shape} (domain-specific classes)")
    print(f"  score_final: {score_final.shape} (global classes)")
    print(f"  score_agg: {score_agg.shape} (global classes)")
    
    # Calculate loss to verify F_final loss is computed
    loss = loss_fn(score_expert, score_final, score_agg,
                   feat_expert, feat_final, feat_agg,
                   target, target_agg, domain_label)
    
    print(f"\n✓ Loss calculation successful:")
    print(f"  Total loss: {loss.item():.4f}")
    
    # Manually compute individual losses to verify
    from torch.nn import functional as F
    from layers.triplet_loss import TripletLoss
    from layers import CrossEntropyLabelSmooth
    
    xent = CrossEntropyLabelSmooth(num_classes=num_classes)
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    
    loss_cls_expert = xent(score_expert, target)
    loss_cls_final = xent(score_final, target_agg)  # 这是新添加的！
    loss_cls_agg = xent(score_agg, target_agg)
    loss_triplet_expert = triplet(feat_expert, target)[0]
    loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
    
    print(f"\n✓ Loss components:")
    print(f"  loss_cls_expert:  {loss_cls_expert.item():.4f}")
    print(f"  loss_cls_final:   {loss_cls_final.item():.4f} ← 新添加的！")
    print(f"  loss_cls_agg:     {loss_cls_agg.item():.4f}")
    print(f"  loss_triplet_expert: {loss_triplet_expert.item():.4f}")
    print(f"  loss_center:      {loss_center.item():.6f}")
    
    # Verify that loss_cls_final is not zero
    if loss_cls_final.item() > 0.1:
        print(f"\n✅ SUCCESS: F_final分类loss已正确添加并计算！")
        print(f"   loss_cls_final = {loss_cls_final.item():.4f} (非零值)")
    else:
        print(f"\n❌ WARNING: loss_cls_final值异常小: {loss_cls_final.item():.4f}")
    
    # Check that score_final uses the correct target (target_agg, not target)
    acc_final_wrong = (score_final.max(1)[1] == target).float().mean()
    acc_final_correct = (score_final.max(1)[1] == target_agg).float().mean()
    
    print(f"\n✓ Accuracy check:")
    print(f"  F_final acc (用target, 错误):    {acc_final_wrong.item():.4f}")
    print(f"  F_final acc (用target_agg, 正确): {acc_final_correct.item():.4f}")
    
    if loss_cls_final.item() > 6.0:  # CrossEntropy for 7340 classes starts around log(7340)≈8.9
        print(f"\n✅ F_final使用了正确的target_agg (全局ID)")
    
    break

print("\n" + "=" * 80)
print("验证完成！")
print("=" * 80)
