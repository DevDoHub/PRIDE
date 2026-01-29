#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整的调试脚本：验证 META 训练流程的每个步骤
"""

import sys
sys.path.insert(0, '.')
import torch
import torch.nn.functional as F
from config import cfg

cfg.merge_from_file('configs/meta_multi_expert.yml')
cfg.defrost()
cfg.SOLVER.IMS_PER_BATCH = 32  # 使用小 batch 进行调试
cfg.freeze()

print("="*60)
print("META Training Pipeline Debug")
print("="*60)

# ============ 1. 加载数据 ============
print("\n[1] Loading Data...")
from data import make_data_loader
train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
print(f"   num_classes={num_classes}, num_domains={num_domains}")
print(f"   domain_num_classes={domain_num_classes}")

# ============ 2. 构建模型 ============
print("\n[2] Building Model...")
from modeling import build_model
model = build_model(cfg, num_classes, num_domains, domain_num_classes)
model.cuda()
model.train()
print(f"   Classifier dimensions:")
print(f"     Expert1: {model.classifier_expert1.out_features}")
print(f"     Expert2: {model.classifier_expert2.out_features}")
print(f"     Expert3: {model.classifier_expert3.out_features}")
print(f"     Agg:     {model.classifier.out_features}")

# ============ 3. 测试一个 batch 的 forward ============
print("\n[3] Testing Forward Pass...")
loader_iter = iter(train_loader)
batch = next(loader_iter)
img, target, target_agg, domain_label = batch
print(f"   Batch info:")
print(f"     img shape: {img.shape}")
print(f"     target (domain-specific): min={target.min().item()}, max={target.max().item()}")
print(f"     target_agg (global): min={target_agg.min().item()}, max={target_agg.max().item()}")
print(f"     domain: {domain_label.unique().tolist()}")

# Move to GPU
img = img.cuda()
target = target.cuda()
target_agg = target_agg.cuda()
domain_label = domain_label.cuda()

# Forward
output = model(img, domain_label)
print(f"\n   Forward output:")
print(f"     score_expert shape: {output['score_expert'].shape}")
print(f"     score_agg shape: {output['score_agg'].shape}")
print(f"     dominant_domain: {output['dominant_domain']}")

# Check if score_expert has correct number of classes
dominant_domain = output['dominant_domain']
expected_classes = domain_num_classes[dominant_domain]
actual_classes = output['score_expert'].shape[1]
print(f"\n   Classifier check:")
print(f"     domain={dominant_domain}, expected_classes={expected_classes}, actual_classes={actual_classes}")
print(f"     MATCH: {expected_classes == actual_classes}")

# ============ 4. 检查 loss 计算 ============
print("\n[4] Testing Loss Calculation...")
from layers import make_loss_with_center

# 创建 loss function
loss_fn, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)

# Calculate loss manually
score_expert = output['score_expert']
score_final = output['score_final']
score_agg = output['score_agg']
feat_expert = output['feat_expert']
feat_final = output['feat_final']
feat_agg = output['feat_agg']

# Check target range vs classifier output
print(f"   Target range: [{target.min().item()}, {target.max().item()}]")
print(f"   Score_expert classes: {score_expert.shape[1]}")
if target.max().item() >= score_expert.shape[1]:
    print(f"   ❌ ERROR: target max ({target.max().item()}) >= num_classes ({score_expert.shape[1]})")
else:
    print(f"   ✅ OK: target in valid range")

# Calculate losses
loss = loss_fn(score_expert, score_final, score_agg,
               feat_expert, feat_final, feat_agg,
               target, target_agg, domain_label)
print(f"\n   Total loss: {loss.item():.4f}")

# Calculate accuracy
pred = score_expert.max(1)[1]
acc = (pred == target).float().mean()
print(f"   Accuracy: {acc.item():.4f}")

# ============ 5. 测试多个域 ============
print("\n[5] Testing Multiple Domains...")
for i in range(3):
    batch = next(loader_iter)
    img, target, target_agg, domain_label = batch
    img = img.cuda()
    target = target.cuda()
    target_agg = target_agg.cuda()
    domain_label = domain_label.cuda()
    
    output = model(img, domain_label)
    dominant_domain = output['dominant_domain']
    expected_classes = domain_num_classes[dominant_domain]
    actual_classes = output['score_expert'].shape[1]
    
    valid = target.max().item() < actual_classes
    print(f"   Batch {i+1}: domain={dominant_domain}, target=[{target.min().item()}, {target.max().item()}], "
          f"classes={actual_classes}, valid={valid}")

# ============ 6. 测试推理模式 ============
print("\n[6] Testing Inference Mode...")
model.eval()
with torch.no_grad():
    x = torch.randn(4, 3, 256, 128).cuda()
    domain = torch.zeros(4, dtype=torch.long).cuda()
    feat = model(x, domain, is_train=False)
    print(f"   Inference feature shape: {feat.shape}")
    print(f"   Expected: (4, 4096)")

# ============ 7. 检查 BN 统计量收集 ============
print("\n[7] Checking BN Statistics Collection...")
model.train()
# Run one forward to collect stats
batch = next(iter(train_loader))
img, target, target_agg, domain_label = batch
img = img.cuda()
domain_label = domain_label.cuda()
output = model(img, domain_label)

print(f"   BN mean lists:")
print(f"     Expert1: {len(model.bn_mean_expert1)} layers")
print(f"     Expert2: {len(model.bn_mean_expert2)} layers")
print(f"     Expert3: {len(model.bn_mean_expert3)} layers")

print(f"   IN mean lists:")
print(f"     Expert1: {len(model.in_mean_expert1)} layers")
print(f"     Expert2: {len(model.in_mean_expert2)} layers")
print(f"     Expert3: {len(model.in_mean_expert3)} layers")

if len(model.in_mean_expert1) > 0:
    print(f"   IN mean shape (Expert1, layer0): {model.in_mean_expert1[0].shape}")

print("\n" + "="*60)
print("Debug Complete!")
print("="*60)
