#!/usr/bin/env python
"""
调试脚本：检查 META 训练中的关键问题

检查项目：
1. BN running statistics 是否正确更新
2. Expert classifiers 的梯度是否正确
3. IN 统计量的形状是否正确
"""

import sys
sys.path.append('.')

import torch
import torch.nn as nn
from config import cfg
from data import make_data_loader
from modeling import build_model
from layers import make_loss_with_center

def check_bn_statistics(model, expert_id):
    """检查特定 Expert 的 BN 统计量"""
    bn_suffix = f'bn1{expert_id}'
    
    for name, module in model.base.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            if bn_suffix in name and 'layer1.0' in name:
                print(f"  {name}:")
                print(f"    running_mean: min={module.running_mean.min():.4f}, max={module.running_mean.max():.4f}, std={module.running_mean.std():.4f}")
                print(f"    running_var: min={module.running_var.min():.4f}, max={module.running_var.max():.4f}")
                print(f"    training mode: {module.training}")
                print(f"    num_batches_tracked: {module.num_batches_tracked}")
                return

def check_classifier_output(model, feat, target, domain):
    """检查分类器输出"""
    with torch.no_grad():
        if domain == 0:
            score = model.classifier_expert1(feat)
            print(f"  Expert1 classifier output: shape={score.shape}")
        elif domain == 1:
            score = model.classifier_expert2(feat)
            print(f"  Expert2 classifier output: shape={score.shape}")
        else:
            score = model.classifier_expert3(feat)
            print(f"  Expert3 classifier output: shape={score.shape}")
        
        # Check if predictions are reasonable
        pred = score.argmax(dim=1)
        acc = (pred == target).float().mean()
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Target range: {target.min()}-{target.max()}")
        print(f"  Prediction range: {pred.min()}-{pred.max()}")

def main():
    # Load config
    cfg.merge_from_file('configs/meta_multi_expert.yml')
    cfg.SOLVER.IMS_PER_BATCH = 32  # 减小 batch size 加快测试
    cfg.SOLVER.MAX_EPOCHS = 1
    cfg.freeze()
    
    # Build data loader
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    print(f"num_classes: {num_classes}")
    print(f"num_domains: {num_domains}")
    print(f"domain_num_classes: {domain_num_classes}")
    
    # Build model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    model = model.to(device)
    
    # Build loss
    loss_func, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    center_criterion = center_criterion.to(device)
    
    print("\n" + "="*60)
    print("Before training - Check BN statistics")
    print("="*60)
    
    print("\nExpert 1 BN (layer1.0.bn11):")
    check_bn_statistics(model, 1)
    print("\nExpert 2 BN (layer1.0.bn12):")
    check_bn_statistics(model, 2)
    print("\nExpert 3 BN (layer1.0.bn13):")
    check_bn_statistics(model, 3)
    
    # Get a few batches
    model.train()
    data_iter = iter(train_loader)
    
    for batch_idx in range(6):  # 取 6 个 batch，应该覆盖所有 3 个域各 2 次
        img, target, target_agg, domain_label = next(data_iter)
        img = img.to(device)
        target = target.to(device)
        target_agg = target_agg.to(device)
        domain_label = domain_label.to(device)
        
        dominant_domain = int(torch.mode(domain_label)[0].item())
        
        print(f"\n" + "="*60)
        print(f"Batch {batch_idx+1}: Domain {dominant_domain}")
        print(f"="*60)
        print(f"  target (domain-specific): range {target.min()}-{target.max()}")
        print(f"  target_agg (global): range {target_agg.min()}-{target_agg.max()}")
        
        # Forward pass
        output_dict = model(img, domain_label)
        
        # Check outputs
        print(f"\n  Output shapes:")
        print(f"    score_expert: {output_dict['score_expert'].shape}")
        print(f"    score_agg: {output_dict['score_agg'].shape}")
        print(f"    feat_expert: {output_dict['feat_expert'].shape}")
        
        # Check classifier output
        print(f"\n  Classifier check:")
        check_classifier_output(model, output_dict['feat_expert'], target, dominant_domain)
        
        # Calculate loss
        loss = loss_func(
            output_dict['score_expert'], 
            output_dict['score_final'], 
            output_dict['score_agg'],
            output_dict['feat_expert'], 
            output_dict['feat_final'], 
            output_dict['feat_agg'],
            target, target_agg, domain_label
        )
        
        # Backward
        loss.backward()
        
        # Check BN statistics after forward+backward
        print(f"\n  After backward - Expert {dominant_domain+1} BN statistics:")
        check_bn_statistics(model, dominant_domain + 1)
        
        # Clear gradients
        model.zero_grad()
    
    print("\n" + "="*60)
    print("Final BN statistics")
    print("="*60)
    print("\nExpert 1 BN (layer1.0.bn11):")
    check_bn_statistics(model, 1)
    print("\nExpert 2 BN (layer1.0.bn12):")
    check_bn_statistics(model, 2)
    print("\nExpert 3 BN (layer1.0.bn13):")
    check_bn_statistics(model, 3)

if __name__ == '__main__':
    main()
