#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整训练流程验证脚本

测试整个训练 pipeline 的关键组件：
1. 数据加载和 domain_label 传递
2. 模型前向传播
3. Loss 计算
4. BN 模式切换
"""

import sys
sys.path.append('/root/reid-strong-baseline')

import torch
import torch.nn as nn
from config import cfg
from modeling import build_model
from layers import make_loss_with_center
from data import make_data_loader

def verify_batch_domain(batch, batch_idx):
    """验证 batch 中所有样本来自同一个域"""
    img, target, target_agg, domain_label = batch
    domains = domain_label.tolist()
    unique_domains = set(domains)
    
    is_single_domain = len(unique_domains) == 1
    dominant_domain = domains[0] if is_single_domain else -1
    
    return is_single_domain, dominant_domain, unique_domains

def count_active_expert_bn(model, expected_expert):
    """统计当前哪个 Expert 的 BN 处于训练模式"""
    train_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    
    for name, module in model.base.named_modules():
        if isinstance(module, nn.BatchNorm2d) and module.training:
            last_name = name.split('.')[-1]
            
            if last_name in ['bn11', 'bn21', 'bn31'] or (last_name == '2' and 'downsample' in name):
                train_counts[1] += 1
            elif last_name in ['bn12', 'bn22', 'bn32'] or (last_name == '3' and 'downsample' in name):
                train_counts[2] += 1
            elif last_name in ['bn13', 'bn23', 'bn33'] or (last_name == '4' and 'downsample' in name):
                train_counts[3] += 1
            elif last_name in ['bn14', 'bn24', 'bn34'] or (last_name == '5' and 'downsample' in name):
                train_counts[4] += 1
    
    return train_counts

def main():
    # ============ Configuration ============
    print("=" * 60)
    print("Step 1: Loading configuration")
    print("=" * 60)
    
    cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
    cfg.MODEL.PRETRAIN_CHOICE = 'imagenet'
    cfg.MODEL.PRETRAIN_PATH = '/root/reid-strong-baseline/r50_ibn_a.pth'
    cfg.SOLVER.IMS_PER_BATCH = 16  # 更小的 batch 用于快速测试
    cfg.DATALOADER.NUM_INSTANCE = 2  # 减少每个ID的实例数
    cfg.freeze()
    
    # ============ Data Loading ============
    print("\n" + "=" * 60)
    print("Step 2: Loading data")
    print("=" * 60)
    
    train_loader, _, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    print(f"  - Total classes (global): {num_classes}")
    print(f"  - Number of domains: {num_domains}")
    print(f"  - Domain-specific classes: {domain_num_classes}")
    print(f"  - Train loader batches: {len(train_loader)}")
    
    # ============ Model Building ============
    print("\n" + "=" * 60)
    print("Step 3: Building model")
    print("=" * 60)
    
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    model = model.cuda()
    model.train()
    print(f"  - Model built with {num_domains} experts, {num_classes} global classes")
    
    # ============ Loss Function ============
    print("\n" + "=" * 60)
    print("Step 4: Creating loss function")
    print("=" * 60)
    
    loss_fn, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    center_criterion = center_criterion.cuda()
    print("  - Loss function created")
    
    # ============ Test Training Steps ============
    print("\n" + "=" * 60)
    print("Step 5: Testing training steps")
    print("=" * 60)
    
    # 获取一些 batches 进行测试
    data_iter = iter(train_loader)
    
    domain_sequence = []
    bn_correct_count = 0
    
    for batch_idx in range(min(12, len(train_loader))):  # 测试前 12 个 batches
        batch = next(data_iter)
        img, target, target_agg, domain_label = batch
        
        # 验证域
        is_single, dominant, unique = verify_batch_domain(batch, batch_idx)
        domain_sequence.append(dominant)
        
        # 移动到 GPU
        img = img.cuda()
        target = target.cuda()
        target_agg = target_agg.cuda()
        domain_label = domain_label.cuda()
        
        # 前向传播
        output_dict = model(img, domain_label)
        
        # 检查 BN 模式
        train_counts = count_active_expert_bn(model, dominant + 1)
        expected_expert = dominant + 1
        
        # 验证
        is_bn_correct = (
            train_counts[expected_expert] == 53 and  # 当前 Expert 应该全部在训练模式
            train_counts[4] == 53 and  # Expert 4 (Aggregation) 应该在训练模式
            all(train_counts[e] == 0 for e in [1, 2, 3] if e != expected_expert)  # 其他 Expert 应该在 eval 模式
        )
        if is_bn_correct:
            bn_correct_count += 1
        
        # 计算 loss
        loss = loss_fn(
            output_dict['score_expert'],
            output_dict['score_final'],
            output_dict['score_agg'],
            output_dict['feat_expert'],
            output_dict['feat_final'],
            output_dict['feat_agg'],
            target,
            target_agg,
            domain_label
        )
        
        print(f"  Batch {batch_idx:2d}: domain={dominant}, single_domain={is_single}, "
              f"BN_correct={is_bn_correct}, loss={loss.item():.4f}")
        
        if not is_single:
            print(f"    ❌ WARNING: Batch contains multiple domains: {unique}")
        if not is_bn_correct:
            print(f"    ❌ WARNING: BN mode incorrect: {train_counts}")
    
    # ============ Summary ============
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    print(f"  - Domain sequence: {domain_sequence}")
    expected_sequence = [0, 1, 2] * 4
    if domain_sequence == expected_sequence:
        print("  ✓ Domain sequence is correct (round-robin: 0, 1, 2, 0, 1, 2, ...)")
    else:
        print(f"  ❌ Domain sequence incorrect! Expected: {expected_sequence}")
    
    print(f"  - BN mode correct: {bn_correct_count}/{min(12, len(train_loader))}")
    
    # 测试 loss 是否有合理的数值
    print("\n  Loss components check:")
    print("    - Expected loss_cls_expert: ~log(num_classes_in_domain) = 6-8 initially")
    print("    - If loss_cls_expert stays at log(num_classes) without decreasing,")
    print("      there might be issues with the classifier or target labels")

if __name__ == '__main__':
    main()
