#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证 BN 模式设置是否正确

测试目标：
1. 验证 _set_expert_bn_mode() 正确设置 train/eval 模式
2. 验证 requires_grad 正确设置
3. 验证 Expert4 (Aggregation) 的 BN 不受影响，始终保持训练模式
"""

import sys
sys.path.append('/root/reid-strong-baseline')

import torch
import torch.nn as nn
from config import cfg
from modeling import build_model

def count_bn_states(model):
    """统计各个Expert的BN层状态"""
    stats = {
        'expert1': {'train': 0, 'eval': 0, 'grad_true': 0, 'grad_false': 0},
        'expert2': {'train': 0, 'eval': 0, 'grad_true': 0, 'grad_false': 0},
        'expert3': {'train': 0, 'eval': 0, 'grad_true': 0, 'grad_false': 0},
        'expert4': {'train': 0, 'eval': 0, 'grad_true': 0, 'grad_false': 0},
        'other': {'train': 0, 'eval': 0, 'grad_true': 0, 'grad_false': 0},
    }
    
    for name, module in model.base.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            last_name = name.split('.')[-1]
            
            # 确定属于哪个expert
            expert_key = 'other'
            
            # Expert 1: bn11, bn21, bn31, downsample.2
            if last_name in ['bn11', 'bn21', 'bn31'] or (last_name == '2' and 'downsample' in name):
                expert_key = 'expert1'
            # Expert 2: bn12, bn22, bn32, downsample.3  
            elif last_name in ['bn12', 'bn22', 'bn32'] or (last_name == '3' and 'downsample' in name):
                expert_key = 'expert2'
            # Expert 3: bn13, bn23, bn33, downsample.4
            elif last_name in ['bn13', 'bn23', 'bn33'] or (last_name == '4' and 'downsample' in name):
                expert_key = 'expert3'
            # Expert 4 (Aggregation): bn14, bn24, bn34, downsample.5
            elif last_name in ['bn14', 'bn24', 'bn34'] or (last_name == '5' and 'downsample' in name):
                expert_key = 'expert4'
            
            # 统计训练/评估模式
            if module.training:
                stats[expert_key]['train'] += 1
            else:
                stats[expert_key]['eval'] += 1
            
            # 统计 requires_grad
            has_grad = any(p.requires_grad for p in module.parameters())
            if has_grad:
                stats[expert_key]['grad_true'] += 1
            else:
                stats[expert_key]['grad_false'] += 1
    
    return stats

def print_stats(stats, title):
    print(f"\n{'='*60}")
    print(f"{title}")
    print('='*60)
    for expert, s in stats.items():
        print(f"  {expert:10s}: train={s['train']:3d}, eval={s['eval']:3d}, grad_true={s['grad_true']:3d}, grad_false={s['grad_false']:3d}")

def main():
    print("Loading config...")
    cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
    cfg.MODEL.PRETRAIN_CHOICE = 'imagenet'
    cfg.MODEL.PRETRAIN_PATH = '/root/reid-strong-baseline/r50_ibn_a.pth'
    cfg.freeze()
    
    print("Building model...")
    model = build_model(cfg, 8000, 3)  # 8000 = total classes, 3 = num_experts
    model.train()  # 设置为训练模式
    
    print("\n" + "="*60)
    print("初始状态（model.train() 后）")
    print("="*60)
    stats = count_bn_states(model)
    print_stats(stats, "所有Expert应该都在训练模式")
    
    # 测试设置 Expert1 为训练模式
    print("\n" + "="*60)
    print("调用 _set_expert_bn_mode(0)  # Expert1 训练")
    print("="*60)
    model._set_expert_bn_mode(0)
    stats = count_bn_states(model)
    print_stats(stats, "预期: Expert1=train, Expert2/3=eval, Expert4=train(不受影响)")
    
    # 验证
    expected = {
        'expert1': {'train': True, 'grad': True},
        'expert2': {'train': False, 'grad': False},
        'expert3': {'train': False, 'grad': False},
        'expert4': {'train': True, 'grad': True},  # 不受管理，保持初始状态
    }
    
    for expert, exp in expected.items():
        s = stats[expert]
        if expert == 'other':
            continue
        total = s['train'] + s['eval']
        if total == 0:
            print(f"  警告: {expert} 没有找到任何BN层!")
            continue
            
        is_train = s['train'] == total and s['eval'] == 0
        has_grad = s['grad_true'] == total and s['grad_false'] == 0
        
        if exp['train'] != is_train:
            print(f"  ❌ {expert}: 训练模式错误! 期望train={exp['train']}, 实际train_count={s['train']}, eval_count={s['eval']}")
        else:
            print(f"  ✓ {expert}: 训练模式正确 (train={is_train})")
            
        if exp['grad'] != has_grad:
            print(f"  ❌ {expert}: requires_grad错误! 期望grad={exp['grad']}, 实际grad_true={s['grad_true']}, grad_false={s['grad_false']}")
        else:
            print(f"  ✓ {expert}: requires_grad正确 (grad={has_grad})")
    
    # 测试设置 Expert2 为训练模式
    print("\n" + "="*60)
    print("调用 _set_expert_bn_mode(1)  # Expert2 训练")
    print("="*60)
    model._set_expert_bn_mode(1)
    stats = count_bn_states(model)
    print_stats(stats, "预期: Expert2=train, Expert1/3=eval, Expert4=train(不受影响)")
    
    # 测试设置 Expert3 为训练模式
    print("\n" + "="*60)
    print("调用 _set_expert_bn_mode(2)  # Expert3 训练")
    print("="*60)
    model._set_expert_bn_mode(2)
    stats = count_bn_states(model)
    print_stats(stats, "预期: Expert3=train, Expert1/2=eval, Expert4=train(不受影响)")
    
    print("\n" + "="*60)
    print("验证完成！")
    print("="*60)
    print("""
关键观察点：
1. Expert 1, 2, 3 的 BN 应该按预期切换 train/eval 模式
2. Expert 4 (Aggregation) 的 BN 应该始终保持 train 模式（不被 _set_expert_bn_mode 影响）
3. requires_grad 应该与 train/eval 模式一致
4. 每个 Expert 应该有 49 个 BN 层（包括初始层和所有 Bottleneck）
    """)

if __name__ == '__main__':
    main()
