#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
轻量级训练测试 - 验证 loss 能否下降

只测试单个 Expert，不做完整的多 Expert 训练
"""

import sys
sys.path.append('/root/reid-strong-baseline')

import torch
import torch.nn as nn
from config import cfg
from modeling import build_model
from layers import make_loss_with_center
from data import make_data_loader

def main():
    print("=" * 60)
    print("Lightweight Training Test")
    print("=" * 60)
    
    # 配置
    cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
    cfg.MODEL.PRETRAIN_CHOICE = 'imagenet'
    cfg.MODEL.PRETRAIN_PATH = '/root/reid-strong-baseline/r50_ibn_a.pth'
    cfg.SOLVER.IMS_PER_BATCH = 16
    cfg.DATALOADER.NUM_INSTANCE = 2
    cfg.freeze()
    
    # 数据
    print("\nLoading data...")
    train_loader, _, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    
    # 模型
    print("\nBuilding model...")
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    model = model.cuda()
    model.train()
    
    # Loss
    loss_fn, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    center_criterion = center_criterion.cuda()
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # 测试几个 batch
    print("\nTraining test...")
    data_iter = iter(train_loader)
    
    losses = []
    for batch_idx in range(6):
        try:
            batch = next(data_iter)
        except StopIteration:
            break
            
        img, target, target_agg, domain_label = batch
        img = img.cuda()
        target = target.cuda()
        target_agg = target_agg.cuda()
        domain_label = domain_label.cuda()
        
        optimizer.zero_grad()
        
        # Forward (只使用当前域的 Expert，减少内存)
        with torch.cuda.amp.autocast():
            output_dict = model(img, domain_label)
            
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
        
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        
        optimizer.step()
        
        losses.append(loss.item())
        dominant_domain = int(torch.mode(domain_label)[0].item())
        print(f"  Batch {batch_idx}: domain={dominant_domain}, loss={loss.item():.4f}")
        
        # 清理
        del img, target, target_agg, domain_label, output_dict, loss
        torch.cuda.empty_cache()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  - Losses: {[f'{l:.2f}' for l in losses]}")
    
    if len(losses) >= 2:
        first_two = sum(losses[:2]) / 2
        last_two = sum(losses[-2:]) / 2 if len(losses) >= 2 else losses[-1]
        if last_two < first_two:
            print(f"  ✓ Loss is decreasing: {first_two:.2f} -> {last_two:.2f}")
        else:
            print(f"  ⚠ Loss may not be decreasing: {first_two:.2f} -> {last_two:.2f}")
            print("    This is normal for only 6 batches with different domains")

if __name__ == '__main__':
    main()
