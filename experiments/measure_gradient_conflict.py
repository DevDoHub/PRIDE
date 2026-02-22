"""
梯度冲突测量实验

测量Multi-expert训练中，不同域对共享Conv参数的梯度冲突程度。

核心问题：3个域轮换训练时，对同一组Conv参数施加的梯度方向是否一致？
- 如果余弦相似度高(>0.8): 梯度基本一致，共享Conv不是瓶颈
- 如果余弦相似度低(<0.5): 严重冲突，"梯度共识-冲突分解"方案有潜力

测量方法：
1. 加载训练好的模型 + 数据
2. 对每个域分别forward一个batch并backward
3. 收集conv参数的梯度
4. 计算3个域间梯度的余弦相似度
5. 按层分析冲突分布
"""

import os
import sys
import copy
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import cfg
from data import make_data_loader
from layers import make_loss_with_center


def setup_logger():
    logger = logging.getLogger("reid_baseline")
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)
    for name in ['reid_baseline.train', 'reid_baseline.inference']:
        sub = logging.getLogger(name)
        sub.setLevel(logging.INFO)
    return logger


def get_domain_batch(train_loader, target_domain, device, max_batches=10):
    """从train_loader中收集指定域的batch"""
    collected_imgs = []
    collected_targets = []
    collected_targets_agg = []
    collected_domains = []
    
    for batch in train_loader:
        img, target, target_agg, domain_label = batch
        # 找出属于目标域的样本
        mask = domain_label == target_domain
        if mask.sum() > 0:
            collected_imgs.append(img[mask])
            collected_targets.append(target[mask])
            collected_targets_agg.append(target_agg[mask])
            collected_domains.append(domain_label[mask])
        
        if len(collected_imgs) >= max_batches:
            break
    
    if len(collected_imgs) == 0:
        return None
    
    # 合并并截取到batch_size
    imgs = torch.cat(collected_imgs, dim=0)[:128]
    targets = torch.cat(collected_targets, dim=0)[:128]
    targets_agg = torch.cat(collected_targets_agg, dim=0)[:128]
    domains = torch.cat(collected_domains, dim=0)[:128]
    
    return (imgs.to(device), targets.to(device), 
            targets_agg.to(device), domains.to(device))


def compute_gradients_for_domain(model, loss_fn, batch, conv_param_names):
    """计算某个域batch对conv参数的梯度"""
    model.train()
    model.zero_grad()
    
    img, target, target_agg, domain_label = batch
    
    # Forward
    output_dict = model(img, domain_label)
    
    # 计算loss
    loss = loss_fn(
        output_dict['score_expert'], output_dict['score_final'], output_dict['score_agg'],
        output_dict['feat_expert'], output_dict['feat_final'], output_dict['feat_agg'],
        target, target_agg, domain_label,
        output_dict.get('feat_expert_before_bn'), 
        output_dict.get('feat_final_before_bn'),
        output_dict.get('feat_agg_before_bn')
    )
    
    # Backward
    loss.backward()
    
    # 收集conv梯度
    gradients = {}
    for name, param in model.named_parameters():
        if name in conv_param_names and param.grad is not None:
            gradients[name] = param.grad.detach().clone().flatten()
    
    return gradients, loss.item()


def cosine_similarity_flat(g1, g2):
    """计算两个扁平化梯度的余弦相似度"""
    if g1.numel() == 0 or g2.numel() == 0:
        return 0.0
    dot = (g1 * g2).sum()
    norm1 = g1.norm()
    norm2 = g2.norm()
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 0.0
    return (dot / (norm1 * norm2)).item()


def analyze_conflict_by_layer(grads_d0, grads_d1, grads_d2):
    """按层分析梯度冲突"""
    layer_conflicts = defaultdict(lambda: {'cos_01': [], 'cos_02': [], 'cos_12': []})
    
    for name in grads_d0.keys():
        if name not in grads_d1 or name not in grads_d2:
            continue
        
        g0, g1, g2 = grads_d0[name], grads_d1[name], grads_d2[name]
        
        cos_01 = cosine_similarity_flat(g0, g1)
        cos_02 = cosine_similarity_flat(g0, g2)
        cos_12 = cosine_similarity_flat(g1, g2)
        
        # 提取层名 (e.g., "base.layer1.0.conv1.weight" -> "layer1")
        parts = name.split('.')
        if 'layer' in name:
            for p in parts:
                if p.startswith('layer'):
                    layer_name = p
                    break
            else:
                layer_name = 'other'
        elif 'conv1' in name and 'layer' not in name:
            layer_name = 'stem'
        else:
            layer_name = 'other'
        
        layer_conflicts[layer_name]['cos_01'].append(cos_01)
        layer_conflicts[layer_name]['cos_02'].append(cos_02)
        layer_conflicts[layer_name]['cos_12'].append(cos_12)
    
    return layer_conflicts


def main():
    # ========== 配置 ==========
    config_file = 'configs/domain_suppress.yml'
    model_path = 'logs/domain_suppress/resnet50_model_110.pth'
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    cfg.merge_from_file(config_file)
    cfg.freeze()
    
    device = cfg.MODEL.DEVICE
    logger = setup_logger()
    
    print("="*60)
    print("  梯度冲突测量实验")
    print("="*60)
    
    # ========== 加载数据 ==========
    print("\n[1/5] 加载数据...")
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    print(f"  num_classes={num_classes}, num_domains={num_domains}")
    print(f"  domain_num_classes={domain_num_classes}")
    
    # ========== 加载模型 ==========
    print("\n[2/5] 加载模型...")
    model = torch.load(model_path, map_location='cpu')
    model.to(device)
    model.train()
    print(f"  Model loaded from {model_path}")
    
    # ========== 创建loss函数 ==========
    print("\n[3/5] 创建loss函数...")
    loss_fn, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    center_criterion.to(device)
    
    # ========== 找出所有共享的conv参数名 ==========
    conv_param_names = []
    for name, param in model.named_parameters():
        # 只考虑base中的conv参数（共享的）
        # 排除bn参数（Expert-specific）
        if 'base.' in name and 'conv' in name and param.requires_grad:
            conv_param_names.append(name)
    print(f"\n[4/5] 共享Conv参数: {len(conv_param_names)} 个")
    
    # ========== 收集每个域的batch ==========
    print("\n[5/5] 收集各域batch并计算梯度...")
    
    # Domain 0: MSMT17
    batch_d0 = get_domain_batch(train_loader, 0, device)
    if batch_d0 is None:
        print("  ERROR: 无法获取Domain 0的数据")
        return
    print(f"  Domain 0 (MSMT17): {batch_d0[0].shape[0]} samples")
    
    # Domain 1: CUHK-SYSU
    batch_d1 = get_domain_batch(train_loader, 1, device)
    if batch_d1 is None:
        print("  ERROR: 无法获取Domain 1的数据")
        return
    print(f"  Domain 1 (CUHK-SYSU): {batch_d1[0].shape[0]} samples")
    
    # Domain 2: CUHK03
    batch_d2 = get_domain_batch(train_loader, 2, device)
    if batch_d2 is None:
        print("  ERROR: 无法获取Domain 2的数据")
        return
    print(f"  Domain 2 (CUHK03): {batch_d2[0].shape[0]} samples")
    
    # ========== 计算各域梯度 ==========
    print("\n计算各域梯度...")
    
    grads_d0, loss_d0 = compute_gradients_for_domain(model, loss_fn, batch_d0, conv_param_names)
    print(f"  Domain 0: loss={loss_d0:.4f}, {len(grads_d0)} conv grads")
    
    # 重新加载模型（清除梯度状态）
    model = torch.load(model_path, map_location='cpu')
    model.to(device)
    model.train()
    
    grads_d1, loss_d1 = compute_gradients_for_domain(model, loss_fn, batch_d1, conv_param_names)
    print(f"  Domain 1: loss={loss_d1:.4f}, {len(grads_d1)} conv grads")
    
    model = torch.load(model_path, map_location='cpu')
    model.to(device)
    model.train()
    
    grads_d2, loss_d2 = compute_gradients_for_domain(model, loss_fn, batch_d2, conv_param_names)
    print(f"  Domain 2: loss={loss_d2:.4f}, {len(grads_d2)} conv grads")
    
    # ========== 计算整体余弦相似度 ==========
    print("\n" + "="*60)
    print("  梯度冲突分析结果")
    print("="*60)
    
    # 将所有conv梯度拼接成一个大向量
    all_names = sorted(set(grads_d0.keys()) & set(grads_d1.keys()) & set(grads_d2.keys()))
    
    g0_all = torch.cat([grads_d0[n] for n in all_names])
    g1_all = torch.cat([grads_d1[n] for n in all_names])
    g2_all = torch.cat([grads_d2[n] for n in all_names])
    
    cos_01 = cosine_similarity_flat(g0_all, g1_all)
    cos_02 = cosine_similarity_flat(g0_all, g2_all)
    cos_12 = cosine_similarity_flat(g1_all, g2_all)
    
    print("\n[整体Conv梯度余弦相似度]")
    print(f"  D0 (MSMT) vs D1 (CUHK-SY): {cos_01:.4f}")
    print(f"  D0 (MSMT) vs D2 (CUHK03):  {cos_02:.4f}")
    print(f"  D1 (CUHK-SY) vs D2 (CUHK03): {cos_12:.4f}")
    avg_cos = (cos_01 + cos_02 + cos_12) / 3
    print(f"  平均: {avg_cos:.4f}")
    
    # ========== 按层分析 ==========
    layer_conflicts = analyze_conflict_by_layer(grads_d0, grads_d1, grads_d2)
    
    print("\n[按层分析梯度冲突]")
    print(f"{'Layer':<12} | {'D0-D1':>8} | {'D0-D2':>8} | {'D1-D2':>8} | {'平均':>8} | {'#params':>8}")
    print("-" * 70)
    
    layer_order = ['stem', 'layer1', 'layer2', 'layer3', 'layer4', 'other']
    for layer in layer_order:
        if layer not in layer_conflicts:
            continue
        data = layer_conflicts[layer]
        avg_01 = np.mean(data['cos_01']) if data['cos_01'] else 0
        avg_02 = np.mean(data['cos_02']) if data['cos_02'] else 0
        avg_12 = np.mean(data['cos_12']) if data['cos_12'] else 0
        layer_avg = (avg_01 + avg_02 + avg_12) / 3
        num_params = len(data['cos_01'])
        print(f"{layer:<12} | {avg_01:>8.4f} | {avg_02:>8.4f} | {avg_12:>8.4f} | {layer_avg:>8.4f} | {num_params:>8}")
    
    # ========== 结论 ==========
    print("\n" + "="*60)
    print("  结论")
    print("="*60)
    
    if avg_cos > 0.8:
        print(f"\n  📊 平均余弦相似度 = {avg_cos:.4f} > 0.8")
        print("  → 梯度冲突不严重，共享Conv可能不是主要瓶颈")
        print("  → '梯度共识-冲突分解'方案预期收益有限")
    elif avg_cos > 0.5:
        print(f"\n  📊 平均余弦相似度 = {avg_cos:.4f} (中等)")
        print("  → 存在一定程度的梯度冲突")
        print("  → '梯度共识-冲突分解'方案可能有1-2%提升")
    else:
        print(f"\n  📊 平均余弦相似度 = {avg_cos:.4f} < 0.5")
        print("  → 梯度冲突严重！")
        print("  → '梯度共识-冲突分解'方案很有前途，预期2-3%提升")
    
    # 检查是否存在层间差异
    layer_avgs = {}
    for layer in layer_order:
        if layer in layer_conflicts:
            data = layer_conflicts[layer]
            if data['cos_01']:
                layer_avgs[layer] = (np.mean(data['cos_01']) + np.mean(data['cos_02']) + np.mean(data['cos_12'])) / 3
    
    if layer_avgs:
        min_layer = min(layer_avgs, key=layer_avgs.get)
        max_layer = max(layer_avgs, key=layer_avgs.get)
        if layer_avgs[max_layer] - layer_avgs[min_layer] > 0.2:
            print(f"\n  ⚠️ 层间冲突差异显著:")
            print(f"     最高冲突: {min_layer} (cos={layer_avgs[min_layer]:.4f})")
            print(f"     最低冲突: {max_layer} (cos={layer_avgs[max_layer]:.4f})")
            print(f"  → 可以针对高冲突层做定向优化")


if __name__ == '__main__':
    main()
