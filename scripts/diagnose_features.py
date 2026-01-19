#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征分布诊断脚本
用于验证CORAL损失是否有效对齐二阶统计量（协方差矩阵）
"""

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os
import sys

sys.path.append('.')
from config import cfg
from data import make_data_loader
from modeling import build_model


def compute_statistics(features, name=""):
    """计算特征的统计量"""
    # 一阶统计量
    mean = features.mean(dim=0)
    std = features.std(dim=0)
    
    # 二阶统计量：协方差矩阵
    centered = features - mean.unsqueeze(0)
    cov = (centered.T @ centered) / (features.size(0) - 1)
    
    print(f"\n{name} 统计量:")
    print(f"  均值范围: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"  标准差范围: [{std.min():.4f}, {std.max():.4f}]")
    print(f"  协方差矩阵对角线: [{cov.diag().min():.4f}, {cov.diag().max():.4f}]")
    print(f"  协方差矩阵非对角线: [{cov[~torch.eye(cov.size(0), dtype=bool)].abs().mean():.4f}]")
    
    return mean, std, cov


def coral_distance(cov1, cov2):
    """计算两个协方差矩阵的CORAL距离"""
    return ((cov1 - cov2) ** 2).sum().sqrt().item()


def extract_features(model, data_loader, device, max_samples=1000):
    """提取特征"""
    model.eval()
    all_features = []
    all_domains = []
    all_pids = []
    
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if len(all_features) >= max_samples:
                break
            
            img, pid, domain = batch
            img = img.to(device)
            
            # 提取特征（测试模式）
            feat = model(img, domain_label=None, is_train=False)
            
            all_features.append(feat.cpu())
            all_domains.append(domain)
            all_pids.append(pid)
    
    features = torch.cat(all_features, dim=0)
    domains = torch.cat(all_domains, dim=0)
    pids = torch.cat(all_pids, dim=0)
    
    return features, domains, pids


def visualize_features(features, domains, save_path):
    """可视化特征分布"""
    features_np = features.numpy()
    domains_np = domains.numpy()
    
    # PCA降维
    pca = PCA(n_components=2)
    features_pca = pca.fit_transform(features_np)
    
    # t-SNE降维
    tsne = TSNE(n_components=2, random_state=42)
    features_tsne = tsne.fit_transform(features_np)
    
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    domain_names = ['MSMT17', 'CUHK-SYSU', 'CUHK03', 'Market1501']
    colors = ['red', 'blue', 'green', 'orange']
    
    # PCA
    for d in np.unique(domains_np):
        mask = domains_np == d
        axes[0].scatter(features_pca[mask, 0], features_pca[mask, 1], 
                       c=colors[int(d)], label=domain_names[int(d)], alpha=0.6, s=10)
    axes[0].set_title('PCA Visualization')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # t-SNE
    for d in np.unique(domains_np):
        mask = domains_np == d
        axes[1].scatter(features_tsne[mask, 0], features_tsne[mask, 1], 
                       c=colors[int(d)], label=domain_names[int(d)], alpha=0.6, s=10)
    axes[1].set_title('t-SNE Visualization')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n可视化已保存到: {save_path}")
    plt.close()


def main():
    # 加载配置
    cfg.merge_from_file('configs/cdvm_optimized.yml')
    cfg.freeze()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    train_loader, val_loader, num_query, num_classes, num_domains = make_data_loader(cfg)
    
    # 加载模型
    model = build_model(cfg, num_classes, num_domains=num_domains)
    model.to(device)
    
    # 加载训练好的权重（如果有）
    weight_path = os.path.join(cfg.OUTPUT_DIR, 'resnet50_model_120.pth')
    if os.path.exists(weight_path):
        print(f"加载权重: {weight_path}")
        model.load_state_dict(torch.load(weight_path))
    else:
        print("警告: 未找到训练好的权重，使用随机初始化的模型")
    
    # 提取特征
    print("\n正在提取训练集特征...")
    features, domains, pids = extract_features(model, train_loader, device, max_samples=2000)
    
    print(f"\n提取了 {len(features)} 个样本的特征")
    print(f"特征维度: {features.shape[1]}")
    print(f"域分布: {torch.bincount(domains)}")
    
    # 分析每个域的统计量
    domain_stats = {}
    for d in torch.unique(domains):
        mask = domains == d
        feat_d = features[mask]
        mean, std, cov = compute_statistics(feat_d, name=f"Domain {int(d)}")
        domain_stats[int(d)] = (mean, std, cov)
    
    # 计算域间CORAL距离
    print("\n\n域间协方差矩阵距离 (CORAL Distance):")
    print("=" * 60)
    domain_ids = sorted(domain_stats.keys())
    for i in range(len(domain_ids)):
        for j in range(i + 1, len(domain_ids)):
            d1, d2 = domain_ids[i], domain_ids[j]
            dist = coral_distance(domain_stats[d1][2], domain_stats[d2][2])
            print(f"  Domain {d1} <-> Domain {d2}: {dist:.4f}")
    
    print("\n提示: CORAL距离越小，说明协方差矩阵对齐越好")
    print("      如果距离很大，说明即使均值/方差相同，特征空间结构仍不同")
    
    # 可视化
    save_dir = cfg.OUTPUT_DIR
    os.makedirs(save_dir, exist_ok=True)
    visualize_features(features, domains, os.path.join(save_dir, 'feature_distribution.png'))
    
    print("\n诊断完成！")


if __name__ == '__main__':
    main()
