#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Delta验证实验：检验Expert差异是否定义了domain-sensitive subspace
三个实验：
1. Drift subspace是否低秩？（PCA eigenvalue concentration）
2. Δ是否编码domain信息？（linear domain classifier）  
3. 投影是否损害identity？（ReID with projected features）

运行: python experiments/verify_delta_orthogonal.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from tqdm import tqdm

sys.path.append('/root/reid-strong-baseline')

from config import cfg
from data import make_data_loader
from data.datasets import init_dataset, ImageDataset
from data.transforms import build_transforms
from modeling import build_model
from torch.utils.data import DataLoader

def load_model_and_config():
    """加载训练好的模型"""
    config_file = '/root/reid-strong-baseline/configs/verify_momentum_random_reset.yml'
    checkpoint_path = '/root/reid-strong-baseline/logs/verify_momentum_random-20260218-0025/resnet50_model_120.pth'
    
    cfg.merge_from_file(config_file)
    cfg.freeze()
    
    # 获取数据集信息
    dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR)
    
    # ✅ 关键修复：直接加载checkpoint模型对象，而不是用build_model + load_param
    # 因为load_param有bug，会导致所有expert BN变成相同值
    model = torch.load(checkpoint_path, map_location='cpu')
    model.cuda()
    model.eval()
    
    print(f"Loaded model DIRECTLY from {checkpoint_path}")
    print(f"num_classes={dataset.num_train_pids}, num_domains=3")
    
    # 验证BN统计量不同
    bn11 = model.base.layer1[0].bn11.running_mean.mean().item()
    bn12 = model.base.layer1[0].bn12.running_mean.mean().item()
    print(f"BN check: bn11={bn11:.6f}, bn12={bn12:.6f}, diff={abs(bn11-bn12):.6f}")
    
    return model, cfg, dataset

def check_bn_statistics_difference(model):
    """检查各expert BN的running_mean是否不同"""
    print("\n=== Checking BN Statistics Difference ===")
    
    # 检查第一个Bottleneck的bn11/bn12/bn13
    # model.base.layer1[0].bn11, bn12, bn13
    
    layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
    
    for layer_name in layer_names:
        layer = getattr(model.base, layer_name)
        block = layer[0]  # 第一个block
        
        if hasattr(block, 'bn11'):  # 确认是multi-expert BN结构
            bn11_mean = block.bn11.running_mean
            bn12_mean = block.bn12.running_mean
            bn13_mean = block.bn13.running_mean
            
            diff_12 = (bn11_mean - bn12_mean).abs().mean().item()
            diff_13 = (bn11_mean - bn13_mean).abs().mean().item()
            diff_23 = (bn12_mean - bn13_mean).abs().mean().item()
            
            print(f"  {layer_name}[0]: |μ1-μ2|={diff_12:.6f}, |μ1-μ3|={diff_13:.6f}, |μ2-μ3|={diff_23:.6f}")
    
    return True


def extract_expert_features_by_domain(model, dataset, cfg, max_samples_per_domain=2000):
    """
    为每个domain提取所有3个expert的GAP特征
    
    Returns:
        features_by_domain: {domain_id: {expert_id: tensor (N, 2048)}}
        pids_by_domain: {domain_id: list of pids}
    """
    transforms = build_transforms(cfg, is_train=False)
    
    # 按domain分组训练数据
    train_data_by_domain = defaultdict(list)
    for item in dataset.train:
        # item: (img_path, pid, pid_global, camid, domain)
        domain = item[4]
        train_data_by_domain[domain].append(item)
    
    features_by_domain = {}
    pids_by_domain = {}
    
    for domain_id in range(3):
        domain_data = train_data_by_domain[domain_id][:max_samples_per_domain]
        print(f"\nDomain {domain_id}: {len(domain_data)} samples")
        
        domain_dataset = ImageDataset(domain_data, transforms)
        domain_loader = DataLoader(domain_dataset, batch_size=64, shuffle=False, num_workers=4)
        
        expert_features = {1: [], 2: [], 3: []}
        pids = []
        
        with torch.no_grad():
            for batch in tqdm(domain_loader, desc=f"Domain {domain_id}"):
                imgs = batch[0].cuda()
                # batch: (img, pid, pid_global, camid, domain) - 5-tuple
                batch_pids = batch[2].numpy()  # pid_global
                pids.extend(batch_pids)
                
                # Normalize input (与model内部一致)
                x = (imgs - model.pixel_mean) / model.pixel_std
                
                # Forward through each expert's BN
                for expert_id in [1, 2, 3]:
                    x_expert = model.base(x, ids=expert_id)  # (B, 2048, 8, 4)
                    feat = model.gap(x_expert).view(x.size(0), -1)  # (B, 2048)
                    expert_features[expert_id].append(feat.cpu())
        
        features_by_domain[domain_id] = {
            expert_id: torch.cat(expert_features[expert_id], dim=0)
            for expert_id in [1, 2, 3]
        }
        pids_by_domain[domain_id] = pids
        
        print(f"  Expert features shape: {features_by_domain[domain_id][1].shape}")
        
        # 检查各expert特征是否不同
        f1 = features_by_domain[domain_id][1]
        f2 = features_by_domain[domain_id][2]
        f3 = features_by_domain[domain_id][3]
        diff_12 = (f1 - f2).abs().mean().item()
        diff_13 = (f1 - f3).abs().mean().item()
        
        print(f"  Feature diff: |E1-E2|={diff_12:.6f}, |E1-E3|={diff_13:.6f}")
    
    return features_by_domain, pids_by_domain


def compute_drift_vectors(features_by_domain):
    """
    计算population-level drift vectors
    
    对于每个domain d，计算该domain数据在不同expert下的均值差异
    drift_{i,j} = μ(E_i(X_d)) - μ(E_j(X_d))
    
    Returns:
        drift_vectors: tensor (num_pairs * num_domains, 2048)
    """
    drift_vectors = []
    drift_labels = []  # 记录每个drift来自哪个domain
    
    expert_pairs = [(1, 2), (1, 3), (2, 3)]
    
    print("\n=== Computing Drift Vectors ===")
    for domain_id in range(3):
        domain_feats = features_by_domain[domain_id]
        
        for (e_i, e_j) in expert_pairs:
            # 计算每个expert在该domain数据上的均值
            mu_i = domain_feats[e_i].mean(dim=0)  # (2048,)
            mu_j = domain_feats[e_j].mean(dim=0)  # (2048,)
            
            drift = mu_i - mu_j
            drift_norm = drift.norm().item()
            
            drift_vectors.append(drift)
            drift_labels.append(domain_id)
            
            print(f"  Domain {domain_id}, E{e_i}-E{e_j}: ||drift|| = {drift_norm:.4f}")
    
    drift_vectors = torch.stack(drift_vectors, dim=0)  # (9, 2048)
    print(f"\nTotal drift vectors: {drift_vectors.shape}")
    
    return drift_vectors, drift_labels


def experiment_1_rank_analysis(drift_vectors):
    """
    实验1: Drift subspace是否低秩？
    
    使用PCA分析drift vectors的eigenvalue分布
    如果前几个eigenvalue占主导，说明drift是低秩的
    """
    print("\n" + "="*60)
    print("Experiment 1: Is drift subspace low-rank?")
    print("="*60)
    
    drift_np = drift_vectors.numpy()
    
    # 检查是否全零
    total_norm = np.linalg.norm(drift_np)
    if total_norm < 1e-6:
        print("\n⚠ WARNING: All drift vectors are nearly zero!")
        print("This means experts produce identical features.")
        print("Cannot proceed with PCA analysis.")
        return None, None, 0
    
    # 中心化
    drift_centered = drift_np - drift_np.mean(axis=0)
    
    # SVD分析
    U, S, Vh = np.linalg.svd(drift_centered, full_matrices=False)
    
    # Eigenvalues (squared singular values)
    eigenvalues = S ** 2
    total_var = eigenvalues.sum()
    
    if total_var < 1e-10:
        print("\n⚠ Total variance is near zero. Cannot compute explained ratio.")
        return Vh, S, 0
    
    explained_ratio = eigenvalues / total_var
    cumulative_ratio = np.cumsum(explained_ratio)
    
    print("\nSingular values:", S[:min(9, len(S))])
    print("\nExplained variance ratio:")
    for i, (ratio, cum) in enumerate(zip(explained_ratio[:9], cumulative_ratio[:9])):
        print(f"  PC{i+1}: {ratio*100:.2f}% (cumulative: {cum*100:.2f}%)")
    
    # 有效秩 (threshold at 95% variance)
    effective_rank = np.searchsorted(cumulative_ratio, 0.95) + 1
    print(f"\nEffective rank (95% variance): {effective_rank}")
    
    # 结论
    if effective_rank <= 3:
        print("\n✓ Drift subspace is LOW-RANK! Only a few directions capture domain shift.")
    else:
        print("\n✗ Drift subspace is NOT low-rank. Domain shift is spread across many directions.")
    
    return Vh, S, effective_rank


def experiment_2_domain_classification(features_by_domain, drift_basis, top_k=3):
    """
    实验2: Δ是否编码domain信息？
    
    将所有样本投影到drift basis的前k个方向，然后用线性分类器预测domain
    如果准确率高，说明drift basis确实捕获了domain信息
    """
    print("\n" + "="*60)
    print(f"Experiment 2: Does drift basis encode domain info? (top {top_k} PCs)")
    print("="*60)
    
    if drift_basis is None:
        print("⚠ Skipping: no valid drift basis")
        return 0.333
    
    # 收集所有样本的expert特征
    all_features = []
    all_domains = []
    
    for domain_id in range(3):
        # 使用domain对应的expert特征（E1 for D0, E2 for D1, E3 for D2）
        expert_id = domain_id + 1
        feats = features_by_domain[domain_id][expert_id].numpy()
        all_features.append(feats)
        all_domains.extend([domain_id] * len(feats))
    
    all_features = np.vstack(all_features)  # (N, 2048)
    all_domains = np.array(all_domains)
    
    print(f"Total samples: {len(all_domains)}")
    print(f"Domain distribution: {np.bincount(all_domains)}")
    
    # 投影到drift basis
    actual_k = min(top_k, drift_basis.shape[0])
    top_basis = drift_basis[:actual_k]  # (top_k, 2048)
    projected = all_features @ top_basis.T  # (N, top_k)
    
    print(f"Projected shape: {projected.shape}")
    
    # 线性分类器
    clf = LogisticRegression(max_iter=1000, multi_class='multinomial')
    scores = cross_val_score(clf, projected, all_domains, cv=5, scoring='accuracy')
    
    mean_acc = scores.mean()
    std_acc = scores.std()
    
    print(f"\n5-fold CV accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    
    # 基线：随机猜测
    random_baseline = 1.0 / 3.0
    print(f"Random baseline: {random_baseline*100:.2f}%")
    
    if mean_acc > 0.7:
        print("\n✓ Drift basis STRONGLY encodes domain info!")
    elif mean_acc > 0.5:
        print("\n~ Drift basis moderately encodes domain info.")
    else:
        print("\n✗ Drift basis does NOT encode domain info well.")
    
    return mean_acc


def experiment_3_projection_reid(model, dataset, cfg, drift_basis, top_k=3):
    """
    实验3: 投影是否损害identity？
    
    将Agg特征投影到drift basis的正交补空间，评估ReID性能
    如果mAP下降不大，说明投影是安全的
    """
    print("\n" + "="*60)
    print(f"Experiment 3: Does orthogonal projection hurt ReID? (remove top {top_k} PCs)")
    print("="*60)
    
    transforms = build_transforms(cfg, is_train=False)
    
    # 使用query + gallery
    test_data = dataset.query + dataset.gallery
    test_dataset = ImageDataset(test_data, transforms)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)
    
    num_query = len(dataset.query)
    print(f"Query: {num_query}, Gallery: {len(dataset.gallery)}")
    
    # 提取原始Agg特征
    all_feats_original = []
    all_pids = []
    all_camids = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Extracting features"):
            imgs = batch[0].cuda()
            # batch: (img, pid, pid_global, camid, domain) - 5-tuple
            pids = batch[1].numpy()  # 使用pid (Market1501原始pid)
            camids = batch[3].numpy()  # ✅ 修复：camid是第4个元素
            
            all_pids.extend(pids)
            all_camids.extend(camids)
            
            # Forward through model (inference mode)
            x = (imgs - model.pixel_mean) / model.pixel_std
            
            # Forward Agg branch
            x_agg = model.base_agg(model.base(x, ids=4))
            feat_agg = model.gap(x_agg).view(x.size(0), -1)  # (B, 2048)
            
            # BN
            feat_agg_bn = model.bottleneck_agg(feat_agg)
            
            all_feats_original.append(feat_agg_bn.cpu())
    
    all_feats_original = torch.cat(all_feats_original, dim=0)
    all_pids = np.array(all_pids)
    all_camids = np.array(all_camids)
    
    print(f"Feature shape: {all_feats_original.shape}")
    print(f"PID range: {all_pids.min()}-{all_pids.max()}")
    print(f"Query PIDs unique: {len(np.unique(all_pids[:num_query]))}")
    print(f"Gallery PIDs unique: {len(np.unique(all_pids[num_query:]))}")
    
    # 评估函数
    def evaluate_reid(feats, pids, camids, num_query):
        """计算mAP和Rank-1"""
        from data.datasets.eval_reid import eval_func
        
        # L2 normalize
        feats = F.normalize(feats, dim=1, p=2)
        
        qf = feats[:num_query]
        gf = feats[num_query:]
        q_pids = pids[:num_query]
        g_pids = pids[num_query:]
        q_camids = camids[:num_query]
        g_camids = camids[num_query:]
        
        # 计算距离矩阵
        m, n = qf.shape[0], gf.shape[0]
        distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
                  torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
        distmat = distmat - 2 * torch.mm(qf, gf.t())
        distmat = distmat.numpy()
        
        cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
        return mAP, cmc[0]  # mAP, Rank-1
    
    # 评估原始特征
    mAP_orig, r1_orig = evaluate_reid(all_feats_original, all_pids, all_camids, num_query)
    print(f"\nOriginal Agg features:")
    print(f"  mAP: {mAP_orig*100:.2f}%, Rank-1: {r1_orig*100:.2f}%")
    
    # 如果有有效的drift basis，评估投影后特征
    if drift_basis is not None and top_k > 0:
        actual_k = min(top_k, drift_basis.shape[0])
        top_basis = drift_basis[:actual_k].T  # (2048, top_k)
        top_basis = torch.from_numpy(top_basis).float()
        projection_matrix = torch.eye(2048) - top_basis @ top_basis.T  # (2048, 2048)
        
        all_feats_projected = all_feats_original @ projection_matrix
        
        mAP_proj, r1_proj = evaluate_reid(all_feats_projected, all_pids, all_camids, num_query)
        print(f"\nProjected Agg features (drift orthogonal):")
        print(f"  mAP: {mAP_proj*100:.2f}%, Rank-1: {r1_proj*100:.2f}%")
        
        # 变化
        delta_mAP = mAP_proj - mAP_orig
        delta_r1 = r1_proj - r1_orig
        print(f"\nDelta:")
        print(f"  ΔmAP: {delta_mAP*100:+.2f}%, ΔRank-1: {delta_r1*100:+.2f}%")
        
        if delta_mAP > -0.01:
            print("\n✓ Projection does NOT hurt identity! Safe to use orthogonal constraint.")
        elif delta_mAP > -0.03:
            print("\n~ Projection has minor impact on identity. May still be useful.")
        else:
            print("\n✗ Projection HURTS identity significantly. Need to reconsider.")
    else:
        mAP_proj = mAP_orig
        print("\n⚠ Skipping projection evaluation: no valid drift basis")
    
    return mAP_orig, mAP_proj


def main():
    print("="*60)
    print("Δ-Orthogonal Constraint Verification Experiments")
    print("="*60)
    
    # 1. 加载模型
    model, cfg, dataset = load_model_and_config()
    
    # 1.5 检查BN统计量差异
    check_bn_statistics_difference(model)
    
    # 2. 提取expert特征
    features_by_domain, pids_by_domain = extract_expert_features_by_domain(
        model, dataset, cfg, max_samples_per_domain=2000
    )
    
    # 3. 计算drift vectors
    drift_vectors, drift_labels = compute_drift_vectors(features_by_domain)
    
    # 4. 实验1: 低秩分析
    drift_basis, singular_values, effective_rank = experiment_1_rank_analysis(drift_vectors)
    
    # 5. 实验2: Domain分类
    domain_acc = experiment_2_domain_classification(features_by_domain, drift_basis, top_k=3)
    
    # 6. 实验3: 投影ReID评估
    mAP_orig, mAP_proj = experiment_3_projection_reid(
        model, dataset, cfg, drift_basis, top_k=min(3, effective_rank) if effective_rank > 0 else 0
    )
    
    # 总结
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"1. Effective rank of drift subspace: {effective_rank}")
    print(f"2. Domain classification accuracy: {domain_acc*100:.2f}%")
    print(f"3. mAP change after projection: {(mAP_proj-mAP_orig)*100:+.2f}%")
    
    if effective_rank > 0 and effective_rank <= 3 and domain_acc > 0.7 and (mAP_proj - mAP_orig) > -0.02:
        print("\n✓✓✓ ALL THREE CONDITIONS MET! Δ-orthogonal constraint is viable!")
        print("Next step: Implement L_domain_suppress training loss")
    elif effective_rank == 0:
        print("\n⚠ CRITICAL: Experts produce identical features!")
        print("This suggests the model BN layers were not properly trained or saved.")
        print("Check: 1) checkpoint file integrity, 2) BN running statistics")
    else:
        print("\n⚠ Some conditions not met. Review results before proceeding.")


if __name__ == '__main__':
    main()