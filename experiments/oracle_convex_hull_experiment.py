#!/usr/bin/env python3
# encoding: utf-8
"""
Oracle实验：验证凸包限制是否真实存在

实验设计：
1. 提取3个Expert的GAP特征（BN前）
2. 网格搜索最优融合权重：
   - Convex: w_k >= 0, sum=1 (凸组合)
   - Affine: sum=1, 可负 (仿射组合)
   - Free: 无约束
3. 对比各约束下的最优mAP
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import argparse

sys.path.append('/root/reid-strong-baseline')

from config import cfg
from data import make_data_loader
from modeling import build_model
from data.datasets.eval_reid import eval_func


class OracleConvexHullExperiment:
    """Oracle实验：搜索最优融合权重"""
    
    def __init__(self, cfg, model_path, device='cuda'):
        self.cfg = cfg
        self.device = device
        
        # 加载数据
        print("=" * 80)
        print("Loading Market1501 dataset...")
        _, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
        self.val_loader = val_loader
        self.num_query = num_query
        
        # 加载模型
        print(f"Loading model from {model_path}...")
        self.model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
        self.model.load_param(model_path)
        self.model.to(device)
        self.model.eval()
        
        print(f"Dataset: {len(val_loader.dataset)} images ({num_query} query)")
        print("=" * 80)
        
    def extract_expert_features(self):
        """
        提取每个样本的Expert特征（GAP后，BN前）
        
        返回：
        - feats_e1, feats_e2, feats_e3: (N, 2048) - 各Expert的GAP特征
        - feats_agg: (N, 2048) - Aggregation的GAP特征
        - emd_weights: (N, 3) - 当前模型的EMD-softmax权重
        - pids, camids: 标签
        """
        print("\n[Step 1] Extracting expert features (before BN)...")
        
        feats_e1_list, feats_e2_list, feats_e3_list = [], [], []
        feats_agg_list = []
        emd_weights_list = []
        pids_list, camids_list = [], []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Extracting features"):
                imgs, pids, camids = batch
                imgs = imgs.to(self.device)
                batch_size = imgs.size(0)
                
                # 手动复现inference流程，提取中间特征
                # 输入归一化
                x = (imgs - self.model.pixel_mean) / self.model.pixel_std
                
                # Forward 3个Experts
                x_expert1 = self.model.base(x, ids=1)
                self.model.get_in_expert_list(1)
                
                x_expert2 = self.model.base(x, ids=2)
                self.model.get_in_expert_list(2)
                
                x_expert3 = self.model.base(x, ids=3)
                self.model.get_in_expert_list(3)
                
                # Forward Aggregation
                x_agg = self.model.base_agg(self.model.base(x, ids=4))
                
                # 收集BN统计量（用于EMD计算）
                self.model.get_bn_list()
                
                # 计算EMD权重（当前模型的baseline）
                EMD_expert1 = self.model._calculate_emd_distance_training(1)  # (N, 53)
                EMD_expert2 = self.model._calculate_emd_distance_training(2)
                EMD_expert3 = self.model._calculate_emd_distance_training(3)
                
                n1 = EMD_expert2.sum(-1, keepdim=True)  # (N, 1)
                n2 = EMD_expert3.sum(-1, keepdim=True)
                n3 = EMD_expert1.sum(-1, keepdim=True)
                emd_weights = F.softmax(torch.cat((n1, n2, n3), dim=-1), dim=-1)  # (N, 3)
                
                # GAP提取特征（BN前）
                feat_e1 = self.model.gap(x_expert1).view(batch_size, -1)  # (N, 2048)
                feat_e2 = self.model.gap(x_expert2).view(batch_size, -1)
                feat_e3 = self.model.gap(x_expert3).view(batch_size, -1)
                feat_agg = self.model.gap(x_agg).view(batch_size, -1)
                
                # 保存
                feats_e1_list.append(feat_e1.cpu())
                feats_e2_list.append(feat_e2.cpu())
                feats_e3_list.append(feat_e3.cpu())
                feats_agg_list.append(feat_agg.cpu())
                emd_weights_list.append(emd_weights.cpu())
                pids_list.extend(np.asarray(pids))
                camids_list.extend(np.asarray(camids))
        
        # 拼接所有batch
        feats_e1 = torch.cat(feats_e1_list, dim=0)  # (N, 2048)
        feats_e2 = torch.cat(feats_e2_list, dim=0)
        feats_e3 = torch.cat(feats_e3_list, dim=0)
        feats_agg = torch.cat(feats_agg_list, dim=0)
        emd_weights = torch.cat(emd_weights_list, dim=0)  # (N, 3)
        pids = np.asarray(pids_list)
        camids = np.asarray(camids_list)
        
        print(f"✓ Extracted {feats_e1.shape[0]} samples")
        print(f"  Expert features shape: {feats_e1.shape}")
        print(f"  EMD weights shape: {emd_weights.shape}")
        
        return feats_e1, feats_e2, feats_e3, feats_agg, emd_weights, pids, camids
    
    def evaluate_weights_fast(self, weights, feats_e1, feats_e2, feats_e3, feats_agg, 
                             pids, camids, use_agg=False):
        """
        批量评估多组权重的mAP（优化版）
        
        Args:
            weights: (K, 3) - K组权重
            feats_e1/e2/e3: Expert特征 (N, 2048)
            feats_agg: Aggregation特征 (N, 2048)
            use_agg: 是否concat feat_agg
        
        Returns:
            mAPs: (K,) - 各权重的mAP
            rank1s: (K,) - 各权重的rank-1
        """
        K = weights.shape[0]
        mAPs = np.zeros(K)
        rank1s = np.zeros(K)
        
        # 预先归一化Expert特征（节省计算）
        feats_e1_norm = F.normalize(feats_e1, p=2, dim=1)
        feats_e2_norm = F.normalize(feats_e2, p=2, dim=1)
        feats_e3_norm = F.normalize(feats_e3, p=2, dim=1)
        if use_agg:
            feats_agg_norm = F.normalize(feats_agg, p=2, dim=1)
        
        for k in range(K):
            w1, w2, w3 = weights[k]
            
            # 融合Expert特征
            feats_fused = w1 * feats_e1_norm + w2 * feats_e2_norm + w3 * feats_e3_norm
            
            # 是否拼接agg
            if use_agg:
                feats = torch.cat([feats_fused, feats_agg_norm], dim=1)
            else:
                feats = feats_fused
            
            # L2归一化
            feats = F.normalize(feats, p=2, dim=1)
            
            # 分离query和gallery
            qf = feats[:self.num_query]
            gf = feats[self.num_query:]
            q_pids = pids[:self.num_query]
            g_pids = pids[self.num_query:]
            q_camids = camids[:self.num_query]
            g_camids = camids[self.num_query:]
            
            # 计算距离矩阵
            m, n = qf.shape[0], gf.shape[0]
            distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
                      torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
            distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
            distmat = distmat.cpu().numpy()
            
            # 评估
            cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
            mAPs[k] = mAP
            rank1s[k] = cmc[0]
        
        return mAPs, rank1s
    
    def grid_search_convex(self, feats_e1, feats_e2, feats_e3, feats_agg, 
                          pids, camids, step=0.1, use_agg=False):
        """
        网格搜索凸组合空间: w_k >= 0, sum(w) = 1
        
        Args:
            step: 网格步长
        """
        print(f"\n[Step 2] Grid search in CONVEX space (step={step})...")
        
        # 生成所有权重组合
        w1_range = np.arange(0, 1 + step, step)
        w2_range = np.arange(0, 1 + step, step)
        
        weights_list = []
        for w1 in w1_range:
            for w2 in w2_range:
                w3 = 1 - w1 - w2
                if w3 < -1e-6 or w3 > 1 + 1e-6:  # 违反约束
                    continue
                w3 = max(0, min(1, w3))  # clip to [0,1]
                weights_list.append([w1, w2, w3])
        
        weights = np.array(weights_list)  # (K, 3)
        print(f"  Total {len(weights)} weight combinations to evaluate")
        
        # 批量评估
        weights_tensor = torch.from_numpy(weights).float()
        mAPs, rank1s = self.evaluate_weights_fast(weights_tensor, feats_e1, feats_e2, feats_e3, 
                                                  feats_agg, pids, camids, use_agg)
        
        # 找最优
        best_idx = np.argmax(mAPs)
        best_weights = tuple(weights[best_idx])
        best_mAP = mAPs[best_idx]
        best_rank1 = rank1s[best_idx]
        
        print(f"✓ Convex Best: w=[{best_weights[0]:.3f}, {best_weights[1]:.3f}, {best_weights[2]:.3f}], "
              f"mAP={best_mAP:.1%}, Rank-1={best_rank1:.1%}")
        
        return best_weights, best_mAP, best_rank1


def main():
    parser = argparse.ArgumentParser(description="Oracle Convex Hull Experiment")
    parser.add_argument('--model', type=str, default='/root/reid-strong-baseline/resnet50_model_110.pth',
                       help='Path to trained model')
    parser.add_argument('--config', type=str, default='/root/reid-strong-baseline/configs/meta_multi_expert.yml',
                       help='Config file')
    parser.add_argument('--step', type=float, default=0.1, help='Grid search step size')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()
    
    # 加载配置
    cfg.merge_from_file(args.config)
    cfg.MODEL.DEVICE = args.device
    cfg.freeze()
    
    # 运行实验
    exp = OracleConvexHullExperiment(cfg, args.model, args.device)
    
    # 提取特征
    feats_e1, feats_e2, feats_e3, feats_agg, emd_weights, pids, camids = exp.extract_expert_features()
    
    # 评估EMD baseline
    print("\n[Baseline] Evaluating EMD-softmax weights...")
    avg_emd_weights = emd_weights.mean(dim=0)
    print(f"  Average EMD weights: [{avg_emd_weights[0]:.3f}, {avg_emd_weights[1]:.3f}, {avg_emd_weights[2]:.3f}]")
    
    weights_baseline = avg_emd_weights.unsqueeze(0)  # (1, 3)
    baseline_mAPs, baseline_rank1s = exp.evaluate_weights_fast(
        weights_baseline, feats_e1, feats_e2, feats_e3, feats_agg, pids, camids, use_agg=False
    )
    baseline_mAP, baseline_rank1 = baseline_mAPs[0], baseline_rank1s[0]
    print(f"  EMD Baseline (feat_final only): mAP={baseline_mAP:.1%}, Rank-1={baseline_rank1:.1%}")
    
    # Convex搜索
    best_convex_weights, best_convex_mAP, best_convex_rank1 = exp.grid_search_convex(
        feats_e1, feats_e2, feats_e3, feats_agg, pids, camids, step=args.step, use_agg=False
    )
    
    # 总结
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY (feat_final only, without BN)")
    print("=" * 80)
    print(f"EMD Baseline:    mAP={baseline_mAP:.1%}, Rank-1={baseline_rank1:.1%}")
    print(f"Convex Optimal:  mAP={best_convex_mAP:.1%}, Rank-1={best_convex_rank1:.1%}")
    print(f"  Weights: [{best_convex_weights[0]:.3f}, {best_convex_weights[1]:.3f}, {best_convex_weights[2]:.3f}]")
    print(f"Improvement: +{(best_convex_mAP - baseline_mAP)*100:.2f}% mAP")
    print("=" * 80)


if __name__ == '__main__':
    main()
