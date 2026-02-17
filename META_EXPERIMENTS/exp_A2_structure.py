#!/usr/bin/env python3
"""
实验 A2: 特征结构分析（PCA + 判别力指标）

分析内容:
1. PCA 有效维度 (Participation Ratio)
2. Fisher 判别比率 (FDR)
3. Cross-camera FDR
4. 线性可预测性 (R²) —— 冗余的直接证据

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/exp_A2_structure.py
"""

import sys
import os
import numpy as np
sys.path.insert(0, '/root/reid-strong-baseline')
sys.path.insert(0, '/root/reid-strong-baseline/META_EXPERIMENTS')

from META_EXPERIMENTS.utils import (
    setup_logger, load_features,
    l2_normalize, fuse_experts
)


def participation_ratio(feats, logger=None, name=""):
    """PCA 有效维度 (Participation Ratio)
    r_eff = (sum(lambda_i))^2 / sum(lambda_i^2)
    """
    # 中心化
    feats_c = feats - feats.mean(axis=0)
    # 协方差矩阵的特征值 (用 SVD 更高效)
    _, s, _ = np.linalg.svd(feats_c, full_matrices=False)
    eigenvalues = s ** 2 / (len(feats) - 1)
    
    r_eff = (eigenvalues.sum()) ** 2 / (eigenvalues ** 2).sum()
    
    # 95% 方差需要多少成分
    cumvar = np.cumsum(eigenvalues) / eigenvalues.sum()
    n95 = np.searchsorted(cumvar, 0.95) + 1
    
    # 前10成分累计方差
    top10_var = eigenvalues[:10].sum() / eigenvalues.sum()
    
    if logger:
        logger.info(f"  {name:25s}: r_eff={r_eff:.1f}, 95%成分数={n95}, 前10成分={top10_var:.1%}")
    
    return r_eff, n95, top10_var


def fisher_discriminant_ratio(feats, labels, logger=None, name=""):
    """Fisher 判别比率: FDR = Tr(S_b) / Tr(S_w)"""
    unique_labels = np.unique(labels)
    D = feats.shape[1]
    
    global_mean = feats.mean(axis=0)
    
    S_w_trace = 0.0
    S_b_trace = 0.0
    
    for label in unique_labels:
        mask = labels == label
        n_k = mask.sum()
        if n_k < 2:
            continue
        feats_k = feats[mask]
        mean_k = feats_k.mean(axis=0)
        
        # within-class scatter: sum_i (x_i - mu_k)^2
        diff = feats_k - mean_k
        S_w_trace += np.sum(diff ** 2)
        
        # between-class scatter: n_k * (mu_k - mu)^2
        diff_b = mean_k - global_mean
        S_b_trace += n_k * np.sum(diff_b ** 2)
    
    fdr = S_b_trace / (S_w_trace + 1e-12)
    
    if logger:
        logger.info(f"  {name:25s}: FDR={fdr:.4f}")
    
    return fdr


def cross_camera_fdr(feats, pids, camids, logger=None, name=""):
    """Cross-camera FDR: 只算跨相机的 within-class scatter"""
    unique_pids = np.unique(pids)
    global_mean = feats.mean(axis=0)
    
    S_w_cross_trace = 0.0
    S_b_trace = 0.0
    n_cross_pairs = 0
    
    for pid in unique_pids:
        mask = pids == pid
        n_k = mask.sum()
        if n_k < 2:
            continue
        
        feats_k = feats[mask]
        camids_k = camids[mask]
        mean_k = feats_k.mean(axis=0)
        
        # between-class scatter (same as normal FDR)
        diff_b = mean_k - global_mean
        S_b_trace += n_k * np.sum(diff_b ** 2)
        
        # cross-camera within-class scatter
        unique_cams = np.unique(camids_k)
        if len(unique_cams) < 2:
            # 所有图片来自同一相机，跳过
            continue
        
        for i in range(len(feats_k)):
            for j in range(i + 1, len(feats_k)):
                if camids_k[i] != camids_k[j]:  # 跨相机对
                    diff = feats_k[i] - feats_k[j]
                    S_w_cross_trace += np.sum(diff ** 2)
                    n_cross_pairs += 1
    
    # 归一化
    if n_cross_pairs > 0:
        S_w_cross_trace /= n_cross_pairs
    
    ccfdr = S_b_trace / (S_w_cross_trace * len(feats) + 1e-12)
    
    if logger:
        logger.info(f"  {name:25s}: ccFDR={ccfdr:.4f}  (cross-cam pairs: {n_cross_pairs})")
    
    return ccfdr


def linear_predictability(feat_agg, feat_target, logger=None, name=""):
    """线性可预测性: R²(Agg → Target)
    用 Agg 特征做 Ridge 回归预测 Target 特征
    """
    from sklearn.linear_model import Ridge
    
    # 为了速度，使用子采样（如果样本太多）
    n = min(5000, len(feat_agg))
    idx = np.random.choice(len(feat_agg), n, replace=False)
    
    X = feat_agg[idx]
    Y = feat_target[idx]
    
    reg = Ridge(alpha=1.0)
    reg.fit(X, Y)
    r2 = reg.score(X, Y)
    
    if logger:
        logger.info(f"  {name:25s}: R²={r2:.4f}")
    
    return r2


def main():
    logger = setup_logger('exp_A2')
    
    logger.info("=" * 80)
    logger.info("实验 A2: 特征结构分析")
    logger.info("=" * 80)
    
    feats = load_features()
    e1, e2, e3, agg = feats['e1'], feats['e2'], feats['e3'], feats['agg']
    emd_w = feats['emd_weights']
    pids, camids = feats['pids'], feats['camids']
    nq = feats['num_query']
    
    # 为了速度，用子集做 PCA/FDR（全集太慢）
    # 使用 gallery 部分（更有代表性）
    n_sub = min(8000, len(e1) - nq)
    idx = np.arange(nq, nq + n_sub)  # gallery 前 n_sub 个
    
    # 凸组合最优融合（A1-c 的结果，这里用等权近似，实际应用 A1-c 最优权重）
    # 先做等权融合
    fused_avg = fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3)
    
    # EMD融合
    fused_emd = (emd_w[:, 0:1] * e2 + emd_w[:, 1:2] * e3 + emd_w[:, 2:3] * e1)
    
    all_feats = {
        'Agg': agg,
        'Expert1 (MSMT)': e1,
        'Expert2 (CSYSU)': e2,
        'Expert3 (CUHK03)': e3,
        'Expert 等权融合': fused_avg,
        'Expert EMD融合': fused_emd,
    }
    
    # ================================================================
    # 1. PCA 有效维度
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A2-1] PCA 有效维度 (Participation Ratio)")
    logger.info("=" * 60)
    
    for name, feat in all_feats.items():
        participation_ratio(feat[idx], logger, name)
    
    # ================================================================
    # 2. Fisher 判别比率
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A2-2] Fisher 判别比率 (FDR)")
    logger.info("=" * 60)
    
    pids_sub = pids[idx]
    camids_sub = camids[idx]
    
    for name, feat in all_feats.items():
        fisher_discriminant_ratio(feat[idx], pids_sub, logger, name)
    
    # ================================================================
    # 3. Cross-camera FDR
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A2-3] Cross-camera FDR")
    logger.info("  (只看跨相机的 within-class scatter，更能反映 ReID 真实难度)")
    logger.info("=" * 60)
    
    # cross-camera FDR 比较慢，用更小子集
    n_cc = min(4000, n_sub)
    idx_cc = idx[:n_cc]
    
    for name, feat in all_feats.items():
        cross_camera_fdr(feat[idx_cc], pids[idx_cc], camids[idx_cc], logger, name)
    
    # ================================================================
    # 4. 线性可预测性 R²
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A2-4] 线性可预测性 R² (Agg → Expert)")
    logger.info("  R² > 0.9 → Expert ≈ Agg 的线性变换，冗余坐实")
    logger.info("=" * 60)
    
    np.random.seed(42)
    
    linear_predictability(agg, fused_avg, logger, "Agg → Expert等权融合")
    linear_predictability(agg, fused_emd, logger, "Agg → Expert_EMD融合")
    linear_predictability(agg, e1, logger, "Agg → Expert1(MSMT)")
    linear_predictability(agg, e2, logger, "Agg → Expert2(CSYSU)")
    linear_predictability(agg, e3, logger, "Agg → Expert3(CUHK03)")
    
    # ================================================================
    # 5. 特征相似度分析
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A2-5] 特征余弦相似度 (L2归一化后)")
    logger.info("=" * 60)
    
    from numpy.linalg import norm
    
    feat_names = ['Agg', 'E1', 'E2', 'E3', 'Fused_avg']
    feat_list = [agg, e1, e2, e3, fused_avg]
    
    n_sim = min(3000, len(agg))
    normed = []
    for f in feat_list:
        fn = f[:n_sim] / (norm(f[:n_sim], axis=1, keepdims=True) + 1e-12)
        normed.append(fn)
    
    logger.info(f"  {'':10s}" + "".join(f"{n:>12s}" for n in feat_names))
    for i, name_i in enumerate(feat_names):
        row = f"  {name_i:10s}"
        for j, name_j in enumerate(feat_names):
            cos = (normed[i] * normed[j]).sum(1).mean()
            row += f"{cos:>12.4f}"
        logger.info(row)
    
    # ================================================================
    # 总结
    # ================================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验 A2 总结")
    logger.info("=" * 80)
    logger.info("查看上述各指标，主要看：")
    logger.info("  1. Expert r_eff 是否远低于 Agg → collapse?")
    logger.info("  2. Expert FDR 是否远低于 Agg → 判别力不足?")
    logger.info("  3. R² > 0.9 → Expert ≈ Agg 线性变换 → 冗余坐实")
    logger.info("  4. ccFDR(Expert) << FDR(Expert) → Expert collapse 与 camera bias 有关")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
