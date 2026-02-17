#!/usr/bin/env python3
"""
实验 D: EMD 权重靠谱吗？+ 逐样本 Oracle

D1: Oracle 全局最优 vs EMD
D2: EMD 权重分布分析
D3: EMD 权重方差
D4-a: 逐样本 Retrieval Oracle
D4-b: 逐样本 Feature Oracle

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/exp_D_gating.py
"""

import sys
import os
import numpy as np
sys.path.insert(0, '/root/reid-strong-baseline')
sys.path.insert(0, '/root/reid-strong-baseline/META_EXPERIMENTS')

from META_EXPERIMENTS.utils import (
    setup_logger, load_features,
    l2_normalize, evaluate,
    fuse_experts, fuse_experts_emd,
    generate_convex_weights, grid_search
)
from data.datasets.eval_reid import eval_func
from tqdm import tqdm


def per_query_ap(qf, gf, q_pid, g_pids, q_camid, g_camids):
    """计算单个 query 的 AP"""
    dist = np.sum((qf - gf) ** 2, axis=1)
    indices = np.argsort(dist)
    matches = (g_pids[indices] == q_pid).astype(np.int32)
    
    # 排除同 pid 同 camid
    remove = (g_pids[indices] == q_pid) & (g_camids[indices] == q_camid)
    keep = ~remove
    orig_cmc = matches[keep]
    
    if not np.any(orig_cmc):
        return None
    
    num_rel = orig_cmc.sum()
    tmp_cmc = orig_cmc.cumsum()
    tmp_cmc = np.array([x / (i + 1.) for i, x in enumerate(tmp_cmc)])
    tmp_cmc = tmp_cmc * orig_cmc
    ap = tmp_cmc.sum() / num_rel
    return ap


def main():
    logger = setup_logger('exp_D')
    
    logger.info("=" * 80)
    logger.info("实验 D: Gating 分析 + 逐样本 Oracle")
    logger.info("=" * 80)
    
    feats = load_features()
    e1, e2, e3, agg = feats['e1'], feats['e2'], feats['e3'], feats['agg']
    emd_w = feats['emd_weights']  # (N,3) 顺序 [E2,E3,E1]
    pids, camids = feats['pids'], feats['camids']
    nq = feats['num_query']
    
    g_pids = pids[nq:]
    g_camids = camids[nq:]
    
    logger.info(f"样本数: {len(e1)}, query={nq}, gallery={len(e1)-nq}")
    
    # ================================================================
    # D1: Oracle 全局最优 vs EMD
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[D1] Oracle 全局最优 vs EMD 逐样本")
    logger.info("=" * 60)
    
    # EMD 逐样本
    fused_emd = fuse_experts_emd(e1, e2, e3, emd_w)
    f_emd = l2_normalize(fused_emd)
    mAP_emd, r1_emd = evaluate(f_emd, nq, pids, camids)
    logger.info(f"  EMD 逐样本 (noBN): mAP={mAP_emd:.1%}, Rank-1={r1_emd:.1%}")
    
    # 全局凸组合搜索
    convex_w = generate_convex_weights(step=0.05)
    logger.info(f"  凸组合搜索 ({len(convex_w)} 组)...")
    best_w, best_mAP_oracle, best_r1_oracle, all_results = grid_search(
        e1, e2, e3, convex_w, nq, pids, camids, logger, "D1-Oracle")
    
    logger.info(f"  Oracle vs EMD: {(best_mAP_oracle - mAP_emd)*100:+.2f}% mAP")
    
    # ================================================================
    # D2: EMD 权重分布 vs Oracle 最优区域
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[D2] EMD 权重分布 vs Oracle 最优区域")
    logger.info("=" * 60)
    
    # EMD 权重统计 (顺序 [E2,E3,E1])
    emd_mean = emd_w.mean(axis=0)
    emd_std = emd_w.std(axis=0)
    logger.info(f"  EMD 均值: E2={emd_mean[0]:.4f}, E3={emd_mean[1]:.4f}, E1={emd_mean[2]:.4f}")
    logger.info(f"  EMD 标准差: E2={emd_std[0]:.4f}, E3={emd_std[1]:.4f}, E1={emd_std[2]:.4f}")
    
    # Oracle 最优权重 (w_e1, w_e2, w_e3)
    logger.info(f"  Oracle 最优: w_E1={best_w[0]:.2f}, w_E2={best_w[1]:.2f}, w_E3={best_w[2]:.2f}")
    
    # EMD 均值换成 (E1,E2,E3) 顺序来比较
    emd_as_e123 = (emd_mean[2], emd_mean[0], emd_mean[1])  # E1, E2, E3
    logger.info(f"  EMD 均值 (E1,E2,E3 顺序): ({emd_as_e123[0]:.4f}, {emd_as_e123[1]:.4f}, {emd_as_e123[2]:.4f})")
    
    dist_to_oracle = np.sqrt(sum((a - b) ** 2 for a, b in zip(emd_as_e123, best_w)))
    logger.info(f"  EMD均值 到 Oracle 的距离: {dist_to_oracle:.4f}")
    
    if dist_to_oracle < 0.15:
        logger.info("  → EMD 均值在 Oracle 附近，gating 方向大致正确")
    else:
        logger.info("  → EMD 均值偏离 Oracle，gating 可能失灵")
    
    # Top-10 性能区域
    results_sorted = sorted(all_results, key=lambda x: x[3], reverse=True)
    logger.info(f"\n  Top-10 权重组合:")
    for i, (w1, w2, w3, mAP, r1) in enumerate(results_sorted[:10]):
        logger.info(f"    #{i+1}: w=({w1:.2f},{w2:.2f},{w3:.2f}) mAP={mAP:.1%}")
    
    # ================================================================
    # D3: EMD 权重方差（是否在做逐样本自适应）
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[D3] EMD 权重方差分析")
    logger.info("=" * 60)
    
    logger.info(f"  E2(CSYSU)  std={emd_std[0]:.4f}  range=[{emd_w[:,0].min():.4f}, {emd_w[:,0].max():.4f}]")
    logger.info(f"  E3(CUHK03) std={emd_std[1]:.4f}  range=[{emd_w[:,1].min():.4f}, {emd_w[:,1].max():.4f}]")
    logger.info(f"  E1(MSMT)   std={emd_std[2]:.4f}  range=[{emd_w[:,2].min():.4f}, {emd_w[:,2].max():.4f}]")
    
    if emd_std.max() < 0.05:
        logger.info("  → EMD 权重方差极小，基本退化为固定权重，'逐样本自适应'名不副实")
    elif emd_std.max() < 0.10:
        logger.info("  → EMD 权重有一定变化，但幅度有限")
    else:
        logger.info("  → EMD 权重变化明显，逐样本自适应有一定程度的工作")
    

    # ================================================================
    # D4-a: 逐样本 Retrieval Oracle (优化版)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[D4-a] 逐样本 Retrieval Oracle (每个 query 单独搜最优权重)")
    logger.info("  凸组合 step=0.1 (66种组合) × 每个 query")
    logger.info("=" * 60)
    
    oracle_weights_coarse = generate_convex_weights(step=0.1)
    n_weights = len(oracle_weights_coarse)
    logger.info(f"  每个 query 搜索 {n_weights} 组权重")
    
    gf_e1 = e1[nq:]
    gf_e2 = e2[nq:]
    gf_e3 = e3[nq:]
    
    # 预分配: 每个 query 在每组权重下的 AP
    # shape: (nq, n_weights)
    all_aps = np.full((nq, n_weights), -1.0)
    
    # 外循环遍历权重（每组权重只算一次 gallery L2 归一化）
    for wi, (w_e1, w_e2, w_e3) in enumerate(tqdm(oracle_weights_coarse, desc="D4-a weights")):
        # gallery 融合 + 归一化（只算一次）
        gf = w_e1 * gf_e1 + w_e2 * gf_e2 + w_e3 * gf_e3
        gf_n = gf / (np.linalg.norm(gf, axis=1, keepdims=True) + 1e-12)
        
        # 所有 query 融合 + 归一化
        qf_all = w_e1 * e1[:nq] + w_e2 * e2[:nq] + w_e3 * e3[:nq]
        qf_all_n = qf_all / (np.linalg.norm(qf_all, axis=1, keepdims=True) + 1e-12)
        
        # 批量计算距离矩阵 (nq x n_gallery)
        distmat = np.sum(qf_all_n ** 2, axis=1, keepdims=True) + \
                  np.sum(gf_n ** 2, axis=1, keepdims=True).T - \
                  2 * qf_all_n @ gf_n.T
        
        # 逐 query 计算 AP
        indices = np.argsort(distmat, axis=1)
        for qi in range(nq):
            q_pid = pids[qi]
            q_camid = camids[qi]
            order = indices[qi]
            matches = (g_pids[order] == q_pid).astype(np.int32)
            remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
            keep = ~remove
            orig_cmc = matches[keep]
            
            if not np.any(orig_cmc):
                continue
            
            num_rel = orig_cmc.sum()
            tmp_cmc = orig_cmc.cumsum()
            tmp_cmc = np.array([x / (i + 1.) for i, x in enumerate(tmp_cmc)])
            tmp_cmc = tmp_cmc * orig_cmc
            ap = tmp_cmc.sum() / num_rel
            all_aps[qi, wi] = ap
    
    # 每个 query 取最优权重
    local_best_wi = np.argmax(all_aps, axis=1)
    local_aps = []
    local_best_weights = []
    for qi in range(nq):
        wi = local_best_wi[qi]
        ap = all_aps[qi, wi]
        if ap >= 0:
            local_aps.append(ap)
            local_best_weights.append(oracle_weights_coarse[wi])
    
    local_oracle_mAP = np.mean(local_aps)
    logger.info(f"  逐样本 Retrieval Oracle mAP: {local_oracle_mAP:.1%}")
    logger.info(f"  vs Global Oracle:  {(local_oracle_mAP - best_mAP_oracle)*100:+.2f}%")
    logger.info(f"  vs EMD:            {(local_oracle_mAP - mAP_emd)*100:+.2f}%")
    
    local_best_weights = np.array(local_best_weights)
    logger.info(f"\n  逐样本最优权重分布:")
    logger.info(f"    E1: mean={local_best_weights[:,0].mean():.3f} std={local_best_weights[:,0].std():.3f}")
    logger.info(f"    E2: mean={local_best_weights[:,1].mean():.3f} std={local_best_weights[:,1].std():.3f}")
    logger.info(f"    E3: mean={local_best_weights[:,2].mean():.3f} std={local_best_weights[:,2].std():.3f}")

    # ================================================================
    # D4-b: 逐样本 Feature Oracle (最大化正样本余弦相似度)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[D4-b] 逐样本 Feature Oracle (最大化正样本余弦相似度)")
    logger.info("=" * 60)
    
    feat_oracle_sims = []
    feat_emd_sims = []
    
    for qi in tqdm(range(nq), desc="D4-b FeatOracle"):
        q_pid = pids[qi]
        q_camid = camids[qi]
        
        # 找到正样本 (同 pid, 不同 camid)
        pos_mask = (g_pids == q_pid) & (g_camids != q_camid)
        if pos_mask.sum() == 0:
            continue
        
        qf_e1 = e1[qi]
        qf_e2 = e2[qi]
        qf_e3 = e3[qi]
        
        best_sim = -999
        
        for w_e1, w_e2, w_e3 in oracle_weights_coarse:
            qf = w_e1 * qf_e1 + w_e2 * qf_e2 + w_e3 * qf_e3
            gf = w_e1 * gf_e1[pos_mask] + w_e2 * gf_e2[pos_mask] + w_e3 * gf_e3[pos_mask]
            
            qf_n = qf / (np.linalg.norm(qf) + 1e-12)
            gf_n = gf / (np.linalg.norm(gf, axis=1, keepdims=True) + 1e-12)
            
            avg_sim = (qf_n @ gf_n.T).mean()
            if avg_sim > best_sim:
                best_sim = avg_sim
        
        feat_oracle_sims.append(best_sim)
        
        # EMD 的正样本相似度
        emd_qi = emd_w[qi]  # [E2,E3,E1]
        qf_emd = emd_qi[2] * qf_e1 + emd_qi[0] * qf_e2 + emd_qi[1] * qf_e3
        gf_emd = emd_qi[2] * gf_e1[pos_mask] + emd_qi[0] * gf_e2[pos_mask] + emd_qi[1] * gf_e3[pos_mask]
        qf_emd_n = qf_emd / (np.linalg.norm(qf_emd) + 1e-12)
        gf_emd_n = gf_emd / (np.linalg.norm(gf_emd, axis=1, keepdims=True) + 1e-12)
        emd_sim = (qf_emd_n @ gf_emd_n.T).mean()
        feat_emd_sims.append(emd_sim)
    
    feat_oracle_mean = np.mean(feat_oracle_sims)
    feat_emd_mean = np.mean(feat_emd_sims)
    
    logger.info(f"  Feature Oracle 平均正样本 cosine: {feat_oracle_mean:.4f}")
    logger.info(f"  EMD         平均正样本 cosine: {feat_emd_mean:.4f}")
    logger.info(f"  差距: {feat_oracle_mean - feat_emd_mean:+.4f}")
    
    trend_consistent = (local_oracle_mAP > mAP_emd) == (feat_oracle_mean > feat_emd_mean)
    logger.info(f"  Retrieval Oracle 与 Feature Oracle 趋势一致: {trend_consistent}")
    
    # ================================================================
    # 总结
    # ================================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验 D 总结")
    logger.info("=" * 80)
    logger.info(f"  D1  Oracle全局 vs EMD:       {(best_mAP_oracle - mAP_emd)*100:+.2f}%")
    logger.info(f"  D2  EMD均值到Oracle距离:     {dist_to_oracle:.4f}")
    logger.info(f"  D3  EMD权重最大std:          {emd_std.max():.4f}")
    logger.info(f"  D4a 逐样本Oracle mAP:        {local_oracle_mAP:.1%}")
    logger.info(f"      vs Global Oracle:         {(local_oracle_mAP - best_mAP_oracle)*100:+.2f}%")
    logger.info(f"      vs EMD:                   {(local_oracle_mAP - mAP_emd)*100:+.2f}%")
    logger.info(f"  D4b Feature Oracle cosine:    {feat_oracle_mean:.4f} vs EMD {feat_emd_mean:.4f}")
    logger.info("")
    
    gap_local_global = (local_oracle_mAP - best_mAP_oracle) * 100
    if gap_local_global > 3:
        logger.info("  → Local >> Global: 逐样本自适应有空间，值得做更好的 gating")
    elif gap_local_global > 1:
        logger.info("  → Local > Global: 逐样本自适应有一定空间")
    else:
        logger.info("  → Local ≈ Global: 即使完美 gating 也没用，Expert 冗余是根本问题")
    
    logger.info("=" * 80)


if __name__ == '__main__':
    main()