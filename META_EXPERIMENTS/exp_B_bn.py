#!/usr/bin/env python3
"""
实验 B1: 直接用训练时的 BN (可能不匹配)
实验 B2: BN 重新校准 (matched-BN) ⭐ 最关键的实验

B2 核心：对每组融合权重，用 gallery 特征重新估算 BN 的均值/方差，
但保留训练时学到的 gamma/beta。

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/exp_B_bn.py
"""

import sys
import os
import copy
import numpy as np
import torch
sys.path.insert(0, '/root/reid-strong-baseline')
sys.path.insert(0, '/root/reid-strong-baseline/META_EXPERIMENTS')

from META_EXPERIMENTS.utils import (
    setup_logger, load_features, load_bn_params, load_bn_modules,
    l2_normalize, apply_bn_numpy, apply_bn_module, recalibrate_bn, evaluate,
    fuse_experts, fuse_experts_emd,
    generate_convex_weights, generate_affine_weights
)
from tqdm import tqdm


def grid_search_with_bn(feats_e1, feats_e2, feats_e3, weights_grid,
                         bn_apply_fn, num_query, pids, camids,
                         logger=None, desc="Search"):
    """网格搜索 + BN 处理"""
    best_mAP = 0
    best_w = None
    best_r1 = 0
    
    for w_e1, w_e2, w_e3 in tqdm(weights_grid, desc=desc):
        fused = fuse_experts(feats_e1, feats_e2, feats_e3, w_e1, w_e2, w_e3)
        fused_bn = bn_apply_fn(fused)
        fused_norm = l2_normalize(fused_bn)
        mAP, r1 = evaluate(fused_norm, num_query, pids, camids)
        
        if mAP > best_mAP:
            best_mAP = mAP
            best_w = (w_e1, w_e2, w_e3)
            best_r1 = r1
    
    if logger:
        logger.info(f"  {desc} 最优: w_E1={best_w[0]:.2f}, w_E2={best_w[1]:.2f}, w_E3={best_w[2]:.2f}")
        logger.info(f"  mAP={best_mAP:.1%}, Rank-1={best_r1:.1%}")
    
    return best_w, best_mAP, best_r1


def grid_search_matched_bn(feats_e1, feats_e2, feats_e3, weights_grid,
                            bn_module_template, num_query, pids, camids,
                            logger=None, desc="MatchedBN"):
    """网格搜索 + matched-BN (每组权重重新校准)"""
    best_mAP = 0
    best_w = None
    best_r1 = 0
    
    for w_e1, w_e2, w_e3 in tqdm(weights_grid, desc=desc):
        fused = fuse_experts(feats_e1, feats_e2, feats_e3, w_e1, w_e2, w_e3)
        
        # ⭐ 关键：用 gallery 部分重新校准 BN
        gallery_feats = fused[num_query:]
        bn_calibrated = recalibrate_bn(bn_module_template, gallery_feats)
        
        # 对所有样本 (query + gallery) 应用校准后的 BN
        fused_bn = apply_bn_module(fused, bn_calibrated)
        fused_norm = l2_normalize(fused_bn)
        mAP, r1 = evaluate(fused_norm, num_query, pids, camids)
        
        if mAP > best_mAP:
            best_mAP = mAP
            best_w = (w_e1, w_e2, w_e3)
            best_r1 = r1
    
    if logger:
        logger.info(f"  {desc} 最优: w_E1={best_w[0]:.2f}, w_E2={best_w[1]:.2f}, w_E3={best_w[2]:.2f}")
        logger.info(f"  mAP={best_mAP:.1%}, Rank-1={best_r1:.1%}")
    
    return best_w, best_mAP, best_r1


def main():
    logger = setup_logger('exp_B')
    
    logger.info("=" * 80)
    logger.info("实验 B1: 原始 BN + B2: matched-BN 重校准")
    logger.info("=" * 80)
    
    # 加载数据
    feats = load_features()
    bn_params = load_bn_params()
    bn_modules = load_bn_modules()
    
    e1, e2, e3, agg = feats['e1'], feats['e2'], feats['e3'], feats['agg']
    emd_w = feats['emd_weights']
    pids, camids = feats['pids'], feats['camids']
    nq = feats['num_query']
    
    logger.info(f"样本数: {len(e1)}, query={nq}, gallery={len(e1)-nq}")
    
    # Agg BN 基线
    agg_bn = apply_bn_numpy(agg, bn_params['bottleneck_agg'])
    agg_bn_norm = l2_normalize(agg_bn)
    mAP_agg_bn, r1_agg_bn = evaluate(agg_bn_norm, nq, pids, camids)
    logger.info(f"\n[基线] Agg(BN): mAP={mAP_agg_bn:.1%}, Rank-1={r1_agg_bn:.1%}")
    
    # ================================================================
    # B1: 原始 BN (bottleneck_f_final_test)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[B1] 原始 BN (用 bottleneck_f_final_test 的训练时统计量)")
    logger.info("=" * 60)
    
    bn_final_test_params = bn_params['bottleneck_f_final_test']
    bn_apply_original = lambda feats: apply_bn_numpy(feats, bn_final_test_params)
    
    # B1-a: 等权 + 原始 BN
    fused_avg = fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3)
    fused_avg_bn = bn_apply_original(fused_avg)
    f = l2_normalize(fused_avg_bn)
    mAP_b1a, r1_b1a = evaluate(f, nq, pids, camids)
    logger.info(f"  B1-a 等权 + BN:          mAP={mAP_b1a:.1%}, Rank-1={r1_b1a:.1%}")
    
    # B1-b: 凸组合粗搜 + 原始 BN
    convex_w_coarse = generate_convex_weights(step=0.1)
    logger.info(f"\n  B1-b 凸组合搜索 + 原始 BN (step=0.1, {len(convex_w_coarse)} 组)")
    best_w_b1b, best_mAP_b1b, best_r1_b1b = grid_search_with_bn(
        e1, e2, e3, convex_w_coarse, bn_apply_original, nq, pids, camids,
        logger, "B1-b Convex+BN")
    
    # B1-c: B1-b 最优 + Agg concat
    fused_best = fuse_experts(e1, e2, e3, *best_w_b1b)
    fused_best_bn = bn_apply_original(fused_best)
    concat_b1c = np.concatenate([fused_best_bn, agg_bn], axis=1)
    f = l2_normalize(concat_b1c)
    mAP_b1c, r1_b1c = evaluate(f, nq, pids, camids)
    logger.info(f"\n  B1-c concat(B1-b, AggBN): mAP={mAP_b1c:.1%}, Rank-1={r1_b1c:.1%}")
    
    # ================================================================
    # B2: matched-BN (重新校准) ⭐
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[B2] matched-BN (每组权重用 gallery 重新校准 BN)")
    logger.info("  保留学到的 gamma/beta，只重新估算 running_mean/running_var")
    logger.info("=" * 60)
    
    # 使用 bottleneck_f_final_test 的 gamma/beta 作为模板
    bn_template = bn_modules['bottleneck_f_final_test']
    
    # B2-a: 凸组合粗搜 + matched-BN (step=0.1)
    logger.info(f"\n  B2-a 凸组合粗搜 + matched-BN (step=0.1, {len(convex_w_coarse)} 组)")
    best_w_b2a, best_mAP_b2a, best_r1_b2a = grid_search_matched_bn(
        e1, e2, e3, convex_w_coarse, bn_template, nq, pids, camids,
        logger, "B2-a MatchedBN")
    
    # B2-b: 在 B2-a 最优附近细搜 (step=0.02)
    logger.info(f"\n  B2-b 在 B2-a 最优({best_w_b2a})附近细搜 (step=0.02)")
    fine_weights = []
    for dw1 in np.arange(-0.2, 0.21, 0.02):
        for dw2 in np.arange(-0.2, 0.21, 0.02):
            w1 = best_w_b2a[0] + dw1
            w2 = best_w_b2a[1] + dw2
            w3 = 1.0 - w1 - w2
            if w1 >= -1e-6 and w2 >= -1e-6 and w3 >= -1e-6 and w1 <= 1+1e-6 and w2 <= 1+1e-6 and w3 <= 1+1e-6:
                fine_weights.append([np.clip(w1,0,1), np.clip(w2,0,1), np.clip(w3,0,1)])
    fine_weights = np.array(fine_weights)
    logger.info(f"  细搜 {len(fine_weights)} 组")
    
    best_w_b2b, best_mAP_b2b, best_r1_b2b = grid_search_matched_bn(
        e1, e2, e3, fine_weights, bn_template, nq, pids, camids,
        logger, "B2-b Fine")
    
    # B2-c: Affine + matched-BN (step=0.1)
    affine_w = generate_affine_weights(step=0.1)
    logger.info(f"\n  B2-c Affine + matched-BN (step=0.1, {len(affine_w)} 组)")
    best_w_b2c, best_mAP_b2c, best_r1_b2c = grid_search_matched_bn(
        e1, e2, e3, affine_w, bn_template, nq, pids, camids,
        logger, "B2-c Affine+mBN")
    
    # B2-d: B2-b 最优 concat Agg
    logger.info(f"\n  B2-d concat(B2-b, AggBN)")
    fused_b2b = fuse_experts(e1, e2, e3, *best_w_b2b)
    gallery_b2b = fused_b2b[nq:]
    bn_cal_b2b = recalibrate_bn(bn_template, gallery_b2b)
    fused_b2b_bn = apply_bn_module(fused_b2b, bn_cal_b2b)
    concat_b2d = np.concatenate([fused_b2b_bn, agg_bn], axis=1)
    f = l2_normalize(concat_b2d)
    mAP_b2d, r1_b2d = evaluate(f, nq, pids, camids)
    logger.info(f"  B2-d concat(B2-b, AggBN): mAP={mAP_b2d:.1%}, Rank-1={r1_b2d:.1%}")
    
    # ================================================================
    # 总结
    # ================================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验 B 总结")
    logger.info("=" * 80)
    logger.info(f"{'实验':35s} {'mAP':>8s} {'Rank-1':>8s}")
    logger.info("-" * 55)
    logger.info(f"{'Agg(BN) 基线':35s} {mAP_agg_bn:>7.1%} {r1_agg_bn:>7.1%}")
    logger.info(f"{'B1-a 等权+原始BN':35s} {mAP_b1a:>7.1%} {r1_b1a:>7.1%}")
    logger.info(f"{'B1-b 凸组合+原始BN':35s} {best_mAP_b1b:>7.1%} {best_r1_b1b:>7.1%}   w=({best_w_b1b[0]:.2f},{best_w_b1b[1]:.2f},{best_w_b1b[2]:.2f})")
    logger.info(f"{'B1-c concat(B1-b,AggBN)':35s} {mAP_b1c:>7.1%} {r1_b1c:>7.1%}")
    logger.info("-" * 55)
    logger.info(f"{'B2-a 凸组合+matchedBN(0.1)':35s} {best_mAP_b2a:>7.1%} {best_r1_b2a:>7.1%}   w=({best_w_b2a[0]:.2f},{best_w_b2a[1]:.2f},{best_w_b2a[2]:.2f})")
    logger.info(f"{'B2-b 凸组合+matchedBN(0.02)':35s} {best_mAP_b2b:>7.1%} {best_r1_b2b:>7.1%}   w=({best_w_b2b[0]:.2f},{best_w_b2b[1]:.2f},{best_w_b2b[2]:.2f})")
    logger.info(f"{'B2-c Affine+matchedBN':35s} {best_mAP_b2c:>7.1%} {best_r1_b2c:>7.1%}   w=({best_w_b2c[0]:.2f},{best_w_b2c[1]:.2f},{best_w_b2c[2]:.2f})")
    logger.info(f"{'B2-d concat(B2-b,AggBN)':35s} {mAP_b2d:>7.1%} {r1_b2d:>7.1%}")
    logger.info("-" * 55)
    logger.info(f"matchedBN vs 原始BN (凸组合): {(best_mAP_b2b - best_mAP_b1b)*100:+.2f}%")
    logger.info(f"matchedBN vs noBN: 需对比 A1-c 结果")
    logger.info(f"concat(B2-b,Agg) vs Agg: {(mAP_b2d - mAP_agg_bn)*100:+.2f}%")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
