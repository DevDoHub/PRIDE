#!/usr/bin/env python3
"""
实验 A1: noBN 直接评测 (necessary condition test)
实验 A1': BN 增益分析

所有特征只做 L2 归一化，不过任何 BN。
这是最基本的公平对比。

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/exp_A1_noBN.py
"""

import sys
import os
sys.path.insert(0, '/root/reid-strong-baseline')
sys.path.insert(0, '/root/reid-strong-baseline/META_EXPERIMENTS')

from META_EXPERIMENTS.utils import (
    setup_logger, load_features, load_bn_params,
    l2_normalize, apply_bn_numpy, evaluate,
    fuse_experts, fuse_experts_emd,
    generate_convex_weights, generate_affine_weights, grid_search
)
import numpy as np


def main():
    logger = setup_logger('exp_A1')
    
    logger.info("=" * 80)
    logger.info("实验 A1: noBN 直接评测 + A1': BN 增益分析")
    logger.info("=" * 80)
    
    # 加载数据
    feats = load_features()
    bn_params = load_bn_params()
    
    e1, e2, e3, agg = feats['e1'], feats['e2'], feats['e3'], feats['agg']
    emd_w = feats['emd_weights']
    pids, camids = feats['pids'], feats['camids']
    nq = feats['num_query']
    
    logger.info(f"样本数: {len(e1)}, query={nq}, gallery={len(e1)-nq}")
    
    # ================================================================
    # A1-a: 单个 Expert 的性能 (noBN)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-a] 单个 Expert 性能 (noBN, L2 归一化)")
    logger.info("=" * 60)
    
    for name, feat in [('Expert1 (MSMT)',  e1),
                       ('Expert2 (CSYSU)', e2),
                       ('Expert3 (CUHK03)', e3)]:
        f = l2_normalize(feat)
        mAP, r1 = evaluate(f, nq, pids, camids)
        logger.info(f"  {name:20s}: mAP={mAP:.1%}, Rank-1={r1:.1%}")
    
    # ================================================================
    # A1-b: 等权平均 (noBN)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-b] 等权平均 (noBN)")
    logger.info("=" * 60)
    
    fused_avg = fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3)
    f = l2_normalize(fused_avg)
    mAP_avg, r1_avg = evaluate(f, nq, pids, camids)
    logger.info(f"  Average(E1,E2,E3):  mAP={mAP_avg:.1%}, Rank-1={r1_avg:.1%}")
    
    # ================================================================
    # A1-c: 凸组合搜索 (noBN, step=0.05)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-c] 凸组合搜索 (noBN, step=0.05)")
    logger.info("=" * 60)
    
    convex_w = generate_convex_weights(step=0.05)
    logger.info(f"  共 {len(convex_w)} 组权重")
    
    best_w_c, best_mAP_c, best_r1_c, _ = grid_search(
        e1, e2, e3, convex_w, nq, pids, camids, logger, desc="Convex(noBN)")
    
    # ================================================================
    # A1-d: Affine 搜索 (noBN, 允许负权重)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-d] Affine 搜索 (noBN, step=0.1)")
    logger.info("=" * 60)
    
    affine_w = generate_affine_weights(step=0.1)
    logger.info(f"  共 {len(affine_w)} 组权重")
    
    best_w_d, best_mAP_d, best_r1_d, _ = grid_search(
        e1, e2, e3, affine_w, nq, pids, camids, logger, desc="Affine(noBN)")
    
    has_neg = any(w < -1e-6 for w in best_w_d)
    logger.info(f"  有负权重: {has_neg}")
    
    # ================================================================
    # A1-e: Agg only (noBN) —— 公平基线
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-e] Agg only (noBN)")
    logger.info("=" * 60)
    
    f_agg = l2_normalize(agg)
    mAP_agg_nobn, r1_agg_nobn = evaluate(f_agg, nq, pids, camids)
    logger.info(f"  Agg (noBN):         mAP={mAP_agg_nobn:.1%}, Rank-1={r1_agg_nobn:.1%}")
    
    # ================================================================
    # A1-f: EMD 逐样本加权 (noBN)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1-f] EMD 逐样本加权 (noBN)")
    logger.info("=" * 60)
    
    fused_emd = fuse_experts_emd(e1, e2, e3, emd_w)
    f_emd = l2_normalize(fused_emd)
    mAP_emd, r1_emd = evaluate(f_emd, nq, pids, camids)
    logger.info(f"  EMD weighted (noBN): mAP={mAP_emd:.1%}, Rank-1={r1_emd:.1%}")
    
    # ================================================================
    # A1' : BN 增益分析
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[A1'] BN 增益分析")
    logger.info("=" * 60)
    
    # A1'-a: Agg noBN（已做 = A1-e）
    logger.info(f"  A1'-a  Agg (noBN):  mAP={mAP_agg_nobn:.1%}, Rank-1={r1_agg_nobn:.1%}")
    
    # A1'-b: Agg 过 BN
    agg_bn = apply_bn_numpy(agg, bn_params['bottleneck_agg'])
    f_agg_bn = l2_normalize(agg_bn)
    mAP_agg_bn, r1_agg_bn = evaluate(f_agg_bn, nq, pids, camids)
    logger.info(f"  A1'-b  Agg (BN):    mAP={mAP_agg_bn:.1%}, Rank-1={r1_agg_bn:.1%}")
    logger.info(f"  BN 增益:            {(mAP_agg_bn - mAP_agg_nobn)*100:+.2f}% mAP")
    
    # ================================================================
    # 总结
    # ================================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验 A1 + A1' 总结")
    logger.info("=" * 80)
    logger.info(f"{'实验':30s} {'mAP':>8s} {'Rank-1':>8s}")
    logger.info("-" * 50)
    logger.info(f"{'A1-e  Agg (noBN)':30s} {mAP_agg_nobn:>7.1%} {r1_agg_nobn:>7.1%}")
    logger.info(f"{'A1-c  凸组合最优 (noBN)':30s} {best_mAP_c:>7.1%} {best_r1_c:>7.1%}   w=({best_w_c[0]:.2f},{best_w_c[1]:.2f},{best_w_c[2]:.2f})")
    logger.info(f"{'A1-d  Affine最优 (noBN)':30s} {best_mAP_d:>7.1%} {best_r1_d:>7.1%}   w=({best_w_d[0]:.2f},{best_w_d[1]:.2f},{best_w_d[2]:.2f})")
    logger.info(f"{'A1-f  EMD逐样本 (noBN)':30s} {mAP_emd:>7.1%} {r1_emd:>7.1%}")
    logger.info(f"{'A1-b  等权平均 (noBN)':30s} {mAP_avg:>7.1%} {r1_avg:>7.1%}")
    logger.info(f"{'A1 -b Agg (BN)':30s} {mAP_agg_bn:>7.1%} {r1_agg_bn:>7.1%}")
    logger.info("-" * 50)
    logger.info(f"Expert内在质量 (凸组合 vs Agg_noBN): {(best_mAP_c - mAP_agg_nobn)*100:+.2f}%")
    logger.info(f"凸包限制 (Affine vs 凸组合):         {(best_mAP_d - best_mAP_c)*100:+.2f}%")
    logger.info(f"BN增益 (Agg_BN vs Agg_noBN):        {(mAP_agg_bn - mAP_agg_nobn)*100:+.2f}%")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
