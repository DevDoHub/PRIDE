#!/usr/bin/env python3
"""
实验 C: Expert 有没有 Agg 不具备的信息？(互补性)

C1: Agg(BN) 单独表现
C2: concat(Expert_matched, Agg_BN)
C3: 最优比例搜索 alpha * Expert + (1-alpha) * Agg
C4: 白化拼接 (whitened concat) ⭐

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/exp_C_complementarity.py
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
    generate_convex_weights
)
from tqdm import tqdm


def whitened_concat(feat_a, feat_b):
    """白化拼接：消除量级差异，只看纯信息互补性
    先把两组特征各自标准化到均值=0、方差=1，再 concat
    """
    a = (feat_a - feat_a.mean(0)) / (feat_a.std(0) + 1e-12)
    b = (feat_b - feat_b.mean(0)) / (feat_b.std(0) + 1e-12)
    return np.concatenate([a, b], axis=1)


def main():
    logger = setup_logger('exp_C')
    
    logger.info("=" * 80)
    logger.info("实验 C: 互补性分析")
    logger.info("=" * 80)
    
    # 加载
    feats = load_features()
    bn_params = load_bn_params()
    bn_modules = load_bn_modules()
    
    e1, e2, e3, agg = feats['e1'], feats['e2'], feats['e3'], feats['agg']
    emd_w = feats['emd_weights']
    pids, camids = feats['pids'], feats['camids']
    nq = feats['num_query']
    
    # ================================================================
    # 准备 Agg(BN) 基线
    # ================================================================
    agg_bn = apply_bn_numpy(agg, bn_params['bottleneck_agg'])
    agg_bn_norm = l2_normalize(agg_bn)
    mAP_c1, r1_c1 = evaluate(agg_bn_norm, nq, pids, camids)
    logger.info(f"\n[C1] Agg(BN) 基线: mAP={mAP_c1:.1%}, Rank-1={r1_c1:.1%}")
    
    # ================================================================
    # 准备 Expert matched-BN 特征
    # 这里我们测试几种不同的 Expert 融合方式
    # ================================================================
    bn_template = bn_modules['bottleneck_f_final_test']
    
    # 几种 Expert 融合方案
    expert_variants = {}
    
    # 等权融合
    fused_avg = fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3)
    expert_variants['等权(1/3,1/3,1/3)'] = fused_avg
    
    # EMD融合
    fused_emd = fuse_experts_emd(e1, e2, e3, emd_w)
    expert_variants['EMD逐样本'] = fused_emd
    
    # 之前实验的几个典型权重（可以根据 A1/B2 实际结果调整）
    for w_set_name, (w1, w2, w3) in [
        ('偏E2(0.1,0.7,0.2)', (0.1, 0.7, 0.2)),
        ('偏E2(0.0,0.8,0.2)', (0.0, 0.8, 0.2)),
        ('偏E2(0.0,1.0,0.0)', (0.0, 1.0, 0.0)),
    ]:
        expert_variants[w_set_name] = fuse_experts(e1, e2, e3, w1, w2, w3)
    
    # ================================================================
    # C2: concat(Expert_matched, Agg_BN)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[C2] concat(Expert_matchedBN, Agg_BN)")
    logger.info("=" * 60)
    
    best_mAP_c2 = 0
    best_name_c2 = ""
    
    for name, fused in expert_variants.items():
        # matched-BN
        gallery_fused = fused[nq:]
        bn_cal = recalibrate_bn(bn_template, gallery_fused)
        fused_bn = apply_bn_module(fused, bn_cal)
        
        # concat
        concat = np.concatenate([fused_bn, agg_bn], axis=1)
        f = l2_normalize(concat)
        mAP, r1 = evaluate(f, nq, pids, camids)
        logger.info(f"  {name:30s}: mAP={mAP:.1%}, Rank-1={r1:.1%}  (vs Agg: {(mAP-mAP_c1)*100:+.2f}%)")
        
        if mAP > best_mAP_c2:
            best_mAP_c2 = mAP
            best_name_c2 = name
    
    # ================================================================
    # C3: 最优混合比 alpha * Expert + (1-alpha) * Agg
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[C3] 搜索最优混合比 alpha*Expert_mBN + (1-alpha)*Agg_BN")
    logger.info("=" * 60)
    
    # 使用 EMD 融合的 Expert 作为代表
    fused_emd_gallery = fused_emd[nq:]
    bn_cal_emd = recalibrate_bn(bn_template, fused_emd_gallery)
    fused_emd_bn = apply_bn_module(fused_emd, bn_cal_emd)
    
    best_alpha = 0
    best_mAP_c3 = 0
    best_r1_c3 = 0
    
    for alpha in np.arange(0, 1.01, 0.05):
        mixed = alpha * l2_normalize(fused_emd_bn) + (1 - alpha) * l2_normalize(agg_bn)
        f = l2_normalize(mixed)
        mAP, r1 = evaluate(f, nq, pids, camids)
        
        if mAP > best_mAP_c3:
            best_mAP_c3 = mAP
            best_r1_c3 = r1
            best_alpha = alpha
    
    logger.info(f"  最优 alpha={best_alpha:.2f}: mAP={best_mAP_c3:.1%}, Rank-1={best_r1_c3:.1%}")
    logger.info(f"  vs Agg 基线: {(best_mAP_c3 - mAP_c1)*100:+.2f}%")
    
    # ================================================================
    # C4: 白化拼接 ⭐
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("[C4] 白化拼接 (Whitened Concat)")
    logger.info("  排除量级差异，只测信息互补性")
    logger.info("  注意：绝对数值不能与其他实验直接比，只看相对增益")
    logger.info("=" * 60)
    
    # 白化 Agg only
    agg_w = (agg_bn - agg_bn.mean(0)) / (agg_bn.std(0) + 1e-12)
    agg_w_norm = l2_normalize(agg_w)
    mAP_agg_w, r1_agg_w = evaluate(agg_w_norm, nq, pids, camids)
    logger.info(f"  白化 Agg only:         mAP={mAP_agg_w:.1%}, Rank-1={r1_agg_w:.1%}")
    
    # 白化 concat
    for name, fused in [('EMD融合', fused_emd), ('等权融合', fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3))]:
        # 先过 matched-BN
        gallery_f = fused[nq:]
        bn_cal = recalibrate_bn(bn_template, gallery_f)
        fused_bn = apply_bn_module(fused, bn_cal)
        
        wc = whitened_concat(fused_bn, agg_bn)
        f = l2_normalize(wc)
        mAP, r1 = evaluate(f, nq, pids, camids)
        gain = mAP - mAP_agg_w
        logger.info(f"  白化concat({name:8s}+Agg): mAP={mAP:.1%}, Rank-1={r1:.1%}  "
                     f"(vs 白化Agg: {gain*100:+.2f}%)")
    
    # 也测试 noBN 的白化 concat（作为对照）
    for name, fused in [('EMD融合_noBN', fused_emd), ('等权融合_noBN', fuse_experts(e1, e2, e3, 1/3, 1/3, 1/3))]:
        wc = whitened_concat(fused, agg_bn)
        f = l2_normalize(wc)
        mAP, r1 = evaluate(f, nq, pids, camids)
        gain = mAP - mAP_agg_w
        logger.info(f"  白化concat({name:14s}+Agg): mAP={mAP:.1%}, Rank-1={r1:.1%}  "
                     f"(vs 白化Agg: {gain*100:+.2f}%)")
    
    # ================================================================
    # 总结
    # ================================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验 C 总结")
    logger.info("=" * 80)
    logger.info(f"C1  Agg(BN):                    mAP={mAP_c1:.1%}")
    logger.info(f"C2  concat 最优({best_name_c2}): mAP={best_mAP_c2:.1%}  ({(best_mAP_c2-mAP_c1)*100:+.2f}%)")
    logger.info(f"C3  混合比最优(alpha={best_alpha:.2f}):    mAP={best_mAP_c3:.1%}  ({(best_mAP_c3-mAP_c1)*100:+.2f}%)")
    logger.info(f"C4  白化拼接增益:               见上方详细结果")
    logger.info("")
    
    concat_gain = best_mAP_c2 - mAP_c1
    if concat_gain < 0.005:
        logger.info("→ concat 几乎没增益 (<0.5%) → 模式判断: 模式1/3 (Expert 冗余)")
    elif concat_gain < 0.03:
        logger.info("→ concat 有小幅增益 (0.5-3%) → 模式判断: 模式2/3")
    else:
        logger.info("→ concat 有明显增益 (>3%) → 模式判断: 模式4 (有互补但 gating 失败)")
    
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
