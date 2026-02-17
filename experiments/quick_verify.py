"""
快速验证：专家网络是否学到有用特征（跳过BN）
"""
import numpy as np
import torch
import sys
sys.path.append('/root/reid-strong-baseline')
from data.datasets.eval_reid import eval_func

def evaluate_one(feats, num_query, pids, camids):
    """简化评测"""
    qf = feats[:num_query]
    gf = feats[num_query:]
    q_pids = pids[:num_query]
    g_pids = pids[num_query:]
    q_camids = camids[:num_query]
    g_camids = camids[num_query:]
    distmat = np.sum(qf**2, axis=1, keepdims=True) + np.sum(gf**2, axis=1, keepdims=True).T - 2 * qf @ gf.T
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    return mAP, cmc[0]

def apply_bn(feats, bn_params):
    """手动应用BN"""
    mean = bn_params['running_mean']
    var = bn_params['running_var']
    gamma = bn_params['weight']
    beta = bn_params['bias']
    eps = bn_params['eps']
    return gamma * (feats - mean) / np.sqrt(var + eps) + beta

# 加载数据
print("Loading features...")
data = np.load('oracle_features.npz')
feats_e1 = data['feats_e1']
feats_e2 = data['feats_e2']
feats_e3 = data['feats_e3']
feats_agg = data['feats_agg']
emd_weights = data['emd_weights']
pids = data['pids']
camids = data['camids']
num_query = int(data['num_query'])

bn_params = torch.load('oracle_features_bn.pth', map_location='cpu')
bn_agg = bn_params['bottleneck_agg']

print(f"Features: {feats_e1.shape}, Query: {num_query}")

# 预计算agg特征（正确的BN）
feats_agg_bn = apply_bn(feats_agg, bn_agg)
feats_agg_norm = feats_agg_bn / (np.linalg.norm(feats_agg_bn, axis=1, keepdims=True) + 1e-12)

print("\n" + "="*80)
print("【核心验证】跳过BN，直接用GAP特征")
print("="*80)

# 测试1: EMD融合（不过BN）
print("\n[1] EMD融合特征（逐样本权重，不过BN）")
feats_emd = (emd_weights[:, 0:1] * feats_e2 +
             emd_weights[:, 1:2] * feats_e3 +
             emd_weights[:, 2:3] * feats_e1)
feats_emd_norm = feats_emd / (np.linalg.norm(feats_emd, axis=1, keepdims=True) + 1e-12)

mAP_emd, r1_emd = evaluate_one(feats_emd_norm, num_query, pids, camids)
print(f"  feat_final only (noBN):  mAP={mAP_emd:.1%}, Rank-1={r1_emd:.1%}")

# 测试2: 单个Expert（不过BN）
print("\n[2] 单个Expert性能（不过BN）")
for name, feats in [('Expert1 (MSMT)', feats_e1), 
                     ('Expert2 (CSYSU)', feats_e2), 
                     ('Expert3 (CUHK03)', feats_e3)]:
    f_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    mAP, r1 = evaluate_one(f_norm, num_query, pids, camids)
    print(f"  {name:20s}: mAP={mAP:.1%}, Rank-1={r1:.1%}")

# 测试3: 平均融合（不过BN）
print("\n[3] 简单平均融合（w=1/3, 不过BN）")
feats_avg = (feats_e1 + feats_e2 + feats_e3) / 3.0
feats_avg_norm = feats_avg / (np.linalg.norm(feats_avg, axis=1, keepdims=True) + 1e-12)
mAP_avg, r1_avg = evaluate_one(feats_avg_norm, num_query, pids, camids)
print(f"  Average fusion:  mAP={mAP_avg:.1%}, Rank-1={r1_avg:.1%}")

# 测试4: Aggregation特征（正确的BN）
print("\n[4] Aggregation Network特征（正确BN）")
mAP_agg, r1_agg = evaluate_one(feats_agg_norm, num_query, pids, camids)
print(f"  feat_agg only:   mAP={mAP_agg:.1%}, Rank-1={r1_agg:.1%}")

# 测试5: concat特征
print("\n[5] Concat特征（feat_final不过BN + feat_agg过BN）")
feats_concat = np.concatenate([feats_emd, feats_agg_bn], axis=1)
feats_concat_norm = feats_concat / (np.linalg.norm(feats_concat, axis=1, keepdims=True) + 1e-12)
mAP_concat, r1_concat = evaluate_one(feats_concat_norm, num_query, pids, camids)
print(f"  Concat:          mAP={mAP_concat:.1%}, Rank-1={r1_concat:.1%}")

# 分析
print("\n" + "="*80)
print("【结论】")
print("="*80)

if mAP_emd < 5.0:
    print("❌ Expert fusion完全失效（<5% mAP）")
    print("   → 问题不是BN统计量错误")
    print("   → 专家网络本身没学到有区分性的特征")
    print("   → 100%性能来自Aggregation Network")
    print()
    print("💡 可能的原因：")
    print("   1. 3个专家网络学到了相同的特征（没有域适应）")
    print("   2. EMD权重机制失效（权重接近平均1/3）")
    print("   3. 多专家训练策略有问题")
else:
    print("✓ Expert fusion有效")
    print("  → BN统计量错误导致性能下降")

print(f"\nEMD平均权重: E2={emd_weights[:,0].mean():.3f}, E3={emd_weights[:,1].mean():.3f}, E1={emd_weights[:,2].mean():.3f}")
print(f"EMD权重方差: E2={emd_weights[:,0].std():.3f}, E3={emd_weights[:,1].std():.3f}, E1={emd_weights[:,2].std():.3f}")

# 检查权重是否接近均匀分布
if (emd_weights.std() < 0.15):  # 标准差很小
    print("⚠️  EMD权重几乎均匀分布 → 权重学习机制失效")
else:
    print("✓  EMD权重有明显差异 → 权重学习机制工作")
