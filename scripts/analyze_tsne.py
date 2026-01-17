#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import pairwise_distances

outdir = "./domain_gap_vis_2"
os.makedirs(outdir, exist_ok=True)

# -------------------------------
# 1. 读取特征文件
# -------------------------------
feat0_path = "/root/reid-strong-baseline/logs/market1501_feats_163/gf.txt"
feat1_path = "/root/reid-strong-baseline/logs/msmt_feats_163/gf.txt"

# 假设每行是 2048 维，用空格或逗号分隔
feat0 = np.loadtxt(feat0_path)[4000:8000]
feat1 = np.loadtxt(feat1_path)[4000:8000]

print(f"[INFO] feat0: {feat0.shape}, feat1: {feat1.shape}")

# 合并特征
X = np.vstack([feat0, feat1])
domain = np.array([0]*feat0.shape[0] + [1]*feat1.shape[0])

print(f"[INFO] Combined features: {X.shape}, domain labels: {domain.shape}")

# -------------------------------
# 2. 计算高维邻居概率 P_ij
# -------------------------------
def compute_high_dim_P(X, sigma=10.0):
    N = X.shape[0]
    dist2 = pairwise_distances(X, squared=True)
    P_cond = np.zeros((N, N))
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        P_cond[i, mask] = np.exp(-dist2[i, mask] / (2 * sigma ** 2))
        P_cond[i] /= P_cond[i].sum()
    # 对称化
    P = (P_cond + P_cond.T) / (2 * N)
    return P

print("[INFO] Computing high-dimensional neighbor probability P...")
P = compute_high_dim_P(X, sigma=2.0)

# -------------------------------
# 3. 统计同域 / 跨域的 P_ij
# -------------------------------
same_domain_P = []
cross_domain_P = []
N = X.shape[0]

for i in range(N):
    for j in range(i + 1, N):
        if domain[i] == domain[j]:
            same_domain_P.append(P[i, j])
        else:
            cross_domain_P.append(P[i, j])

same_domain_P = np.array(same_domain_P)
cross_domain_P = np.array(cross_domain_P)

print(f"[INFO] same-domain count: {len(same_domain_P)}, cross-domain count: {len(cross_domain_P)}")

# -------------------------------
# 4. 绘制直方图
# -------------------------------
plt.figure(figsize=(6, 4))
plt.hist(same_domain_P, bins=50, alpha=0.7, label='Same domain', density=True)
plt.hist(cross_domain_P, bins=50, alpha=0.7, label='Cross domain', density=True)
plt.yscale('log')
plt.xlabel('P_ij (high-dim neighbor probability)')
plt.ylabel('Density (log)')
plt.legend()
plt.title('High-dimensional neighbor probability gap')
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'domain_P_gap.png'))
plt.close()
print(f"[INFO] Saved domain P gap histogram to {outdir}/domain_P_gap.png")

# -------------------------------
# 5. 输出 gap 标量
# -------------------------------
gap = same_domain_P.mean() - cross_domain_P.mean()
print(f"[RESULT] Domain neighbor probability gap: {gap:.6f}")
