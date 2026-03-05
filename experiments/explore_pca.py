"""
PCA 从零探索脚本（使用真实 ReID 特征）
数据: val_feat_first5000_cuhk03.txt / val_feat_first5000_msmt17.txt
运行: conda activate rsb && python experiments/explore_pca.py
"""

import numpy as np

# ══════════════════════════════════════════════════════
# Step 0: 加载真实 ReID 特征
# ══════════════════════════════════════════════════════
path_cuhk = '/root/reid-strong-baseline/val_feat_first5000_cuhk03.txt'
path_msmt = '/root/reid-strong-baseline/val_feat_first5000_msmt17.txt'

X_cuhk = np.loadtxt(path_cuhk, dtype=np.float32)   # shape: (N0, D)
X_msmt = np.loadtxt(path_msmt, dtype=np.float32)   # shape: (N1, D)

print("── Step 0: 加载数据 ──")
print("cuhk03 shape :", X_cuhk.shape)
print("msmt17 shape :", X_msmt.shape)
# 断点：确认 shape，D 应该是特征维度（如 2048）


# ══════════════════════════════════════════════════════
# Step 1: 合并两个域的数据，记录每个样本属于哪个域
# ══════════════════════════════════════════════════════
X_all  = np.concatenate([X_cuhk, X_msmt], axis=0)          # shape: (N0+N1, D)
labels = np.array([0] * len(X_cuhk) + [1] * len(X_msmt))  # 0=cuhk, 1=msmt

print("\n── Step 1: 合并数据 ──")
print("X_all.shape :", X_all.shape)
print("labels[:5]  :", labels[:5])
print("labels[-5:] :", labels[-5:])
# 断点：观察 X_all 的规模


# ══════════════════════════════════════════════════════
# Step 2: 中心化 —— 减去整体均值
# ══════════════════════════════════════════════════════
mean = X_all.mean(axis=0)    # shape: (D,)
X    = X_all - mean

print("\n── Step 2: 中心化 ──")
print("mean.shape            :", mean.shape)
print("mean 前5维            :", mean[:5])
print("中心化后均值前5维(≈0) :", X.mean(axis=0)[:5])
# 断点：确认均值被移除


# ══════════════════════════════════════════════════════
# Step 3: 用 SVD 做 PCA（高维时比协方差矩阵特征值分解快）
#   X = U S Vᵀ
#   主成分方向 = Vᵀ 的行向量
#   特征值（各方向方差） = S² / N
# ══════════════════════════════════════════════════════
N = X.shape[0]
print("\n── Step 3: SVD 分解（可能需要几秒）──")
U, S, Vt = np.linalg.svd(X, full_matrices=False)
# U  : (N, K)
# S  : (K,)    奇异值
# Vt : (K, D)  每行是一个主成分方向，K = min(N, D)

eigenvalues = (S ** 2) / N        # 每个方向的方差
explained   = eigenvalues / eigenvalues.sum()

print("SVD 完成")
print("U.shape  :", U.shape)
print("S.shape  :", S.shape)
print("Vt.shape :", Vt.shape)
# 断点：观察各矩阵的形状


# ══════════════════════════════════════════════════════
# Step 4: 方差解释比例 —— 每个主成分保留了多少信息
# ══════════════════════════════════════════════════════
print("\n── Step 4: 方差解释比例（前20个主成分）──")
for k in range(20):
    print(f"  PC{k+1:>2d}: λ={eigenvalues[k]:.4f}  解释={explained[k]:.2%}  累计={explained[:k+1].sum():.2%}")
# 断点：观察需要多少个 PC 才能累计解释 80%/90% 的方差


# ══════════════════════════════════════════════════════
# Step 5: 关键验证 —— 特征值 == 投影后的方差
# ══════════════════════════════════════════════════════
w1         = Vt[0, :]      # 第1主成分方向，shape: (D,)
z1         = X @ w1        # 所有样本在 w1 上的投影，shape: (N,)
actual_var = np.var(z1)

print("\n── Step 5: 验证 λ = Var(X @ w) ──")
print("λ₁（最大特征值） :", eigenvalues[0])
print("投影后实际方差   :", actual_var)
print("差值（应≈0）     :", abs(eigenvalues[0] - actual_var))
# 断点：这是 PCA 最核心的等式证明


# ══════════════════════════════════════════════════════
# Step 6: 投影到 2 维（用于可视化域偏移）
# ══════════════════════════════════════════════════════
W2 = Vt[:2, :].T    # shape: (D, 2)
Z2 = X @ W2         # shape: (N, 2)

Z_cuhk = Z2[labels == 0]
Z_msmt = Z2[labels == 1]

print("\n── Step 6: 降维到 2D ──")
print("Z2.shape      :", Z2.shape)
print("Z_cuhk.shape  :", Z_cuhk.shape)
print("Z_msmt.shape  :", Z_msmt.shape)
print("cuhk03 PC1 均值 :", Z_cuhk[:, 0].mean())
print("msmt17 PC1 均值 :", Z_msmt[:, 0].mean())
# 断点：两个域在 PC1/PC2 方向上的均值差异 = 域偏移的直观量


# ══════════════════════════════════════════════════════
# Step 7: 量化域中心距离
# ══════════════════════════════════════════════════════
center_cuhk  = Z_cuhk.mean(axis=0)
center_msmt  = Z_msmt.mean(axis=0)
dist_2d      = np.linalg.norm(center_cuhk - center_msmt)

center_cuhk_high = X[labels == 0].mean(axis=0)
center_msmt_high = X[labels == 1].mean(axis=0)
dist_high        = np.linalg.norm(center_cuhk_high - center_msmt_high)

print("\n── Step 7: 域中心距离 ──")
print("2D 空间域中心距离（PCA 后） :", dist_2d)
print("高维空间域中心距离           :", dist_high)
print("cuhk03 2D 中心 :", center_cuhk)
print("msmt17 2D 中心 :", center_msmt)
# 断点：距离越大 = 域偏移越大

print("\n══ 全部步骤完成 ══")
