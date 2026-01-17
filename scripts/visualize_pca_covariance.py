#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
from sklearn.decomposition import PCA

def visualize_pca_covariance(feat0_path, feat1_path, name0, name1, outdir="./output", n_samples=None):
    """
    1️⃣ 读取特征
    2️⃣ 计算协方差矩阵并可视化
    3️⃣ PCA 降到 2D
    4️⃣ 可视化两个 domain 的样本和主成分向量
    """
    os.makedirs(outdir, exist_ok=True)

    # -------------------------------
    # 读取特征
    # -------------------------------
    feat0 = np.loadtxt(feat0_path)
    feat1 = np.loadtxt(feat1_path)
    
    # 可选择只取一部分样本加快计算
    if n_samples:
        feat0 = feat0[:n_samples]
        feat1 = feat1[:n_samples]

    X = np.vstack([feat0, feat1])
    domain = np.array([0]*feat0.shape[0] + [1]*feat1.shape[0])
    names = [name0, name1]

    print(f"[INFO] feat0: {feat0.shape}, feat1: {feat1.shape}, combined: {X.shape}")

    # -------------------------------
    # 中心化
    # -------------------------------
    X_centered = X - X.mean(axis=0)

    # -------------------------------
    # 协方差矩阵
    # -------------------------------
    cov_matrix = np.cov(X_centered, rowvar=False)  # shape D x D
    print("[INFO] Covariance matrix shape:", cov_matrix.shape)

    plt.figure(figsize=(8,6))
    sns.heatmap(cov_matrix, cmap="coolwarm", center=0)
    plt.title("Covariance Matrix Heatmap")
    plt.tight_layout()
    cov_path = os.path.join(outdir, "covariance_matrix.png")
    plt.savefig(cov_path)
    plt.close()
    print(f"[INFO] Covariance matrix heatmap saved to {cov_path}")

    # -------------------------------
    # PCA 降维
    # -------------------------------
    pca = PCA(n_components=2)
    emb_pca = pca.fit_transform(X)
    print("[INFO] PCA components shape:", pca.components_.shape)

    # -------------------------------
    # 可视化 PCA
    # -------------------------------
    plt.figure(figsize=(6,6))
    colors = ['blue', 'red']
    for d in np.unique(domain):
        plt.scatter(emb_pca[domain==d, 0], emb_pca[domain==d, 1], 
                    alpha=0.6, s=20, label=names[d])
    
    # PCA 主成分向量画箭头
    for i, vec in enumerate(pca.components_):
        plt.arrow(0, 0, vec[0]*5, vec[1]*5, color='black', width=0.1, head_width=0.3)
        plt.text(vec[0]*5.2, vec[1]*5.2, f"PC{i+1}", color='black')
    
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA 2D Projection with Principal Components")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    pca_path = os.path.join(outdir, "pca_2d_projection.png")
    plt.savefig(pca_path)
    plt.close()
    print(f"[INFO] PCA 2D projection saved to {pca_path}")

    return cov_matrix, pca, emb_pca

# -------------------------------
# 命令行接口
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize PCA and Covariance of two domains")
    parser.add_argument("--feat0", type=str, required=True, help="Path to first feature file")
    parser.add_argument("--feat1", type=str, required=True, help="Path to second feature file")
    parser.add_argument("--name0", type=str, default="domain0", help="Name of first domain")
    parser.add_argument("--name1", type=str, default="domain1", help="Name of second domain")
    parser.add_argument("--outdir", type=str, default="./output", help="Output directory")
    parser.add_argument("--n_samples", type=int, default=None, help="Optionally use only first n samples")
    args = parser.parse_args()

    visualize_pca_covariance(args.feat0, args.feat1, args.name0, args.name1, args.outdir, args.n_samples)
