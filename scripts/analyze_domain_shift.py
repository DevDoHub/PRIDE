#!/usr/bin/env python3
"""
Domain feature distribution analysis for ReID.

- PCA / t-SNE on first N samples of each dataset
- Per-dimension mean & std comparison
- FFT analysis of mean feature vectors

Usage:
python ./scripts/analyze_domain_shift.py \
  --feat0 /root/reid-strong-baseline/logs/cuhk03_feats_397-0130——/cuhk03_qf.txt \
  --feat1 /root/reid-strong-baseline/logs/msmt17_feats_16-0119/msmt17_gf.txt \
  --name0 cuhk03 --name1 msmt17 \
  --num-samples 2000 \
  --outdir logs/domain_analysis_163
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------- basic utils ---------------- #

def load_feat(path):
    x = np.loadtxt(path)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ---------------- sampling ---------------- #

def take_first_n(x, n):
    if x.shape[0] > n:
        return x[:n]
    return x

def visualize_pca_covariance(X, domain, outdir="./output"):
    """
    1. 计算协方差矩阵
    2. 可视化协方差矩阵
    3. PCA 降到 2D
    4. 可视化两个 domain 的样本和主成分方向
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    
    # -------------------------------
    # 1️⃣ 中心化
    # -------------------------------
    X_centered = X - X.mean(axis=0)
    
    # -------------------------------
    # 2️⃣ 计算协方差矩阵
    # -------------------------------
    cov_matrix = np.cov(X_centered, rowvar=False)  # shape D x D
    print("[INFO] Covariance matrix shape:", cov_matrix.shape)
    
    # 可视化协方差矩阵
    plt.figure(figsize=(8,6))
    sns.heatmap(cov_matrix, cmap="coolwarm", center=0)
    plt.title("Covariance Matrix Heatmap")
    plt.tight_layout()
    plt.savefig(f"{outdir}/covariance_matrix.png")
    plt.close()
    print(f"[INFO] Covariance matrix heatmap saved to {outdir}/covariance_matrix.png")
    
    # -------------------------------
    # 3️⃣ PCA
    # -------------------------------
    pca = PCA(n_components=2)
    emb_pca = pca.fit_transform(X)  # shape N x 2
    print("[INFO] PCA components shape:", pca.components_.shape)
    
    # 可视化主成分方向（协方差矩阵的特征向量）
    plt.figure(figsize=(6,6))
    
    colors = ['blue', 'red']
    labels = ['Domain 0', 'Domain 1']
    
    for d in np.unique(domain):
        plt.scatter(emb_pca[domain==d, 0], emb_pca[domain==d, 1], 
                    alpha=0.6, s=20, label=labels[d])
    
    # PCA 主成分向量画箭头
    for i, vec in enumerate(pca.components_):
        # 缩放箭头长度方便可视化
        plt.arrow(0, 0, vec[0]*5, vec[1]*5, color='black', width=0.1, head_width=0.3)
        plt.text(vec[0]*5.2, vec[1]*5.2, f"PC{i+1}", color='black')
    
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA 2D Projection with Principal Components")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/pca_2d_projection.png")
    plt.close()
    print(f"[INFO] PCA 2D projection saved to {outdir}/pca_2d_projection.png")
    
    return cov_matrix, pca, emb_pca
# ---------------- visualization ---------------- #

def plot_pca_tsne(X, y, names, outdir):
    """PCA + t-SNE in shared space"""

    # PCA
    print('[PCA] running...')
    pca = PCA(n_components=2)
    emb_pca = pca.fit_transform(X)

    plt.figure(figsize=(6, 5))
    for lab in np.unique(y):
        sel = y == lab
        plt.scatter(
            emb_pca[sel, 0],
            emb_pca[sel, 1],
            s=10,
            alpha=0.7,
            label=names[int(lab)]
        )
    plt.legend()
    plt.title('PCA feature distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'pca.png'))
    plt.close()

    # t-SNE
    print('[t-SNE] running...')
    tsne = TSNE(
        n_components=2,
        init='pca',
        random_state=0,
        perplexity=min(30, (X.shape[0] - 1) // 3)
    )
    emb_tsne = tsne.fit_transform(X)

    plt.figure(figsize=(6, 5))
    for lab in np.unique(y):
        sel = y == lab
        plt.scatter(
            emb_tsne[sel, 0],
            emb_tsne[sel, 1],
            s=10,
            alpha=0.7,
            label=names[int(lab)]
        )
    plt.legend()
    plt.title('t-SNE feature distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'tsne.png'))
    plt.close()


def plot_mean_std(a, b, outdir):
    """Per-dimension mean & std"""

    m0 = a['feat'].mean(axis=0)
    s0 = a['feat'].std(axis=0)

    m1 = b['feat'].mean(axis=0)
    s1 = b['feat'].std(axis=0)

    x = np.arange(m0.size)

    plt.figure(figsize=(12, 4))
    plt.plot(x, m0, label=a['name'])
    plt.fill_between(x, m0 - s0, m0 + s0, alpha=0.2)

    plt.plot(x, m1, label=b['name'])
    plt.fill_between(x, m1 - s1, m1 + s1, alpha=0.2)

    plt.xlabel('Feature dimension')
    plt.ylabel('Value')
    plt.legend()
    plt.title('Per-dimension mean ± std')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'mean_std.png'))
    plt.close()


def plot_fft(a, b, outdir):
    """FFT of mean feature vector"""

    m0 = a['feat'].mean(axis=0)
    m1 = b['feat'].mean(axis=0)

    f0 = np.fft.rfft(m0)
    f1 = np.fft.rfft(m1)

    mag0 = np.abs(f0)
    mag1 = np.abs(f1)

    freq = np.fft.rfftfreq(m0.size)

    mag0 /= (mag0.max() + 1e-12)
    mag1 /= (mag1.max() + 1e-12)

    plt.figure(figsize=(8, 4))
    plt.plot(freq, mag0, label=a['name'])
    plt.plot(freq, mag1, label=b['name'])

    plt.xlabel('Normalized frequency')
    plt.ylabel('Normalized magnitude')
    plt.legend()
    plt.title('FFT of mean feature')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fft.png'))
    plt.close()


# ---------------- main ---------------- #
def plot_eigen_spectrum(eigA, eigB, nameA, nameB, outdir):
    plt.figure(figsize=(6, 4))
    plt.plot(np.log(eigA + 1e-12), label=nameA)
    plt.plot(np.log(eigB + 1e-12), label=nameB)
    plt.xlabel('Eigenvalue index')
    plt.ylabel('log(Eigenvalue)')
    plt.title('Covariance Eigen-spectrum')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'cov_eigenspectrum.png'))
    plt.close()

def plot_cum_energy(eigA, eigB, nameA, nameB, outdir):
    cumA = np.cumsum(eigA) / np.sum(eigA)
    cumB = np.cumsum(eigB) / np.sum(eigB)

    plt.figure(figsize=(6,4))
    plt.plot(cumA, label=nameA)
    plt.plot(cumB, label=nameB)
    plt.xlabel('Eigenvalue index')
    plt.ylabel('Cumulative energy')
    plt.title('Covariance energy accumulation')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'cov_cum_energy.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feat0', required=True)
    parser.add_argument('--feat1', required=True)
    parser.add_argument('--name0', default='A')
    parser.add_argument('--name1', default='B')
    parser.add_argument('--num-samples', type=int, default=1000)
    parser.add_argument('--start-index', type=int, default=None)
    parser.add_argument('--end-index', type=int, default=None)
    parser.add_argument('--outdir', default='logs/domain_analysis')
    args = parser.parse_args()

    ensure_dir(args.outdir)

    raw0 = load_feat(args.feat0)
    raw1 = load_feat(args.feat1)

    # ---------- sample selection ----------
    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index
        feat0 = raw0[s:e]
        feat1 = raw1[s:e]
    else:
        feat0 = take_first_n(raw0, args.num_samples)
        feat1 = take_first_n(raw1, args.num_samples)

    print(f'{args.name0}: {feat0.shape}')
    print(f'{args.name1}: {feat1.shape}')

    a = {'name': args.name0, 'feat': feat0}
    b = {'name': args.name1, 'feat': feat1}

    # =========================================================
    # 1️⃣ 协方差 / 特征谱分析（全维）
    # =========================================================
    Cov_A = np.cov(feat0, rowvar=False)
    Cov_B = np.cov(feat1, rowvar=False)

    eigA = np.linalg.eigvalsh(Cov_A)
    eigB = np.linalg.eigvalsh(Cov_B)

    eigA = np.sort(eigA)[::-1]
    eigB = np.sort(eigB)[::-1]

    plot_eigen_spectrum(eigA, eigB, args.name0, args.name1, args.outdir)
    plot_cum_energy(eigA, eigB, args.name0, args.name1, args.outdir)

    # =========================================================
    # 2️⃣ 全维 PCA / t-SNE
    # =========================================================
    X = np.vstack([feat0, feat1])
    y = np.hstack([
        np.zeros(feat0.shape[0], dtype=int),
        np.ones(feat1.shape[0], dtype=int)
    ])

    
    plot_pca_tsne(X, y, [args.name0, args.name1], args.outdir)

    # =========================================================
    # 3️⃣ 子空间分析（你真正关心的）
    # =========================================================
    D = feat0.shape[1]
    subspaces = [
        (0, 1900),
        (1900, D)
    ]

    for s, e in subspaces:
        print(f'[Subspace] dims {s}:{e}')

        f0_sub = feat0[:, s:e]
        f1_sub = feat1[:, s:e]

        X_sub = np.vstack([f0_sub, f1_sub])
        y_sub = np.hstack([
            np.zeros(f0_sub.shape[0], dtype=int),
            np.ones(f1_sub.shape[0], dtype=int)
        ])

        sub_outdir = os.path.join(args.outdir, f'subspace_{s}_{e}')
        ensure_dir(sub_outdir)

        plot_pca_tsne(
            X_sub,
            y_sub,
            [f'{args.name0}[{s}:{e}]', f'{args.name1}[{s}:{e}]'],
            sub_outdir
        )

    # =========================================================
    # 4️⃣ 统计 & FFT（全维）
    # =========================================================
    plot_mean_std(a, b, args.outdir)
    plot_fft(a, b, args.outdir)

    print('Analysis done. Results saved to:', args.outdir)

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--feat0', required=True)
#     parser.add_argument('--feat1', required=True)
#     parser.add_argument('--name0', default='A')
#     parser.add_argument('--name1', default='B')
#     parser.add_argument('--num-samples', type=int, default=1000)
#     parser.add_argument('--start-index', type=int, default=None,
#                         help='start index (inclusive) of samples to take from each file')
#     parser.add_argument('--end-index', type=int, default=None,
#                         help='end index (exclusive) of samples to take from each file')
#     parser.add_argument('--outdir', default='logs/domain_analysis')

#     # 🔥 Channel Shuffle Test
#     parser.add_argument('--channel-shuffle', action='store_true',
#                         help='apply channel shuffle test (same permutation for both domains)')

#     args = parser.parse_args()

#     ensure_dir(args.outdir)

#     raw0 = load_feat(args.feat0)
#     raw1 = load_feat(args.feat1)

#     # If user supplies start/end use that slice; otherwise fall back to first N samples
#     if args.start_index is not None or args.end_index is not None:
#         s = args.start_index or 0
#         e = args.end_index
#         feat0 = raw0[s:e]
#         feat1 = raw1[s:e]
#     else:
#         feat0 = take_first_n(raw0, args.num_samples)
#         feat1 = take_first_n(raw1, args.num_samples)

#     print(f'{args.name0}: {feat0.shape}')
#     print(f'{args.name1}: {feat1.shape}')

#     # =====================================================
#     # 🔥 Channel Shuffle Test（核心改动在这里）
#     # =====================================================
#     if args.channel_shuffle:
#         D = feat0.shape[1]
#         rng = np.random.RandomState(0)   # 固定随机种子，保证可复现
#         perm = rng.permutation(D)

#         feat0 = feat0[:, perm]
#         feat1 = feat1[:, perm]

#         print('[Channel Shuffle] applied with fixed permutation')

#     a = {'name': args.name0, 'feat': feat0}
#     b = {'name': args.name1, 'feat': feat1}

#     # combine for embedding
#     X = np.vstack([feat0, feat1])
#     y = np.hstack([
#         np.zeros(feat0.shape[0], dtype=int),
#         np.ones(feat1.shape[0], dtype=int)
#     ])
#     names = [args.name0, args.name1]

#     plot_pca_tsne(X, y, names, args.outdir)
#     plot_mean_std(a, b, args.outdir)
#     plot_fft(a, b, args.outdir)

#     print('Analysis done. Results saved to:', args.outdir)


if __name__ == '__main__':
    main()
