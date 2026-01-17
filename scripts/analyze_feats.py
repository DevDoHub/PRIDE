#!/usr/bin/env python3
"""Analyze two feature txt files and produce comparison plots.

Usage:
  python scripts/analyze_feats.py \
    --file0 logs/cuhk03_feats/qf.txt --file1 logs/market_feats/qf.txt \
    --label0 cuhk03 --label1 market

Outputs saved to `logs/analysis/` as PNGs and a combined CSV.
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_feat(path):
    x = np.loadtxt(path)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x


def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)


def plot_mean_std(a, b, labels, out_dir):
    # a and b are dicts with keys 'name' and 'feat'
    d0 = a['feat']
    d1 = b['feat']
    mean0 = d0.mean(axis=0)
    std0 = d0.std(axis=0, ddof=1)
    mean1 = d1.mean(axis=0)
    std1 = d1.std(axis=0, ddof=1)

    plt.figure(figsize=(12, 4))
    x = np.arange(mean0.size)
    plt.plot(x, mean0, label=a['name'])
    plt.fill_between(x, mean0 - std0, mean0 + std0, alpha=0.2, label=f"{a['name']} ±1 std")
    plt.plot(x, mean1, label=b['name'])
    plt.fill_between(x, mean1 - std1, mean1 + std1, alpha=0.2, label=f"{b['name']} ±1 std")
    # also draw std curves (dashed) to make variance more visible
    plt.plot(x, std0, '--', alpha=0.8, label=f"{a['name']} std")
    plt.plot(x, std1, '--', alpha=0.8, label=f"{b['name']} std")
    plt.xlabel('Feature dimension')
    plt.ylabel('Mean value')
    plt.legend()
    plt.title('Per-dimension mean ± std comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'mean_std_comparison.png'))
    plt.close()


def plot_heatmap_mean(a, b, out_dir):
    mean0 = a['feat'].mean(axis=0)[None, :]
    mean1 = b['feat'].mean(axis=0)[None, :]
    combined = np.vstack([mean0, mean1])
    plt.figure(figsize=(12, 3))
    sns.heatmap(combined, cmap='viridis', cbar=True)
    plt.yticks([0.5, 1.5], [a['name'], b['name']])
    plt.xlabel('Feature dimension')
    plt.title('Mean feature heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'mean_heatmap.png'))
    plt.close()


def plot_fft_of_mean(a, b, out_dir):
    m0 = a['feat'].mean(axis=0)
    m1 = b['feat'].mean(axis=0)
    f0 = np.fft.rfft(m0)
    f1 = np.fft.rfft(m1)
    mag0 = np.abs(f0)
    mag1 = np.abs(f1)
    freqs = np.fft.rfftfreq(m0.size)

    plt.figure(figsize=(8, 4))
    plt.plot(freqs, mag0 / (mag0.max() + 1e-12), label=a['name'])
    plt.plot(freqs, mag1 / (mag1.max() + 1e-12), label=b['name'])
    plt.xlabel('Normalized frequency')
    plt.ylabel('Normalized magnitude')
    plt.legend()
    plt.title('FFT magnitude of mean feature vector')
    # set x-axis lower bound to 0.05 to ignore near-zero frequency
    # plt.xlim(left=0.05)
    # plt.ylim(top=0.1)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'fft_mean.png'))
    plt.close()


def embed_and_plot(X, y, names, out_dir, method='pca', sample_limit=5000):
    # X: (N, D), y labels
    N = X.shape[0]
    idx = np.arange(N)
    if N > sample_limit:
        rng = np.random.RandomState(0)
        sel = rng.choice(N, sample_limit, replace=False)
        Xs = X[sel]
        ys = y[sel]
    else:
        Xs = X
        ys = y

    if method == 'pca':
        emb = PCA(n_components=2).fit_transform(Xs)
    elif method == 'tsne':
        emb = TSNE(n_components=2, init='pca', random_state=0).fit_transform(Xs)
    else:
        raise ValueError('Unknown method')

    plt.figure(figsize=(7, 6))
    palette = sns.color_palette('deep', len(np.unique(ys)))
    for lab in np.unique(ys):
        sel = ys == lab
        plt.scatter(emb[sel, 0], emb[sel, 1], s=10, alpha=0.7, label=names[int(lab)], c=[palette[int(lab)]])
    plt.legend()
    plt.title(f'{method.upper()} scatter')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{method}_scatter.png'))
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file0', required=True)
    parser.add_argument('--file1', required=True)
    parser.add_argument('--label0', default='A')
    parser.add_argument('--label1', default='B')
    parser.add_argument('--max-samples-tsne', type=int, default=500,
                        help='max samples to feed to TSNE to control runtime')
    parser.add_argument('--outdir', default='logs/analysis')
    args = parser.parse_args()

    ensure_outdir(args.outdir)

    feat0 = load_feat(args.file0)
    feat1 = load_feat(args.file1)

    a = {'name': args.label0, 'feat': feat0}
    b = {'name': args.label1, 'feat': feat1}

    # Save combined csv for quick inspection
    df0 = pd.DataFrame(feat0)
    df0['source'] = args.label0
    df1 = pd.DataFrame(feat1)
    df1['source'] = args.label1
    df = pd.concat([df0, df1], ignore_index=True)
    df.to_csv(os.path.join(args.outdir, 'combined_features.csv'), index=False)

    # Stats and plots
    plot_mean_std(a, b, [args.label0, args.label1], args.outdir)
    plot_heatmap_mean(a, b, args.outdir)
    plot_fft_of_mean(a, b, args.outdir)

    # Combined embedding
    X = np.vstack([feat0, feat1])
    y = np.hstack([np.zeros(feat0.shape[0], dtype=int), np.ones(feat1.shape[0], dtype=int)])
    names = [args.label0, args.label1]
    embed_and_plot(X, y, names, args.outdir, method='pca')
    embed_and_plot(X, y, names, args.outdir, method='tsne', sample_limit=args.max_samples_tsne)

    print('Analysis complete. Figures and CSV saved to', args.outdir)


if __name__ == '__main__':
    main()
