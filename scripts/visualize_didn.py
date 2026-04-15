"""
DIDN 中间特征可视化
==================
用法:
  python scripts/visualize_didn.py \
      --model_path logs/xxx/best.pth \
      --img1 data/prid_2011/single_shot/cam_a/person_0001.png \
      --img2 data/prid_2011/single_shot/cam_b/person_0001.png \
      --out_dir vis_didn

输出图 (保存到 out_dir/):
  1. gate_distribution.png  - 各 DIDN 层的门控值分布 (g_mu, g_sigma)
  2. feature_map.png         - 单张图在各 DIDN 层的输入/IN后/输出特征图对比
  3. stats_comparison.png    - 两张图在各 DIDN 层的统计量对比 (mu/sigma in vs out)
  4. gate_heatmap.png        - 门控值逐通道热图 (哪些通道被"恢复")
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import torchvision.transforms as T

from modeling.didn import DIDN
from modeling.baseline_v2_dch import BaselineV2_DCH


# ── 图片预处理 ──────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

transform = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


def load_image(path):
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0)  # (1, 3, H, W)


# ── 模型加载 ─────────────────────────────────────────────────────────────────
def build_model(model_path, num_classes=16719, num_domains=4,
                domain_num_classes=None):
    if model_path and os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location='cpu')
        # 整个模型对象直接保存的情况 (torch.save(model, path))
        if isinstance(ckpt, torch.nn.Module):
            print(f'loaded full model from {model_path}')
            ckpt.eval()
            return ckpt
        # state_dict 保存的情况
        model = BaselineV2_DCH(
            num_classes=num_classes,
            last_stride=1,
            model_path='',
            neck='bnneck',
            neck_feat='after',
            model_name='resnet50',
            pretrain_choice='',
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            in_layer4_mode='didn',
        )
        state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace('module.', ''): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f'loaded {model_path}  missing={len(missing)}  unexpected={len(unexpected)}')
        model.eval()
        return model
    else:
        # 随机初始化
        model = BaselineV2_DCH(
            num_classes=num_classes,
            last_stride=1,
            model_path='',
            neck='bnneck',
            neck_feat='after',
            model_name='resnet50',
            pretrain_choice='',
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            in_layer4_mode='didn',
        )
        model.eval()
        return model


# ── 收集 DIDN 中间量 ─────────────────────────────────────────────────────────
def collect_didn_vis(model, imgs):
    """
    imgs: list of (1,3,H,W) tensors
    Returns: list of dicts, one per image.
      Each dict maps layer_name → _vis dict
    """
    # 用类名字符串匹配，避免因 pickle 导致的 isinstance 跨模块失败
    def is_didn(m):
        return type(m).__name__ == 'DIDN'

    results = []
    with torch.no_grad():
        for img in imgs:
            _ = model(img)
            vis_per_layer = {}
            for name, module in model.named_modules():
                if is_didn(module) and hasattr(module, '_vis') and module._vis is not None:
                    vis_per_layer[name] = {k: v.cpu() for k, v in module._vis.items()}
            results.append(vis_per_layer)
    return results


# ── 图1: 门控分布直方图 ───────────────────────────────────────────────────────
def plot_gate_distribution(vis_list, img_labels, out_path):
    """各层 g_mu / g_sigma 的值分布"""
    layer_names = list(vis_list[0].keys())
    n_layers = len(layer_names)
    if n_layers == 0:
        print('no DIDN layers found, skip gate_distribution')
        return

    fig, axes = plt.subplots(n_layers, 2, figsize=(12, 3 * n_layers))
    if n_layers == 1:
        axes = axes[np.newaxis, :]

    colors = ['steelblue', 'tomato', 'seagreen', 'darkorange']
    for row, lname in enumerate(layer_names):
        for col, key in enumerate(['g_mu', 'g_sigma']):
            ax = axes[row, col]
            for i, (vis, label) in enumerate(zip(vis_list, img_labels)):
                if lname not in vis:
                    continue
                vals = vis[lname][key].numpy().flatten()  # (C,)
                ax.hist(vals, bins=40, alpha=0.6, color=colors[i % len(colors)],
                        label=label, density=True)
            ax.set_title(f'{lname} | {key}', fontsize=8)
            ax.set_xlabel('gate value [0,1]')
            ax.set_xlim(0, 1)
            if col == 0:
                ax.set_ylabel('density')
            ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'saved → {out_path}')


# ── 图2: 特征图对比 (单图, 选第一个) ──────────────────────────────────────────
def plot_feature_maps(vis_list, img_labels, out_path, top_k=8):
    """
    每层展示 top_k 个通道的: x_in / x_normed / x_out 特征图
    """
    vis = vis_list[0]
    layer_names = list(vis.keys())
    n_layers = len(layer_names)
    if n_layers == 0:
        print('no DIDN layers found, skip feature_map')
        return

    for lname in layer_names:
        d = vis[lname]
        x_in     = d['x_in'][0]       # (C, H, W)
        x_normed = d['x_normed'][0]
        x_out    = d['x_out'][0]

        C = x_in.shape[0]
        # 选激活能量最大的 top_k 通道
        energy = x_in.abs().mean(dim=[1, 2])
        topk_idx = energy.topk(min(top_k, C)).indices.numpy()

        fig, axes = plt.subplots(3, top_k, figsize=(top_k * 2, 7))
        titles = ['x_in (input)', 'x_normed (after IN)', 'x_out (DIDN output)']
        maps = [x_in, x_normed, x_out]
        for row, (title, fmap) in enumerate(zip(titles, maps)):
            for col, ch in enumerate(topk_idx):
                ax = axes[row, col]
                m = fmap[ch].numpy()
                has_nan = np.isnan(m).any()
                vrange = m.max() - m.min() if not has_nan else 0
                # 统一 colormap 范围，避免常数图全黑；NaN 标记为红色
                vmin, vmax = (m.min(), m.max()) if vrange > 1e-6 else (m.min() - 0.5, m.min() + 0.5)
                cmap = plt.cm.viridis.copy()
                cmap.set_bad(color='red')   # NaN 显示为红色，便于识别
                ax.imshow(m, cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
                ax.axis('off')
                # 子图标题：显示值域和是否有 NaN
                label = f'ch{topk_idx[col]}\n[{m.min():.1f},{m.max():.1f}]'
                if has_nan:
                    label += '\nNaN!'
                ax.set_title(label, fontsize=5)
                if col == 0:
                    ax.set_ylabel(title, fontsize=7)
        safe_name = lname.replace('.', '_')
        layer_out = out_path.replace('.png', f'_{safe_name}.png')
        fig.tight_layout()
        fig.savefig(layer_out, dpi=120)
        plt.close(fig)
        print(f'saved → {layer_out}')


# ── 图3: 统计量对比 (输入 mu/sigma vs 输出 mean/var) ─────────────────────────
def plot_stats_comparison(vis_list, img_labels, out_path):
    """对每张输入图，展示 DIDN 各层的 输入统计量 vs 输出统计量"""
    layer_names = list(vis_list[0].keys())
    n_layers = len(layer_names)
    n_imgs = len(vis_list)
    if n_layers == 0:
        return

    fig, axes = plt.subplots(n_layers, 2, figsize=(14, 3.5 * n_layers))
    if n_layers == 1:
        axes = axes[np.newaxis, :]

    colors = ['steelblue', 'tomato', 'seagreen', 'darkorange']

    for row, lname in enumerate(layer_names):
        for col, (in_key, out_key, xlabel) in enumerate([
            ('mu',    'x_mean_out', 'channel mean'),
            ('sigma', 'x_var_out',  'channel std / var'),
        ]):
            ax = axes[row, col]
            for i, (vis, label) in enumerate(zip(vis_list, img_labels)):
                if lname not in vis:
                    continue
                v_in  = vis[lname][in_key][0].numpy()   # (C,)
                v_out = vis[lname][out_key][0].numpy()

                x = np.arange(len(v_in))
                ax.plot(x, v_in,  '-',  color=colors[i % len(colors)],
                        alpha=0.8, linewidth=1,   label=f'{label} in')
                ax.plot(x, v_out, '--', color=colors[i % len(colors)],
                        alpha=0.6, linewidth=0.8, label=f'{label} out')

            ax.set_title(f'{lname} | {xlabel}', fontsize=8)
            ax.set_xlabel('channel index')
            ax.legend(fontsize=6, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'saved → {out_path}')


# ── 图4: 门控热图 ─────────────────────────────────────────────────────────────
def plot_gate_heatmap(vis_list, img_labels, out_path):
    """
    每层的 g_mu / g_sigma : 行=图片, 列=通道
    颜色越亮 → 该通道统计量被"恢复"越多
    """
    layer_names = list(vis_list[0].keys())
    n_layers = len(layer_names)
    n_imgs = len(vis_list)
    if n_layers == 0:
        return

    fig, axes = plt.subplots(n_layers, 2, figsize=(16, 2.5 * n_layers + 1))
    if n_layers == 1:
        axes = axes[np.newaxis, :]

    for row, lname in enumerate(layer_names):
        for col, key in enumerate(['g_mu', 'g_sigma']):
            ax = axes[row, col]
            mat = []
            for vis in vis_list:
                if lname not in vis:
                    continue
                # 取第一张图的该层该键，shape (B, C) → 取 B=0
                mat.append(vis[lname][key][0].numpy())   # (C,)
            if not mat:
                continue
            mat = np.stack(mat, axis=0)  # (n_imgs, C)
            im = ax.imshow(mat, aspect='auto', cmap='hot', vmin=0, vmax=1,
                           interpolation='nearest')
            ax.set_yticks(range(n_imgs))
            ax.set_yticklabels(img_labels, fontsize=7)
            ax.set_xlabel('channel index', fontsize=7)
            ax.set_title(f'{lname} | {key}', fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'saved → {out_path}')


# ── main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', default='', help='训练好的 .pth 路径，留空则随机初始化')
    p.add_argument('--imgs', nargs='+',
                   default=[
                       'data/prid_2011/single_shot/cam_a/person_0001.png',
                       'data/prid_2011/single_shot/cam_b/person_0001.png',
                   ],
                   help='一张或多张图片路径')
    p.add_argument('--labels', nargs='+', default=None,
                   help='图片标签，默认取文件名')
    p.add_argument('--out_dir', default='vis_didn')
    p.add_argument('--num_classes',   type=int, default=16719)
    p.add_argument('--num_domains',   type=int, default=4)
    p.add_argument('--top_k',         type=int, default=8,
                   help='feature_map 图展示的通道数')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    img_labels = args.labels or [os.path.splitext(os.path.basename(p))[0] for p in args.imgs]

    print('building model ...')
    model = build_model(args.model_path, args.num_classes, args.num_domains)

    print('loading images ...')
    imgs = [load_image(p) for p in args.imgs]

    print('running forward & collecting DIDN internals ...')
    vis_list = collect_didn_vis(model, imgs)

    layer_names = list(vis_list[0].keys()) if vis_list else []
    print(f'found {len(layer_names)} DIDN layers: {layer_names}')
    if not layer_names:
        print('model has no DIDN layers (check in_layer4_mode=didn)')
        return

    plot_gate_distribution(
        vis_list, img_labels,
        os.path.join(args.out_dir, 'gate_distribution.png'))

    plot_feature_maps(
        vis_list, img_labels,
        os.path.join(args.out_dir, 'feature_map.png'),
        top_k=args.top_k)

    plot_stats_comparison(
        vis_list, img_labels,
        os.path.join(args.out_dir, 'stats_comparison.png'))

    plot_gate_heatmap(
        vis_list, img_labels,
        os.path.join(args.out_dir, 'gate_heatmap.png'))

    print(f'\nall figures saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
