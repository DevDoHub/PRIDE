"""
论文附录用 DIDN 特征图可视化
============================
生成 paper-quality 图：展示 DIDN 有效通道的 x_in → x_normed → x_out 变化

选通道策略：按 x_out 能量排序（跳过死通道），展示 DIDN 真正在工作的通道。

用法:
  python scripts/visualize_didn_paper.py \
      --model_path logs/v2_didn-20260412-2002/resnet50_model_120.pth \
      --same_person_imgs  IMG_A1 IMG_A2 \
      --diff_person_img   IMG_B \
      --layer backbone.layer4.1.bn3 \
      --top_k 5 \
      --out_dir vis_paper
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


MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
transform = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


def load_image(path):
    return transform(Image.open(path).convert('RGB')).unsqueeze(0)


def build_model(model_path, num_classes=16719, num_domains=4):
    ckpt = torch.load(model_path, map_location='cpu')
    if isinstance(ckpt, torch.nn.Module):
        ckpt.eval()
        return ckpt
    model = BaselineV2_DCH(
        num_classes=num_classes, last_stride=1, model_path='',
        neck='bnneck', neck_feat='after', model_name='resnet50',
        pretrain_choice='', num_domains=num_domains,
        domain_num_classes=None, in_layer4_mode='didn',
    )
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def get_vis(model, img):
    with torch.no_grad():
        model(img)
    result = {}
    for name, m in model.named_modules():
        if type(m).__name__ == 'DIDN' and hasattr(m, '_vis') and m._vis is not None:
            result[name] = {k: v.cpu() for k, v in m._vis.items()}
    return result


def select_active_channels(vis_dict, layer, top_k=5, min_range=0.3):
    """按 x_out 能量选有效通道，跳过近似死通道（值域 < min_range）"""
    d = vis_dict[layer]
    x_out = d['x_out'][0]   # (C, H, W)
    # 每通道的值域（max-min），死通道接近0
    ch_range = (x_out.max(dim=2).values.max(dim=1).values -
                x_out.min(dim=2).values.min(dim=1).values)  # (C,)
    # 先过滤死通道，再按能量排序
    alive_mask = ch_range > min_range
    energy = x_out.abs().mean(dim=[1, 2])
    energy[~alive_mask] = -1
    topk_idx = energy.topk(min(top_k, alive_mask.sum().item())).indices.numpy()
    return topk_idx


def inv_normalize(img_tensor):
    """反归一化 tensor → uint8 图片 (H,W,3)"""
    t = img_tensor.squeeze(0).permute(1, 2, 0).numpy()  # (H,W,3)
    t = t * np.array(STD) + np.array(MEAN)
    t = np.clip(t * 255, 0, 255).astype(np.uint8)
    return t


def render_fmap(ax, fmap, title, fontsize=7):
    """将单张特征图渲染到 ax，自动调整 vmin/vmax"""
    vmin, vmax = fmap.min(), fmap.max()
    if vmax - vmin < 1e-5:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    ax.imshow(fmap, cmap='viridis', interpolation='nearest', vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=fontsize, pad=2)
    ax.axis('off')


def plot_paper_figure(imgs_tensor, img_labels, vis_list, layer, top_k, out_path):
    """
    论文图主函数。
    布局：
      列 = top_k 个有效通道
      行 = n_imgs × 3（每张图：x_in / x_normed / x_out），每组行之间加分隔线

    同时在最左侧一列加原图缩略图。
    """
    # 选有效通道（基于第一张图的 x_out 能量）
    ch_idx = select_active_channels(vis_list[0], layer, top_k=top_k)
    n_imgs = len(imgs_tensor)
    n_cols = top_k + 1   # +1 为原图列

    row_labels = ['x_in\n(DIDN input)', 'x_normed\n(after IN)', 'x_out\n(DIDN output)']
    keys       = ['x_in', 'x_normed', 'x_out']
    col_colors = ['#2196F3', '#FF9800', '#4CAF50']   # 蓝/橙/绿

    n_rows = n_imgs * 3
    fig = plt.figure(figsize=(n_cols * 1.8, n_rows * 1.9))

    # 为每组图片之间留一点间距
    hspace = 0.08 if n_imgs == 1 else 0.15
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig,
                           hspace=hspace, wspace=0.05,
                           left=0.06, right=0.98, top=0.96, bottom=0.04)

    for img_i, (img_t, label, vis) in enumerate(zip(imgs_tensor, img_labels, vis_list)):
        d = vis[layer]
        base_row = img_i * 3

        # ── 左侧原图 ──────────────────────────────────────────────────────────
        ax_img = fig.add_subplot(gs[base_row:base_row + 3, 0])
        raw = inv_normalize(img_t)
        ax_img.imshow(raw)
        ax_img.axis('off')
        ax_img.set_title(label, fontsize=8, fontweight='bold', pad=4)

        # ── 三行特征图 ─────────────────────────────────────────────────────────
        for row_offset, (key, row_label) in enumerate(zip(keys, row_labels)):
            fmap_all = d[key][0]   # (C, H, W)
            for col_i, ch in enumerate(ch_idx):
                ax = fig.add_subplot(gs[base_row + row_offset, col_i + 1])
                fmap = fmap_all[ch].numpy()
                # 顶部加通道编号（仅第一张图的第一行）
                if img_i == 0 and row_offset == 0:
                    ax.set_title(f'ch {ch}', fontsize=7, color='#333333', pad=2)
                render_fmap(ax, fmap, '', fontsize=6)
                # 最左侧特征列加行标签
                if col_i == 0:
                    ax.set_ylabel(row_label, fontsize=6, rotation=0,
                                  labelpad=50, va='center', ha='right')

        # 图片组之间画分隔线
        if img_i < n_imgs - 1:
            sep_y = 1.0 - (img_i + 1) / n_imgs
            line = plt.Line2D([0.0, 1.0], [sep_y, sep_y],
                              transform=fig.transFigure,
                              color='#AAAAAA', linewidth=0.8, linestyle='--')
            fig.add_artist(line)

    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def plot_gate_heatmap_paper(imgs_tensor, img_labels, vis_list, layer, out_dir, top_sensitive=64):
    """
    论文用 gate 热力图：只展示跨图片方差最大的 top_sensitive 个通道。
    行 = 图片，列 = 最敏感通道，颜色 = gate 值 [0,1]。
    亮 = 该通道统计量被"恢复"多；暗 = 统计量被剥离（更像 IN）。
    """
    for key, title_key in [('g_mu', 'gate_mu'), ('g_sigma', 'gate_sigma')]:
        mat = []
        for vis in vis_list:
            if layer not in vis:
                continue
            mat.append(vis[layer][key][0].numpy())   # (C,)
        if not mat:
            continue
        mat = np.stack(mat, axis=0)   # (n_imgs, C)
        n_imgs, C = mat.shape

        # 按通道方差降序，取最敏感的 top_sensitive 个
        ch_var = mat.var(axis=0)                      # (C,)
        top_idx = np.argsort(ch_var)[::-1][:top_sensitive]
        top_idx_sorted = np.sort(top_idx)             # 保持通道顺序，便于阅读
        mat_top = mat[:, top_idx_sorted]              # (n_imgs, top_sensitive)

        fig, ax = plt.subplots(figsize=(min(top_sensitive / 4, 18), max(n_imgs * 0.9, 2.5)))
        im = ax.imshow(mat_top, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1,
                       interpolation='nearest')
        ax.set_yticks(range(n_imgs))
        ax.set_yticklabels(img_labels, fontsize=9)
        # x 轴标真实通道编号（每隔几个标一次）
        step = max(1, top_sensitive // 16)
        ax.set_xticks(range(0, top_sensitive, step))
        ax.set_xticklabels([str(top_idx_sorted[i]) for i in range(0, top_sensitive, step)],
                           fontsize=7, rotation=45)
        ax.set_xlabel(f'Channel index (top-{top_sensitive} most variable)', fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
        cbar.set_label('Gate value', fontsize=8)

        fig.tight_layout()
        out_path = os.path.join(out_dir, f'gate_heatmap_{title_key}.png')
        fig.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'saved → {out_path}')


def plot_gate_single_sample(img_tensor, img_label, vis, out_dir, top_sensitive=64):
    """
    单张图的 gate 热力图（论文用）。
    行（Y轴）= DIDN 层名（每一层一行）
    列（X轴）= 按方差排序后的 top_sensitive 个通道
    颜色     = gate 值 [0,1]，越亮表示该通道统计量被保留越多

    分 g_mu / g_sigma 各出一张图。
    """
    layer_names = list(vis.keys())
    n_layers = len(layer_names)

    for key, fname in [('g_mu', 'gate_single_mu.png'), ('g_sigma', 'gate_single_sigma.png')]:
        # 收集每层的 gate 向量，shape (n_layers, C)
        mat = []
        labels_y = []
        for lname in layer_names:
            if key not in vis[lname]:
                continue
            g = vis[lname][key][0].numpy()   # (C,)
            mat.append(g)
            # 层名简化显示：backbone.layer4.1.bn2 → L4.1.bn2
            short = lname.replace('backbone.layer4.', 'L4.').replace('backbone.', '')
            labels_y.append(short)

        # 不同层通道数可能不同(bn1/2=512, bn3=2048)，按通道数分组分别画
        from itertools import groupby
        groups = {}
        for lbl, g in zip(labels_y, mat):
            groups.setdefault(g.shape[0], []).append((lbl, g))

        for C, items in sorted(groups.items()):
            layer_labels_g = [x[0] for x in items]
            mat_g = np.stack([x[1] for x in items], axis=0)  # (n, C)
            n_g = mat_g.shape[0]

            top_k_use = min(top_sensitive, C)
            ch_var = mat_g.var(axis=0)
            top_idx = np.argsort(ch_var)[::-1][:top_k_use]
            top_idx_sorted = np.sort(top_idx)
            mat_top = mat_g[:, top_idx_sorted]

            # 按该组内所有 gate 值的百分位数拉伸颜色，避免集中在中间
            vmin_p = np.percentile(mat_top, 5)
            vmax_p = np.percentile(mat_top, 95)

            # 对列（通道）按均值降序排列，让高 gate 集中在左侧，低 gate 在右侧
            col_mean = mat_top.mean(axis=0)
            col_order = np.argsort(col_mean)[::-1]
            mat_sorted = mat_top[:, col_order]
            top_idx_display = top_idx_sorted[col_order]

            fig, ax = plt.subplots(figsize=(14, max(n_g * 0.65, 3.0)))
            im = ax.imshow(mat_sorted, aspect='auto', cmap='RdYlGn',
                           vmin=vmin_p, vmax=vmax_p,
                           interpolation='nearest')

            ax.set_yticks(range(n_g))
            ax.set_yticklabels(layer_labels_g, fontsize=9)
            ax.set_ylabel('DIDN Layer', fontsize=10)

            step = max(1, top_k_use // 16)
            tick_pos = list(range(0, top_k_use, step))
            ax.set_xticks(tick_pos)
            ax.set_xticklabels([str(top_idx_display[i]) for i in tick_pos],
                               fontsize=7, rotation=45)
            ax.set_xlabel(
                f'Channel index (sorted by gate mean, high→low,  C={C})',
                fontsize=9)

            cbar = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.02)
            cbar.set_label(f'Gate value  (colormap: 5th–95th pct  [{vmin_p:.2f}, {vmax_p:.2f}])', fontsize=8)

            fig.tight_layout()
            out_path = os.path.join(out_dir, f'gate_single_{fname.replace(".png","")}_C{C}.png')
            fig.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f'saved → {out_path}')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--imgs',    nargs='+', required=True, help='输入图片路径（推荐3张）')
    p.add_argument('--labels',  nargs='+', default=None,  help='图片标签')
    p.add_argument('--layer',   default='backbone.layer4.1.bn3',
                   help='要可视化的 DIDN 层名，默认 layer4.1.bn3（通常最健康）')
    p.add_argument('--top_k',   type=int, default=5, help='展示的有效通道数')
    p.add_argument('--num_classes',  type=int, default=16719)
    p.add_argument('--num_domains',  type=int, default=4)
    p.add_argument('--out_dir', default='vis_paper')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = args.labels or [os.path.splitext(os.path.basename(p))[0] for p in args.imgs]

    print('loading model ...')
    model = build_model(args.model_path, args.num_classes, args.num_domains)

    print('loading images & forward ...')
    imgs   = [load_image(p) for p in args.imgs]
    vis_list = [get_vis(model, img) for img in imgs]

    available_layers = list(vis_list[0].keys())
    if args.layer not in available_layers:
        print(f'Warning: layer "{args.layer}" not found. Available: {available_layers}')
        args.layer = available_layers[-1]
        print(f'  → using {args.layer} instead')

    safe = args.layer.replace('.', '_')
    out_path = os.path.join(args.out_dir, f'paper_active_channels_{safe}.png')

    print(f'plotting layer: {args.layer}, top_k={args.top_k} active channels ...')
    plot_paper_figure(imgs, labels, vis_list, args.layer, args.top_k, out_path)

    print('plotting gate heatmaps ...')
    plot_gate_heatmap_paper(imgs, labels, vis_list, args.layer, args.out_dir)

    # 单样本版gate热力图（Y轴=层名，更适合论文）
    print('plotting single-sample gate heatmap (all layers) ...')
    plot_gate_single_sample(imgs[0], labels[0], vis_list[0], args.out_dir)

    print('done.')


if __name__ == '__main__':
    main()
