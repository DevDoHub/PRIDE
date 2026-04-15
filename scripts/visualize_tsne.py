"""
t-SNE 特征分布可视化（论文附录）
==================================
对比 DIDN 前后的特征分布：
  - 按行人ID着色：DIDN 有效 → 同一行人跨摄像头聚在一起
  - 按摄像头着色：DIDN 有效 → 不同摄像头的特征不再分离

输出两张 t-SNE 图：
  1. tsne_by_identity.png  - 按行人着色
  2. tsne_by_camera.png    - 按摄像头着色

用法:
  python scripts/visualize_tsne.py \
      --model_path logs/v2_didn-20260412-2002/resnet50_model_120.pth \
      --query_dir  data/market1501/query \
      --num_ids    20 \
      --out_dir    vis_tsne
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import re
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
from PIL import Image
import torchvision.transforms as T
from sklearn.manifold import TSNE

from modeling.baseline_v2_dch import BaselineV2_DCH


# ── 预处理 ─────────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
transform = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


def load_image(path):
    return transform(Image.open(path).convert('RGB')).unsqueeze(0)


# ── 模型加载 ───────────────────────────────────────────────────────────────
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


# ── 采集特征 ───────────────────────────────────────────────────────────────
def collect_features(model, img_paths, batch_size=32):
    """
    返回:
      feats_out  : (N, D) numpy   - 模型最终输出特征 (neck 后)
      feats_xin  : (N, C) numpy   - layer4 第一个 DIDN 的 x_in  (GAP)
      feats_xout : (N, C) numpy   - layer4 第一个 DIDN 的 x_out (GAP)
    """
    feats_out  = []
    feats_xin  = []
    feats_xout = []

    # hook 抓取第一个 DIDN 的 x_in / x_out
    first_didn_xin  = [None]
    first_didn_xout = [None]
    hooked = [False]

    def hook_fn(module, input, output):
        if not hooked[0] and type(module).__name__ == 'DIDN':
            if hasattr(module, '_vis') and module._vis is not None:
                first_didn_xin[0]  = module._vis['x_in'].mean(dim=[2, 3])   # (B,C) GAP
                first_didn_xout[0] = module._vis['x_out'].mean(dim=[2, 3])
            hooked[0] = True

    handles = []
    for m in model.modules():
        if type(m).__name__ == 'DIDN':
            handles.append(m.register_forward_hook(hook_fn))
            break  # 只 hook 第一个

    with torch.no_grad():
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i:i + batch_size]
            batch = torch.cat([load_image(p) for p in batch_paths], dim=0)
            hooked[0] = False
            out = model(batch)   # (B, num_classes) 或 (B, D)
            # 如果输出是元组，取第一个
            if isinstance(out, (tuple, list)):
                out = out[0]
            feats_out.append(out.cpu().numpy())
            if first_didn_xin[0] is not None:
                feats_xin.append(first_didn_xin[0].cpu().numpy())
                feats_xout.append(first_didn_xout[0].cpu().numpy())

    for h in handles:
        h.remove()

    feats_out  = np.concatenate(feats_out,  axis=0)
    feats_xin  = np.concatenate(feats_xin,  axis=0) if feats_xin  else None
    feats_xout = np.concatenate(feats_xout, axis=0) if feats_xout else None
    return feats_out, feats_xin, feats_xout


# ── 收集 Market1501 query 图片 ─────────────────────────────────────────────
def gather_market_imgs(query_dir, num_ids=20, seed=42):
    """
    按 Market1501 文件名规则 0001_c2s1_xxx.jpg 解析 PID/CamID。
    随机选 num_ids 个行人，每人收集全部 query 图片。
    返回: img_paths, pid_list, cam_list (int)
    """
    pattern = re.compile(r'^(\d+)_c(\d+)')
    imgs = {}   # pid → [(path, cam), ...]
    for fname in sorted(os.listdir(query_dir)):
        m = pattern.match(fname)
        if not m:
            continue
        pid = int(m.group(1))
        cam = int(m.group(2))
        if pid == -1:   # junk
            continue
        imgs.setdefault(pid, []).append((os.path.join(query_dir, fname), cam))

    random.seed(seed)
    chosen_pids = random.sample(sorted(imgs.keys()), min(num_ids, len(imgs)))

    paths, pids, cams = [], [], []
    for pid in chosen_pids:
        for path, cam in imgs[pid]:
            paths.append(path)
            pids.append(pid)
            cams.append(cam)
    return paths, pids, cams


# ── t-SNE 绘图 ─────────────────────────────────────────────────────────────
def run_tsne(feats, perplexity=30, n_iter=1000, seed=42):
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                random_state=seed, init='pca')
    return tsne.fit_transform(feats)


def plot_tsne(emb, color_ids, color_labels, title_suffix, out_path, cmap_name='tab20'):
    """
    emb         : (N, 2) t-SNE 结果
    color_ids   : (N,) 整数标签（用于着色）
    color_labels: dict  id → 显示名称（legend用）
    """
    unique_ids = sorted(set(color_ids))
    cmap = plt.get_cmap(cmap_name)
    id2color = {uid: cmap(i / max(len(unique_ids) - 1, 1))
                for i, uid in enumerate(unique_ids)}

    fig, ax = plt.subplots(figsize=(8, 7))
    for uid in unique_ids:
        mask = np.array(color_ids) == uid
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   color=id2color[uid], s=30, alpha=0.8,
                   label=color_labels.get(uid, str(uid)))

    ax.set_xlabel('t-SNE dim 1', fontsize=10)
    ax.set_ylabel('t-SNE dim 2', fontsize=10)
    ax.tick_params(labelsize=8)

    # legend：行人多时只画色块，不写全名
    if len(unique_ids) <= 20:
        ax.legend(fontsize=7, ncol=2, loc='best',
                  markerscale=1.2, framealpha=0.7)
    else:
        patches = [mpatches.Patch(color=id2color[uid],
                                  label=color_labels.get(uid, str(uid)))
                   for uid in unique_ids]
        ax.legend(handles=patches, fontsize=6, ncol=3, loc='best',
                  framealpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def _draw_cluster_ellipses(ax, emb, pids, pid2c, highlight_n=5):
    """在 ax 上给聚类最紧凑的 highlight_n 个行人画虚线椭圆 + 标注"""
    unique_pids = sorted(set(pids))
    pids_arr = np.array(pids)

    # 计算每个 pid 的聚类紧凑度（平均到中心的距离）
    compactness = {}
    for uid in unique_pids:
        pts = emb[pids_arr == uid]
        if len(pts) < 2:
            continue
        center = pts.mean(axis=0)
        compactness[uid] = np.sqrt(((pts - center) ** 2).sum(axis=1)).mean()

    tight_pids = sorted(compactness, key=compactness.get)[:highlight_n]

    for uid in tight_pids:
        pts = emb[pids_arr == uid]
        center = pts.mean(axis=0)
        # 椭圆半径 = 2σ + 最小padding，确保包住所有点
        rx = max(pts[:, 0].std() * 2.2, 0.5)
        ry = max(pts[:, 1].std() * 2.2, 0.5)
        ellipse = Ellipse(xy=center, width=rx * 2, height=ry * 2,
                          edgecolor=pid2c[uid], facecolor='none',
                          linewidth=1.8, linestyle='--', zorder=4, alpha=0.9)
        ax.add_patch(ellipse)
        # 箭头 + 文字标注，偏移到椭圆边缘外
        offset = np.array([rx + 0.4, ry + 0.3])
        ax.annotate(f'ID-{uid}',
                    xy=center,
                    xytext=center + offset,
                    fontsize=6.5, color=pid2c[uid], fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=pid2c[uid],
                                    lw=1.2, shrinkA=0, shrinkB=2),
                    zorder=5)


def plot_tsne_compare(emb_before, emb_after, pids, cams, out_dir, highlight_n=5):
    """
    2×2 subplot：
      列1 = 前 (x_in)，列2 = 后 (x_out 或 neck feat)
      行1 = 按身份着色，行2 = 按摄像头着色
    After 列的身份图自动标出聚类最紧的 highlight_n 个行人。
    """
    unique_pids = sorted(set(pids))
    unique_cams = sorted(set(cams))

    cmap_id  = plt.get_cmap('tab20')
    cmap_cam = plt.get_cmap('Set1')
    pid2c = {p: cmap_id(i / max(len(unique_pids)-1,1))  for i, p in enumerate(unique_pids)}
    cam2c = {c: cmap_cam(i / max(len(unique_cams)-1,1)) for i, c in enumerate(unique_cams)}

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    col_titles = ['Before DIDN\n(layer4 input, GAP)', 'After DIDN\n(model output feature)']
    row_titles = ['Colored by Identity', 'Colored by Camera']

    for col, emb in enumerate([emb_before, emb_after]):
        for row, (color_ids, color_map, legend_items) in enumerate([
            (pids, pid2c, unique_pids),
            (cams, cam2c, unique_cams),
        ]):
            ax = axes[row, col]
            for uid in legend_items:
                mask = np.array(color_ids) == uid
                label = f'ID-{uid}' if row == 0 else f'Cam{uid}'
                ax.scatter(emb[mask, 0], emb[mask, 1],
                           color=color_map[uid], s=28, alpha=0.85, label=label, zorder=3)
            ax.set_title(f'{col_titles[col]}\n{row_titles[row]}', fontsize=10)
            ax.set_xlabel('dim 1', fontsize=8)
            ax.set_ylabel('dim 2', fontsize=8)
            ax.tick_params(labelsize=7)
            if len(legend_items) <= 12:
                ax.legend(fontsize=6, ncol=2, loc='best', framealpha=0.7)
            # After 列 + 按身份 → 加椭圆标注
            if col == 1 and row == 0:
                _draw_cluster_ellipses(ax, emb, pids, pid2c, highlight_n=highlight_n)

    fig.tight_layout()
    out_path = os.path.join(out_dir, 'tsne_compare.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def make_combined_figure(tsne_compare_path, gate_mu_path, gate_sigma_path, out_path):
    """
    论文用综合图：上半 = t-SNE 对比，下半 = gate 热力图。
    直接拼接图片，不重新绘图。
    """
    tsne_img = np.array(Image.open(tsne_compare_path).convert('RGB'))
    gmu_img  = np.array(Image.open(gate_mu_path).convert('RGB'))
    gsig_img = np.array(Image.open(gate_sigma_path).convert('RGB'))

    # gate 两张横向拼接，宽度对齐 tsne
    target_w = tsne_img.shape[1]
    # resize gate 图到和 tsne 同宽
    def resize_w(arr, w):
        h_ratio = w / arr.shape[1]
        new_h = int(arr.shape[0] * h_ratio)
        return np.array(Image.fromarray(arr).resize((w, new_h), Image.LANCZOS))

    half_w = target_w // 2
    gmu_r  = resize_w(gmu_img,  half_w)
    gsig_r = resize_w(gsig_img, half_w)
    # 高度对齐（取较大值，补白）
    gate_h = max(gmu_r.shape[0], gsig_r.shape[0])
    def pad_h(arr, h):
        if arr.shape[0] >= h:
            return arr
        pad = np.full((h - arr.shape[0], arr.shape[1], 3), 255, dtype=np.uint8)
        return np.vstack([arr, pad])
    gate_row = np.hstack([pad_h(gmu_r, gate_h), pad_h(gsig_r, gate_h)])

    # gate_row 宽度可能因奇偶差1像素，修正
    if gate_row.shape[1] != target_w:
        gate_row = np.array(Image.fromarray(gate_row).resize((target_w, gate_h), Image.LANCZOS))

    combined = np.vstack([tsne_img, gate_row])
    Image.fromarray(combined).save(out_path, dpi=(200, 200))
    print(f'saved → {out_path}')


# ── main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path',  required=True)
    p.add_argument('--query_dir',   default='data/market1501/query')
    p.add_argument('--num_ids',     type=int, default=20, help='随机选几个行人')
    p.add_argument('--seed',        type=int, default=42)
    p.add_argument('--perplexity',  type=int, default=30)
    p.add_argument('--num_classes', type=int, default=16719)
    p.add_argument('--num_domains', type=int, default=4)
    p.add_argument('--out_dir',     default='vis_tsne')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f'gathering {args.num_ids} identities from {args.query_dir} ...')
    paths, pids, cams = gather_market_imgs(args.query_dir, args.num_ids, args.seed)
    print(f'  total images: {len(paths)}  cams: {sorted(set(cams))}')

    print('loading model ...')
    model = build_model(args.model_path, args.num_classes, args.num_domains)

    print('extracting features ...')
    feats_out, feats_xin, feats_xout = collect_features(model, paths)
    print(f'  feats_out  shape: {feats_out.shape}')
    if feats_xin  is not None: print(f'  feats_xin  shape: {feats_xin.shape}')
    if feats_xout is not None: print(f'  feats_xout shape: {feats_xout.shape}')

    # 选用 x_in（DIDN前）和 feats_out（模型最终输出）做对比
    feat_before = feats_xin  if feats_xin  is not None else feats_xout
    feat_after  = feats_out

    print('running t-SNE (before DIDN) ...')
    emb_before = run_tsne(feat_before, perplexity=args.perplexity, seed=args.seed)

    print('running t-SNE (after / model output) ...')
    emb_after  = run_tsne(feat_after,  perplexity=args.perplexity, seed=args.seed)

    print('plotting ...')
    # 2×2 对比图（带椭圆标注）
    plot_tsne_compare(emb_before, emb_after, pids, cams, args.out_dir, highlight_n=5)

    # 单独按身份/摄像头着色（方便论文里单图引用）
    pid2label = {p: f'ID-{p}' for p in set(pids)}
    cam2label = {c: f'Cam{c}' for c in set(cams)}

    plot_tsne(emb_before, pids, pid2label, 'before_by_id',
              os.path.join(args.out_dir, 'tsne_before_by_identity.png'))
    plot_tsne(emb_before, cams, cam2label, 'before_by_cam',
              os.path.join(args.out_dir, 'tsne_before_by_camera.png'), cmap_name='Set1')
    plot_tsne(emb_after,  pids, pid2label, 'after_by_id',
              os.path.join(args.out_dir, 'tsne_after_by_identity.png'))
    plot_tsne(emb_after,  cams, cam2label, 'after_by_cam',
              os.path.join(args.out_dir, 'tsne_after_by_camera.png'), cmap_name='Set1')

    # 尝试拼接综合图（需要 gate 热力图已存在）
    gate_mu   = os.path.join('vis_paper3', 'gate_heatmap_gate_mu.png')
    gate_sig  = os.path.join('vis_paper3', 'gate_heatmap_gate_sigma.png')
    tsne_cmp  = os.path.join(args.out_dir, 'tsne_compare.png')
    if os.path.exists(gate_mu) and os.path.exists(gate_sig):
        make_combined_figure(
            tsne_cmp, gate_mu, gate_sig,
            os.path.join(args.out_dir, 'combined_tsne_gate.png'))
    else:
        print('gate heatmap not found, skip combined figure')
        print(f'  expected: {gate_mu}')

    print(f'\nall figures saved to {args.out_dir}/')


if __name__ == '__main__':
    main()
