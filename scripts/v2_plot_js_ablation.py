#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JS联合特征增强消融实验可视化
从训练日志中提取数据并生成多种图表
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

# 日志路径
LOG_PATH = "/root/reid-strong-baseline/logs/log.txt"
OUTPUT_DIR = Path("/root/reid-strong-baseline/scripts/ablation_figures_market")
OUTPUT_DIR.mkdir(exist_ok=True)


def parse_log(log_path):
    """解析日志文件，提取关键数据"""
    js_loss_data = []  # (iter, loss_js)
    validation_data = []  # (epoch, mAP, rank1)
    training_loss = []  # (iter, total_loss, acc)
    adv_loss_data = []  # (iter, adv, g_mean, g_std)
    loss_components = []  # (iter, cls_agg, trip_agg, center, cls_expert, trip_expert)
    
    with open(log_path, 'r') as f:
        current_epoch = 0
        current_iter = 0
        for line in f:
            # 解析 JS loss
            js_match = re.search(r'\[JS\] loss_js=([0-9.]+)', line)
            if js_match:
                js_loss_data.append((current_iter, float(js_match.group(1))))
            
            # 解析 epoch 和 iter
            epoch_iter_match = re.search(r'Epoch\[(\d+)\] Iter\[(\d+)/\d+\].*Loss: ([0-9.]+), Acc: ([0-9.]+)', line)
            if epoch_iter_match:
                current_epoch = int(epoch_iter_match.group(1))
                current_iter = (current_epoch - 1) * 1116 + int(epoch_iter_match.group(2))
                training_loss.append((current_iter, float(epoch_iter_match.group(3)), float(epoch_iter_match.group(4))))
            
            # 解析验证结果
            map_match = re.search(r'mAP: ([0-9.]+)%', line)
            if map_match:
                validation_data.append({'epoch': current_epoch, 'mAP': float(map_match.group(1))})
            
            rank1_match = re.search(r'Rank-1\s*:([0-9.]+)%', line)
            if rank1_match and validation_data:
                validation_data[-1]['rank1'] = float(rank1_match.group(1))
            
            # 解析 V2_DCH Loss 详细组件
            iter_match = re.search(r'\[V2_DCH Loss\] iter=(\d+):', line)
            if iter_match:
                current_loss_iter = int(iter_match.group(1))
            
            # cls_agg, trip_agg
            cls_trip_match = re.search(r'cls_agg=([0-9.]+), trip_agg=([0-9.]+)', line)
            if cls_trip_match:
                loss_components.append({
                    'iter': current_loss_iter,
                    'cls_agg': float(cls_trip_match.group(1)),
                    'trip_agg': float(cls_trip_match.group(2))
                })
            
            # center
            center_match = re.search(r'center=([0-9.]+)', line)
            if center_match and loss_components:
                loss_components[-1]['center'] = float(center_match.group(1))
            
            # adv data
            adv_match = re.search(r'adv=([0-9.]+) \(w=.*, g_mean=([0-9.]+), g_std=([0-9.]+)\)', line)
            if adv_match:
                adv_loss_data.append((
                    current_loss_iter,
                    float(adv_match.group(1)),
                    float(adv_match.group(2)),
                    float(adv_match.group(3))
                ))
    
    return {
        'js_loss': js_loss_data,
        'validation': validation_data,
        'training_loss': training_loss,
        'adv_loss': adv_loss_data,
        'loss_components': loss_components
    }


def plot_figure1_js_loss_curve(data, output_dir):
    """
    图1: JS Loss随训练迭代的变化曲线
    展示JS散度损失在训练过程中的收敛趋势
    """
    js_data = data['js_loss']
    if not js_data:
        print("No JS loss data found")
        return
    
    iters, js_losses = zip(*js_data)
    
    # 计算滑动平均
    window = 50
    js_losses_smooth = np.convolve(js_losses, np.ones(window)/window, mode='valid')
    iters_smooth = iters[window-1:]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 原始数据（淡色）
    ax.plot(iters, js_losses, alpha=0.3, color='steelblue', linewidth=0.5, label='Raw JS Loss')
    # 平滑曲线
    ax.plot(iters_smooth, js_losses_smooth, color='darkblue', linewidth=2, label=f'Smoothed (window={window})')
    
    ax.set_xlabel('Training Iterations', fontsize=12)
    ax.set_ylabel('JS Divergence Loss', fontsize=12)
    ax.set_title('JS Divergence Loss During Training', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    
    # 标注关键阶段
    warmup_end = 500
    ax.axvline(x=warmup_end, color='red', linestyle='--', alpha=0.7, label='Warmup End')
    ax.annotate('Warmup\nEnd', xy=(warmup_end, ax.get_ylim()[1]*0.8), 
                fontsize=9, color='red', ha='center')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_js_loss_curve.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig1_js_loss_curve.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig1_js_loss_curve.pdf/png")


def plot_figure2_validation_metrics(data, output_dir):
    """
    图2: mAP和Rank-1随Epoch变化曲线
    展示JS增强对模型性能的影响
    """
    val_data = data['validation']
    if not val_data:
        print("No validation data found")
        return
    
    epochs = [d['epoch'] for d in val_data if 'rank1' in d]
    mAPs = [d['mAP'] for d in val_data if 'rank1' in d]
    rank1s = [d['rank1'] for d in val_data if 'rank1' in d]
    
    # 每10个epoch验证一次，所以epoch是10, 20, 30...
    epochs = list(range(10, 10 * len(mAPs) + 1, 10))
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color1 = '#1f77b4'  # 蓝色
    color2 = '#ff7f0e'  # 橙色
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('mAP (%)', color=color1, fontsize=12)
    line1 = ax1.plot(epochs, mAPs, color=color1, marker='o', markersize=8, 
                     linewidth=2, label='mAP')
    ax1.tick_params(axis='y', labelcolor=color1)
    # 自适应Y轴范围
    y_min = min(min(mAPs), min(rank1s)) - 5
    y_max = max(max(mAPs), max(rank1s)) + 5
    ax1.set_ylim(max(0, y_min), y_max)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Rank-1 (%)', color=color2, fontsize=12)
    line2 = ax2.plot(epochs, rank1s, color=color2, marker='s', markersize=8, 
                     linewidth=2, label='Rank-1')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(max(0, y_min), y_max)
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower right', fontsize=11)
    
    ax1.set_title('Validation Performance with JS Feature Enhancement', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)
    
    # 标注最佳结果
    best_idx = np.argmax(mAPs)
    ax1.annotate(f'Best: {mAPs[best_idx]:.1f}%', 
                xy=(epochs[best_idx], mAPs[best_idx]),
                xytext=(epochs[best_idx]-15, mAPs[best_idx]+2),
                fontsize=10, color=color1,
                arrowprops=dict(arrowstyle='->', color=color1, lw=1.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_validation_metrics.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig2_validation_metrics.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig2_validation_metrics.pdf/png")


def plot_figure3_loss_components(data, output_dir):
    """
    图3: 各损失组件随训练变化
    展示cls_agg, trip_agg, center和adv loss的变化
    """
    loss_comp = data['loss_components']
    adv_data = data['adv_loss']
    
    if not loss_comp:
        print("No loss component data found")
        return
    
    iters = [d['iter'] for d in loss_comp]
    cls_agg = [d['cls_agg'] for d in loss_comp]
    trip_agg = [d['trip_agg'] for d in loss_comp]
    center = [d.get('center', 0) for d in loss_comp]
    
    adv_iters = [d[0] for d in adv_data]
    adv_losses = [d[1] for d in adv_data]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Subplot 1: Classification Loss
    ax1 = axes[0, 0]
    ax1.plot(iters, cls_agg, color='#2ecc71', alpha=0.6, linewidth=0.8)
    window = 30
    cls_smooth = np.convolve(cls_agg, np.ones(window)/window, mode='valid')
    ax1.plot(iters[window-1:], cls_smooth, color='#27ae60', linewidth=2)
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Loss')
    ax1.set_title('(a) Classification Loss (Aggregated)', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Triplet Loss
    ax2 = axes[0, 1]
    ax2.plot(iters, trip_agg, color='#e74c3c', alpha=0.6, linewidth=0.8)
    trip_smooth = np.convolve(trip_agg, np.ones(window)/window, mode='valid')
    ax2.plot(iters[window-1:], trip_smooth, color='#c0392b', linewidth=2)
    ax2.set_xlabel('Iterations')
    ax2.set_ylabel('Loss')
    ax2.set_title('(b) Triplet Loss (Aggregated)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Subplot 3: Center Loss
    ax3 = axes[1, 0]
    ax3.plot(iters, center, color='#9b59b6', alpha=0.6, linewidth=0.8)
    center_smooth = np.convolve(center, np.ones(window)/window, mode='valid')
    ax3.plot(iters[window-1:], center_smooth, color='#8e44ad', linewidth=2)
    ax3.set_xlabel('Iterations')
    ax3.set_ylabel('Loss')
    ax3.set_title('(c) Center Loss', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Subplot 4: Adversarial Loss
    ax4 = axes[1, 1]
    ax4.plot(adv_iters, adv_losses, color='#3498db', alpha=0.6, linewidth=0.8)
    adv_smooth = np.convolve(adv_losses, np.ones(window)/window, mode='valid')
    ax4.plot(adv_iters[window-1:], adv_smooth, color='#2980b9', linewidth=2)
    ax4.set_xlabel('Iterations')
    ax4.set_ylabel('Loss')
    ax4.set_title('(d) Domain Adversarial Loss', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Loss Components During Training with JS Enhancement', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_loss_components.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig3_loss_components.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig3_loss_components.pdf/png")


def plot_figure4_js_histogram(data, output_dir):
    """
    图4: JS Loss分布直方图
    展示训练不同阶段JS loss的分布变化
    """
    js_data = data['js_loss']
    if not js_data:
        print("No JS loss data found")
        return
    
    iters, js_losses = zip(*js_data)
    total_len = len(js_losses)
    
    # 分成4个阶段
    stages = [
        ('0-25%', js_losses[:total_len//4]),
        ('25-50%', js_losses[total_len//4:total_len//2]),
        ('50-75%', js_losses[total_len//2:3*total_len//4]),
        ('75-100%', js_losses[3*total_len//4:])
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
    
    for idx, ((name, losses), ax, color) in enumerate(zip(stages, axes.flat, colors)):
        ax.hist(losses, bins=30, color=color, alpha=0.7, edgecolor='white')
        ax.axvline(np.mean(losses), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {np.mean(losses):.4f}')
        ax.axvline(np.median(losses), color='blue', linestyle=':', linewidth=2,
                   label=f'Median: {np.median(losses):.4f}')
        ax.set_xlabel('JS Loss')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Training Stage: {name}', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('JS Loss Distribution Across Training Stages', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_js_histogram.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig4_js_histogram.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig4_js_histogram.pdf/png")


def plot_figure5_gate_statistics(data, output_dir):
    """
    图5: DIDN门控统计 (g_mean, g_std)
    展示域不变特征学习过程中门控的变化
    """
    adv_data = data['adv_loss']
    if not adv_data:
        print("No adversarial data found")
        return
    
    iters = [d[0] for d in adv_data]
    g_means = [d[2] for d in adv_data]
    g_stds = [d[3] for d in adv_data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    
    window = 30
    
    # Gate Mean
    ax1.plot(iters, g_means, alpha=0.4, color='steelblue', linewidth=0.8)
    g_mean_smooth = np.convolve(g_means, np.ones(window)/window, mode='valid')
    ax1.plot(iters[window-1:], g_mean_smooth, color='darkblue', linewidth=2)
    ax1.set_xlabel('Iterations', fontsize=11)
    ax1.set_ylabel('Gate Mean', fontsize=11)
    ax1.set_title('(a) DIDN Gate Mean', fontweight='bold', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Balanced (0.5)')
    ax1.legend()
    
    # Gate Std
    ax2.plot(iters, g_stds, alpha=0.4, color='#e67e22', linewidth=0.8)
    g_std_smooth = np.convolve(g_stds, np.ones(window)/window, mode='valid')
    ax2.plot(iters[window-1:], g_std_smooth, color='#d35400', linewidth=2)
    ax2.set_xlabel('Iterations', fontsize=11)
    ax2.set_ylabel('Gate Std', fontsize=11)
    ax2.set_title('(b) DIDN Gate Standard Deviation', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Domain-Invariant Gate Statistics During Training', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_gate_statistics.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig5_gate_statistics.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig5_gate_statistics.pdf/png")


def plot_figure6_combined_analysis(data, output_dir):
    """
    图6: JS Loss与验证指标综合分析
    双Y轴展示JS loss收敛与性能提升的关系
    """
    js_data = data['js_loss']
    val_data = data['validation']
    
    if not js_data or not val_data:
        print("Insufficient data for combined analysis")
        return
    
    # 按epoch聚合JS loss (每个epoch约1116 iterations)
    epochs_val = list(range(10, 10 * len(val_data) + 1, 10))
    mAPs = [d['mAP'] for d in val_data if 'rank1' in d]
    
    # 计算每个epoch的平均JS loss
    js_by_epoch = {}
    for iter_num, js_loss in js_data:
        epoch = iter_num // 1116 + 1
        if epoch not in js_by_epoch:
            js_by_epoch[epoch] = []
        js_by_epoch[epoch].append(js_loss)
    
    # 取验证epoch的JS loss均值
    js_means = []
    for e in epochs_val:
        if e in js_by_epoch:
            js_means.append(np.mean(js_by_epoch[e]))
        else:
            # 取附近的
            nearby = [js_by_epoch.get(e-1, []), js_by_epoch.get(e+1, [])]
            combined = nearby[0] + nearby[1]
            js_means.append(np.mean(combined) if combined else 0)
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color1 = '#1f77b4'
    color2 = '#2ecc71'
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('mAP (%)', color=color1, fontsize=12)
    bars = ax1.bar(epochs_val, mAPs, color=color1, alpha=0.7, width=6, label='mAP')
    ax1.tick_params(axis='y', labelcolor=color1)
    # 自适应Y轴范围
    mAP_min = min(mAPs) - 5
    mAP_max = max(mAPs) + 5
    ax1.set_ylim(max(0, mAP_min), mAP_max)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Average JS Loss', color=color2, fontsize=12)
    line = ax2.plot(epochs_val, js_means, color=color2, marker='o', markersize=8, 
                    linewidth=2.5, label='JS Loss')
    ax2.tick_params(axis='y', labelcolor=color2)
    # 自适应Y轴范围
    js_min = min(js_means) * 0.8 if js_means else 0
    js_max = max(js_means) * 1.2 if js_means else 1
    ax2.set_ylim(max(0, js_min), js_max)
    
    ax1.set_title('JS Feature Enhancement: Loss Convergence vs Performance', 
                  fontsize=14, fontweight='bold')
    ax1.set_xticks(epochs_val)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 合并图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color1, alpha=0.7, label='mAP'),
                       plt.Line2D([0], [0], color=color2, marker='o', label='JS Loss')]
    ax1.legend(handles=legend_elements, loc='upper left')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_combined_analysis.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig6_combined_analysis.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig6_combined_analysis.pdf/png")


def main():
    print("=" * 60)
    print("JS Feature Enhancement Ablation Study Visualization")
    print("=" * 60)
    
    print(f"\nParsing log file: {LOG_PATH}")
    data = parse_log(LOG_PATH)
    
    print(f"  - JS Loss samples: {len(data['js_loss'])}")
    print(f"  - Validation records: {len(data['validation'])}")
    print(f"  - Training loss records: {len(data['training_loss'])}")
    print(f"  - Adversarial loss records: {len(data['adv_loss'])}")
    print(f"  - Loss component records: {len(data['loss_components'])}")
    
    print(f"\nGenerating figures to: {OUTPUT_DIR}")
    
    # 生成各个图
    plot_figure1_js_loss_curve(data, OUTPUT_DIR)
    plot_figure2_validation_metrics(data, OUTPUT_DIR)
    plot_figure3_loss_components(data, OUTPUT_DIR)
    plot_figure4_js_histogram(data, OUTPUT_DIR)
    plot_figure5_gate_statistics(data, OUTPUT_DIR)
    plot_figure6_combined_analysis(data, OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
