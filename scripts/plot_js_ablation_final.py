#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JS Feature Consistency Ablation Study Visualization
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12

# 日志路径
JS_LOG_PATH = "/root/reid-strong-baseline/logs/log.txt"  # 有JS增强
OUTPUT_DIR = Path("/root/reid-strong-baseline/scripts/ablation_figures_js")
OUTPUT_DIR.mkdir(exist_ok=True)


def parse_js_log(log_path):
    """解析JS loss数据"""
    js_loss_data = []
    current_iter = 0
    
    with open(log_path, 'r') as f:
        for line in f:
            # 解析 epoch 和 iter
            epoch_iter_match = re.search(r'Epoch\[(\d+)\] Iter\[(\d+)/(\d+)\]', line)
            if epoch_iter_match:
                epoch = int(epoch_iter_match.group(1))
                iter_in_epoch = int(epoch_iter_match.group(2))
                iters_per_epoch = int(epoch_iter_match.group(3))
                current_iter = (epoch - 1) * iters_per_epoch + iter_in_epoch
            
            # 解析 JS loss
            js_match = re.search(r'\[JS\] loss_js=([0-9.]+)', line)
            if js_match:
                js_loss_data.append((current_iter, float(js_match.group(1))))
    
    return js_loss_data


def plot_js_loss_curve(js_data, output_dir):
    """图1: JS Loss收敛曲线"""
    if not js_data:
        print("No JS loss data found")
        return
    
    iters, js_losses = zip(*js_data)
    
    # 计算滑动平均
    window = 30
    js_losses_smooth = np.convolve(js_losses, np.ones(window)/window, mode='valid')
    iters_smooth = list(iters)[window-1:]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 原始数据（淡色）
    ax.plot(iters, js_losses, alpha=0.3, color='#3498db', linewidth=0.8, label='Raw')
    # 平滑曲线
    ax.plot(iters_smooth, js_losses_smooth, color='#2980b9', linewidth=2.5, label=f'Smoothed (window={window})')
    
    ax.set_xlabel('Training Iterations', fontsize=13)
    ax.set_ylabel('JS Divergence Loss', fontsize=13)
    ax.set_title('JS Feature Consistency Loss During Training', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    
    # 标注收敛值
    final_loss = np.mean(js_losses[-100:])
    ax.axhline(y=final_loss, color='red', linestyle='--', alpha=0.7)
    ax.annotate(f'Converged: {final_loss:.4f}', 
                xy=(iters[-1]*0.7, final_loss+0.005),
                fontsize=11, color='red')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_js_loss_curve.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig_js_loss_curve.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig_js_loss_curve.pdf/png")


def plot_js_ablation_bar(output_dir):
    """图2: 有/无JS对比柱状图 - 双数据集对比"""
    import matplotlib.patches as mpatches
    
    # 数据: Market-1501 和 CUHK03
    datasets = ['Market-1501', 'CUHK03']
    metrics = ['mAP', 'Rank-1']
    
    # [w/o JS, w/ JS] for each dataset
    market_data = {'mAP': [72.0, 75.2], 'Rank-1': [86.8, 88.0]}
    cuhk03_data = {'mAP': [39.1, 41.9], 'Rank-1': [39.4, 42.4]}
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 配色方案 - 更专业的学术配色
    colors_wo = ['#95a5a6', '#bdc3c7']  # 灰色系 - w/o JS
    colors_w = ['#2980b9', '#3498db']   # 蓝色系 - w/ JS
    
    for idx, (ax, dataset) in enumerate(zip(axes, datasets)):
        data = market_data if idx == 0 else cuhk03_data
        
        x = np.arange(len(metrics))
        width = 0.35
        
        # w/o JS bars
        wo_vals = [data['mAP'][0], data['Rank-1'][0]]
        bars1 = ax.bar(x - width/2, wo_vals, width, label='w/o $\mathcal{L}_{JS}$', 
                       color='#7f8c8d', edgecolor='white', linewidth=1.5)
        
        # w/ JS bars
        w_vals = [data['mAP'][1], data['Rank-1'][1]]
        bars2 = ax.bar(x + width/2, w_vals, width, label='w/ $\mathcal{L}_{JS}$', 
                       color='#3498db', edgecolor='white', linewidth=1.5)
        
        # 设置
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(dataset, fontsize=14, fontweight='bold', pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=12)
        ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
        
        # Y轴范围根据数据自适应
        if idx == 0:  # Market
            ax.set_ylim(60, 95)
        else:  # CUHK03
            ax.set_ylim(30, 55)
        
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_axisbelow(True)
        
        # 标注数值和提升
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            h1, h2 = bar1.get_height(), bar2.get_height()
            # 数值标注
            ax.annotate(f'{h1:.1f}', xy=(bar1.get_x() + bar1.get_width()/2, h1),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10, color='#2c3e50')
            ax.annotate(f'{h2:.1f}', xy=(bar2.get_x() + bar2.get_width()/2, h2),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2c3e50')
            # 提升标注
            delta = h2 - h1
            ax.annotate(f'+{delta:.1f}', xy=(bar2.get_x() + bar2.get_width()/2, h2 + 2.5),
                       xytext=(0, 8), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9, fontweight='bold', color='#27ae60')
        
        # 美化边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_js_ablation_bar.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig_js_ablation_bar.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig_js_ablation_bar.pdf/png")


def plot_js_distribution(js_data, output_dir):
    """图3: JS Loss分布变化（训练阶段对比）"""
    if not js_data:
        print("No JS loss data found")
        return
    
    iters, js_losses = zip(*js_data)
    total_len = len(js_losses)
    
    # 分成3个阶段
    stages = [
        ('Early (0-33%)', js_losses[:total_len//3]),
        ('Middle (33-66%)', js_losses[total_len//3:2*total_len//3]),
        ('Late (66-100%)', js_losses[2*total_len//3:])
    ]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    
    for (name, losses), color in zip(stages, colors):
        ax.hist(losses, bins=30, alpha=0.6, color=color, label=f'{name}\n(mean={np.mean(losses):.4f})', edgecolor='white')
    
    ax.set_xlabel('JS Loss', fontsize=13)
    ax.set_ylabel('Frequency', fontsize=13)
    ax.set_title('JS Loss Distribution Across Training Stages', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_js_distribution.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'fig_js_distribution.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: fig_js_distribution.pdf/png")


def main():
    print("=" * 60)
    print("JS Feature Consistency Ablation Visualization")
    print("=" * 60)
    
    # 解析JS数据
    print(f"\nParsing: {JS_LOG_PATH}")
    js_data = parse_js_log(JS_LOG_PATH)
    print(f"  - JS Loss samples: {len(js_data)}")
    
    print(f"\nGenerating figures to: {OUTPUT_DIR}")
    
    # 生成图
    plot_js_loss_curve(js_data, OUTPUT_DIR)
    plot_js_ablation_bar(OUTPUT_DIR)
    plot_js_distribution(js_data, OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("All figures generated!")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
