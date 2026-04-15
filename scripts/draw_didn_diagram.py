"""
DIDN 论文架构示意图生成脚本
输出: didn_diagram.pdf / didn_diagram.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, ArrowStyle
from matplotlib.patches import ConnectionPatch
import matplotlib.patheffects as pe

# ── 全局样式 ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.linewidth': 0.8,
})

# 颜色方案
C_FEAT   = '#4A90D9'   # 特征图蓝
C_STAT   = '#E8A838'   # 统计量橙
C_GATE   = '#5CB85C'   # 门控绿
C_OUT    = '#9B59B6'   # 输出紫
C_ADV    = '#E74C3C'   # 对抗红
C_ARROW  = '#555555'
C_BGBOX  = '#F7F9FC'
C_BORDER = '#CCCCCC'

def box(ax, x, y, w, h, label, sublabel='', color='#4A90D9', fontsize=8.5,
        text_color='white', radius=0.04, bold=False):
    """圆角矩形 + 文字"""
    fancy = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle=f'round,pad=0.01,rounding_size={radius}',
                           linewidth=1.0, edgecolor='white',
                           facecolor=color, zorder=3)
    ax.add_patch(fancy)
    fw = 'bold' if bold else 'normal'
    ax.text(x, y + (0.012 if sublabel else 0), label,
            ha='center', va='center', fontsize=fontsize,
            color=text_color, fontweight=fw, zorder=4)
    if sublabel:
        ax.text(x, y - 0.055, sublabel, ha='center', va='center',
                fontsize=6.5, color=text_color, alpha=0.85, zorder=4,
                style='italic')

def arrow(ax, x0, y0, x1, y1, label='', color=C_ARROW, lw=1.2,
          arrowstyle='->', mutation_scale=10):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=arrowstyle, color=color,
                                lw=lw, mutation_scale=mutation_scale),
                zorder=5)
    if label:
        mx, my = (x0+x1)/2, (y0+y1)/2
        ax.text(mx + 0.01, my, label, ha='left', va='center',
                fontsize=7, color=color, zorder=6)

def feat_map(ax, x, y, w=0.07, h=0.10, color='#4A90D9', n=3, label='',
             label_below=True):
    """堆叠小矩形模拟feature map"""
    offset = 0.008
    for i in range(n-1, -1, -1):
        dx, dy = i*offset, i*offset
        alpha = 0.55 + 0.15*i
        r = FancyBboxPatch((x - w/2 + dx, y - h/2 + dy), w, h,
                           boxstyle='round,pad=0.005,rounding_size=0.01',
                           linewidth=0.6, edgecolor='white',
                           facecolor=color, alpha=alpha, zorder=3)
        ax.add_patch(r)
    if label:
        yoff = -h/2 - 0.045 if label_below else h/2 + 0.025
        ax.text(x + (n-1)*offset/2, y + yoff, label,
                ha='center', va='center', fontsize=7.5,
                color='#333333', zorder=4)

def brace_label(ax, x, y0, y1, label, side='left'):
    """竖向花括号标签"""
    xoff = -0.025 if side == 'left' else 0.025
    ax.annotate('', xy=(x+xoff, y0), xytext=(x+xoff, y1),
                arrowprops=dict(arrowstyle='<->', color='#888888', lw=0.8))
    ax.text(x + xoff*2.2, (y0+y1)/2, label, ha='center', va='center',
            fontsize=7, color='#555555', rotation=90)


# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.0)
ax.axis('off')

# 背景
bg = FancyBboxPatch((0.01, 0.02), 0.98, 0.96,
                    boxstyle='round,pad=0.01,rounding_size=0.02',
                    linewidth=1, edgecolor=C_BORDER, facecolor=C_BGBOX, zorder=0)
ax.add_patch(bg)

# ── 标题 ────────────────────────────────────────────────────────────────────
ax.text(0.50, 0.94, 'Domain-Identity Disentangled Normalization (DIDN)',
        ha='center', va='center', fontsize=12, fontweight='bold',
        color='#222222', zorder=6)

# ══ 主流程 Y 基线 ══
Y = 0.55   # 主流程中心线
DY = 0.15  # 分支偏移

# ── (0) 输入特征图 x ────────────────────────────────────────────────────────
X0 = 0.07
feat_map(ax, X0, Y, color=C_FEAT, label='$x$\n$(B,C,H,W)$')
arrow(ax, X0+0.045, Y, 0.155, Y, color=C_ARROW)

# ── (1) Instance Norm ────────────────────────────────────────────────────────
X_IN = 0.20
box(ax, X_IN, Y, 0.085, 0.12, 'Instance\nNorm', color='#5B8DB8',
    fontsize=8, bold=False)
feat_map(ax, X_IN+0.09, Y, color='#7EC8E3', label='$x_{normed}$')


# ── (2) 统计量分支 (上方) ──────────────────────────────────────────────────
Y_STAT = Y + 0.25

# 从 x 往上引出统计量
ax.annotate('', xy=(X_IN - 0.005, Y_STAT - 0.06),
            xytext=(X_IN - 0.005, Y + 0.065),
            arrowprops=dict(arrowstyle='->', color=C_STAT, lw=1.1,
                            mutation_scale=10), zorder=5)
ax.text(X_IN - 0.028, (Y + Y_STAT)/2 + 0.02, '$\mu, \sigma$',
        ha='center', va='center', fontsize=9, color=C_STAT, style='italic')

# 统计量框
box(ax, X_IN, Y_STAT, 0.085, 0.10,
    'Spatial Stats', '$\mu,\sigma \in \mathbb{R}^{B\\times C}$',
    color=C_STAT, fontsize=8)

# 统计量 → Gate Net
arrow(ax, X_IN + 0.048, Y_STAT, 0.335, Y_STAT, color=C_STAT)
ax.text(0.295, Y_STAT + 0.025, 'cat$[\mu,\sigma]$',
        ha='center', fontsize=7.5, color=C_STAT)

# ── (3) Gate Network ────────────────────────────────────────────────────────
X_GATE = 0.385
box(ax, X_GATE, Y_STAT, 0.085, 0.10,
    'Gate\nNetwork', '$g_\mu, g_\sigma \in [0,1]^C$',
    color=C_GATE, fontsize=8)

# Gate → 下方 Merge
arrow(ax, X_GATE, Y_STAT - 0.055, X_GATE, Y + 0.07,
      color=C_GATE, label='$g_\mu, g_\sigma$')

# IN输出 → Merge
arrow(ax, X_IN + 0.085 + 0.02, Y, 0.44, Y, color='#7EC8E3')

# ── (4) 选择性恢复 (merge box) ───────────────────────────────────────────────
X_MERGE = 0.49
box(ax, X_MERGE, Y, 0.115, 0.125,
    'Selective\nRestore',
    r'$\gamma + g_\sigma\!\cdot\!\sigma,\ \beta + g_\mu\!\cdot\!\mu$',
    color=C_OUT, fontsize=8, bold=True)

# formula 下方小字
ax.text(X_MERGE, Y - 0.115,
        r'$x_{out} = x_{norm}\cdot(\gamma+g_\sigma\sigma)+(\beta+g_\mu\mu)$',
        ha='center', va='center', fontsize=8, color=C_OUT,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor=C_OUT, alpha=0.9, linewidth=0.8))

# Merge → x_out 特征图
arrow(ax, X_MERGE + 0.063, Y, 0.595, Y, color=C_ARROW)

# ── (5) 输出特征图 x_out ────────────────────────────────────────────────────
X_OUT = 0.635
feat_map(ax, X_OUT, Y, color=C_OUT, label='$x_{out}$\n$(B,C,H,W)$')

# x_out → 下游
arrow(ax, X_OUT + 0.048, Y, 0.72, Y, color=C_ARROW)
box(ax, 0.77, Y, 0.08, 0.10, 'Downstream\nLayers', color='#888888',
    fontsize=8)
arrow(ax, 0.81, Y, 0.865, Y, color=C_ARROW)
feat_map(ax, 0.90, Y, color='#888888', label='Feature')

# ── (6) GRL + Domain Classifier (下方对抗分支) ─────────────────────────────
Y_ADV = Y - 0.30
X_POOL = X_OUT

# x_out → GAP (往下)
ax.annotate('', xy=(X_POOL, Y_ADV + 0.055),
            xytext=(X_POOL, Y - 0.065),
            arrowprops=dict(arrowstyle='->', color=C_ADV, lw=1.1,
                            mutation_scale=10), zorder=5)
ax.text(X_POOL + 0.022, (Y + Y_ADV)/2, 'GAP',
        ha='left', va='center', fontsize=7.5, color=C_ADV)

box(ax, X_POOL, Y_ADV, 0.085, 0.09, 'GRL', color=C_ADV, fontsize=9, bold=True)
ax.text(X_POOL, Y_ADV + 0.075,
        r'$\tilde{x}_{pool}=[\bar{x}_{out}, \widehat{var}(x_{out})]$',
        ha='center', va='center', fontsize=7.5, color=C_ADV)

arrow(ax, X_POOL - 0.048, Y_ADV, 0.53, Y_ADV, color=C_ADV)

box(ax, 0.48, Y_ADV, 0.085, 0.09, 'Domain\nClassifier',
    color='#C0392B', fontsize=8)

arrow(ax, 0.435, Y_ADV, 0.37, Y_ADV, color=C_ADV)
ax.text(0.355, Y_ADV, '$\mathcal{L}_{adv}$', ha='center', va='center',
        fontsize=10, color=C_ADV,
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FDECEA',
                  edgecolor=C_ADV, linewidth=0.8))

# 反向梯度说明
ax.annotate('', xy=(X_POOL - 0.005, Y - 0.075),
            xytext=(X_POOL - 0.005, Y_ADV + 0.052),
            arrowprops=dict(arrowstyle='<-', color=C_ADV, lw=0.8,
                            linestyle='dashed', mutation_scale=8), zorder=5)
ax.text(X_POOL + 0.022, (Y + Y_ADV)/2 - 0.08,
        'GRL\n$\\nabla \\times(-\\alpha)$',
        ha='left', va='center', fontsize=6.5, color=C_ADV, style='italic')

# ── (7) γ/β 可学习参数标注 ──────────────────────────────────────────────────
ax.text(0.435, Y + 0.075, '$\gamma, \\beta$ (learnable)',
        ha='center', va='center', fontsize=7.5, color='#7B4EA6',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#F3EAF9',
                  edgecolor='#9B59B6', linewidth=0.7))
ax.annotate('', xy=(X_MERGE - 0.02, Y + 0.065),
            xytext=(0.435, Y + 0.06),
            arrowprops=dict(arrowstyle='->', color='#9B59B6', lw=0.8,
                            mutation_scale=8), zorder=5)

# ── (8) 图例 ────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(color=C_FEAT,  label='Input Feature'),
    mpatches.Patch(color=C_STAT,  label='Instance Statistics'),
    mpatches.Patch(color=C_GATE,  label='Gate Network'),
    mpatches.Patch(color=C_OUT,   label='Selective Restore / Output'),
    mpatches.Patch(color=C_ADV,   label='Adversarial Branch (GRL)'),
]
ax.legend(handles=legend_items, loc='lower left', fontsize=7.5,
          framealpha=0.9, edgecolor=C_BORDER,
          bbox_to_anchor=(0.02, 0.03), ncol=5)

# ── 保存 ────────────────────────────────────────────────────────────────────
out_png = 'didn_diagram.png'
out_pdf = 'didn_diagram.pdf'
fig.savefig(out_png, dpi=200, bbox_inches='tight', facecolor=C_BGBOX)
fig.savefig(out_pdf, bbox_inches='tight', facecolor=C_BGBOX)
print(f'saved: {out_png}  {out_pdf}')
plt.close()
