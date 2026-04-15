"""
GRL 梯度反转结构图 —— 高级论文风格
展示前向传播 + 反向传播中梯度的不同流向
输出: grl_diagram.png / grl_diagram.pdf
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe

# ── 全局字体 ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'cm',
    'font.size': 9,
})

# ── 颜色体系 ────────────────────────────────────────────────────────────────
FWD   = '#2C7BB6'   # 前向 - 蓝
BWD_N = '#1A9641'   # 正向梯度 - 绿
BWD_R = '#D7191C'   # 反向梯度 - 红
GRL_C = '#F5A623'   # GRL 橙
CLF_C = '#7B3F9E'   # 分类器紫
REID_C= '#2C7BB6'   # ReID主流 蓝
BG    = '#FAFBFC'
GRID  = '#E8EDF2'

# ── 工具函数 ────────────────────────────────────────────────────────────────
def rbox(ax, cx, cy, w, h, text, subtext='', color='#4A90D9',
         tc='white', fs=9, bold=False, alpha=1.0, zorder=4, radius=0.025):
    patch = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                           boxstyle=f'round,pad=0.008,rounding_size={radius}',
                           linewidth=1.2, edgecolor='white',
                           facecolor=color, alpha=alpha, zorder=zorder)
    ax.add_patch(patch)
    fw = 'bold' if bold else 'normal'
    yoff = 0.018 if subtext else 0
    ax.text(cx, cy+yoff, text, ha='center', va='center',
            fontsize=fs, color=tc, fontweight=fw, zorder=zorder+1)
    if subtext:
        ax.text(cx, cy-0.028, subtext, ha='center', va='center',
                fontsize=6.5, color=tc, alpha=0.88, style='italic',
                zorder=zorder+1)

def arr(ax, x0, y0, x1, y1, color, lw=1.5, style='->', ms=12,
        ls='solid', zorder=5, label='', label_side='top'):
    ax.annotate('', xy=(x1,y1), xytext=(x0,y0),
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, mutation_scale=ms,
                                linestyle=ls),
                zorder=zorder)
    if label:
        mx, my = (x0+x1)/2, (y0+y1)/2
        dy = 0.022 if label_side=='top' else -0.022
        ax.text(mx, my+dy, label, ha='center', va='center',
                fontsize=7.5, color=color, zorder=zorder+1,
                fontweight='bold')

def wavy_arrow(ax, x0, y0, x1, y1, color, n=40, lw=2.0, amp=0.012, zorder=5):
    """波浪箭头模拟梯度流"""
    t = np.linspace(0, 1, n)
    xs = x0 + t*(x1-x0)
    ys = y0 + t*(y1-y0) + amp*np.sin(t*np.pi*6)
    ax.plot(xs, ys, color=color, lw=lw, zorder=zorder, alpha=0.85)
    # 箭头头
    dx = xs[-1]-xs[-3]; dy = ys[-1]-ys[-3]
    ax.annotate('', xy=(xs[-1], ys[-1]),
                xytext=(xs[-1]-dx*3, ys[-1]-dy*3),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                mutation_scale=12), zorder=zorder)

def glow_box(ax, cx, cy, w, h, color, alpha_outer=0.15, zorder=3):
    """发光晕效果"""
    for i in range(3):
        expand = 0.012*(i+1)
        g = FancyBboxPatch((cx-w/2-expand, cy-h/2-expand),
                           w+2*expand, h+2*expand,
                           boxstyle=f'round,pad=0.008,rounding_size=0.03',
                           linewidth=0, facecolor=color,
                           alpha=alpha_outer*(1-i*0.25), zorder=zorder-i)
        ax.add_patch(g)

# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 7.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.0)
ax.set_facecolor(BG)
ax.axis('off')

# ── 网格背景 ─────────────────────────────────────────────────────────────────
for x in np.arange(0.05, 1.0, 0.05):
    ax.axvline(x, color=GRID, lw=0.4, zorder=0)
for y in np.arange(0.05, 1.0, 0.05):
    ax.axhline(y, color=GRID, lw=0.4, zorder=0)

# ── 标题 ─────────────────────────────────────────────────────────────────────
ax.text(0.50, 0.95, 'Gradient Reversal Layer (GRL) — Forward & Backward Pass',
        ha='center', va='center', fontsize=13, fontweight='bold',
        color='#1A1A2E', zorder=10)
ax.text(0.50, 0.90, 'DIDN Adversarial Training Mechanism',
        ha='center', va='center', fontsize=9.5, color='#555577',
        style='italic', zorder=10)

# ── 分栏标签 ─────────────────────────────────────────────────────────────────
for label, x, color in [('FORWARD  PASS  →', 0.50, FWD),
                          ('BACKWARD  PASS  ←', 0.50, BWD_N)]:
    pass
ax.text(0.03, 0.82, 'FORWARD', fontsize=8, color=FWD, fontweight='bold',
        rotation=90, va='center', alpha=0.7)
ax.text(0.03, 0.38, 'BACKWARD', fontsize=8, color=BWD_R, fontweight='bold',
        rotation=90, va='center', alpha=0.7)

# 分隔线
ax.axhline(0.60, xmin=0.04, xmax=0.96, color='#D0D8E8', lw=1.2,
           linestyle='--', zorder=2)
ax.text(0.97, 0.605, 'fwd/bwd\nboundary', ha='right', va='bottom',
        fontsize=7, color='#AAAACC')

# ══════════════════════════════════════════════════════════════════════════════
# 节点 X 坐标
X = dict(xout=0.12, gap=0.26, grl=0.42, clf=0.58, loss=0.74, label=0.86)
YF = 0.76   # 前向 Y
YB = 0.38   # 反向 Y

# ── 前向传播节点 ──────────────────────────────────────────────────────────────
glow_box(ax, X['xout'], YF, 0.10, 0.12, FWD)
rbox(ax, X['xout'], YF, 0.10, 0.12, '$x_{out}$',
     'DIDN Output\n$(B, C, H, W)$', color=FWD, fs=10, bold=True)

glow_box(ax, X['gap'], YF, 0.10, 0.12, '#4DAACC')
rbox(ax, X['gap'], YF, 0.10, 0.12, 'GAP',
     r'$[\bar{x},\ \mathrm{var}(x)]\in\mathbb{R}^{2C}$',
     color='#4DAACC', fs=9)

glow_box(ax, X['grl'], YF, 0.10, 0.14, GRL_C, alpha_outer=0.2)
rbox(ax, X['grl'], YF, 0.10, 0.14, 'GRL',
     r'$f(x)=x$  (forward)',
     color=GRL_C, fs=10, bold=True, tc='#1A1A1A')

glow_box(ax, X['clf'], YF, 0.10, 0.12, CLF_C)
rbox(ax, X['clf'], YF, 0.10, 0.12, 'Domain\nClassifier',
     'FC→ReLU→FC', color=CLF_C, fs=8.5)

glow_box(ax, X['loss'], YF, 0.10, 0.12, '#C0392B')
rbox(ax, X['loss'], YF, 0.10, 0.12, '$\mathcal{L}_{adv}$',
     'Cross-Entropy\n$CE(\hat{d}, d)$', color='#C0392B', fs=9)

rbox(ax, X['label'], YF, 0.08, 0.10, 'Domain\nLabel $d$',
     color='#888888', fs=8)

# ── 前向箭头 ─────────────────────────────────────────────────────────────────
arr(ax, X['xout']+0.055, YF, X['gap']-0.055, YF, FWD,  lw=2.0, ms=13)
arr(ax, X['gap']+0.055,  YF, X['grl']-0.055, YF, FWD,  lw=2.0, ms=13)
arr(ax, X['grl']+0.055,  YF, X['clf']-0.055, YF, FWD,  lw=2.0, ms=13)
arr(ax, X['clf']+0.055,  YF, X['loss']-0.055,YF, FWD,  lw=2.0, ms=13)
arr(ax, X['label']-0.045,YF, X['loss']+0.055,YF, '#888888', lw=1.5, ms=11)

# 前向标签
for x, txt in [(0.19, 'pooled\nfeature'), (0.34, 'unchanged\nforward'),
               (0.50, 'domain\nlogits'), (0.66, 'loss\ncompute')]:
    ax.text(x, YF+0.105, txt, ha='center', va='center',
            fontsize=6.8, color='#666688', style='italic')

# ── GRL 特殊标注框 ────────────────────────────────────────────────────────────
ax.text(X['grl'], YF+0.135,
        r'$\mathrm{GRL:}\ \frac{\partial \mathcal{L}}{\partial x}|_{bwd} = -\alpha \cdot \frac{\partial \mathcal{L}}{\partial f(x)}$',
        ha='center', va='center', fontsize=8.5, color=GRL_C,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF8E8',
                  edgecolor=GRL_C, linewidth=1.0, alpha=0.95),
        zorder=8)

# ══════════════════════════════════════════════════════════════════════════════
# ── 反向传播节点 ──────────────────────────────────────────────────────────────

# 右侧：分类器得到"正常"梯度（绿）
rbox(ax, X['clf'],  YB, 0.10, 0.12, 'Domain\nClassifier',
     r'$\nabla\theta_{clf}$ (normal)', color=BWD_N, fs=8.5)
rbox(ax, X['loss'], YB, 0.10, 0.12, '$\mathcal{L}_{adv}$',
     'grad source', color='#C0392B', fs=9)

# GRL 反向
glow_box(ax, X['grl'], YB, 0.10, 0.14, BWD_R, alpha_outer=0.22)
rbox(ax, X['grl'], YB, 0.10, 0.14, 'GRL',
     r'$\times\ (-\alpha)$  (backward)',
     color=BWD_R, fs=9.5, bold=True)

# 左侧：x_out 得到"反转"梯度
glow_box(ax, X['xout'], YB, 0.10, 0.12, BWD_R, alpha_outer=0.25)
rbox(ax, X['xout'], YB, 0.10, 0.12, '$x_{out}$',
     r'$-\alpha\nabla_{x_{out}}\mathcal{L}_{adv}$',
     color=BWD_R, fs=9, bold=True)

# GAP 反向
rbox(ax, X['gap'], YB, 0.10, 0.10, 'GAP',
     r'$\nabla$ (normal)', color='#4DAACC', fs=8.5)

# ── 反向箭头 ─────────────────────────────────────────────────────────────────
# loss → clf: 正常梯度（绿）
wavy_arrow(ax, X['loss']-0.055, YB, X['clf']+0.055, YB,
           BWD_N, amp=0.010, lw=2.2)
ax.text((X['loss']+X['clf'])/2, YB+0.075,
        r'$\nabla \theta_{clf}$ (maximize domain accuracy)',
        ha='center', fontsize=7.5, color=BWD_N, fontweight='bold')

# clf → GRL（入口）: 正常梯度（绿）
arr(ax, X['clf']-0.055, YB, X['grl']+0.055, YB,
    BWD_N, lw=2.2, ms=13, style='<-')

# GRL 内部转换标注
ax.annotate('', xy=(X['grl']-0.008, YB+0.025),
            xytext=(X['grl']+0.008, YB+0.025),
            arrowprops=dict(arrowstyle='->', color=BWD_N, lw=1.5, mutation_scale=10))
ax.annotate('', xy=(X['grl']-0.008, YB-0.025),
            xytext=(X['grl']+0.008, YB-0.025),
            arrowprops=dict(arrowstyle='<-', color=BWD_R, lw=1.5, mutation_scale=10))
ax.text(X['grl'], YB, r'$\mathbf{\times(-\alpha)}$',
        ha='center', va='center', fontsize=9, color='white',
        fontweight='bold', zorder=10)

# GRL（出口）→ GAP: 反转梯度（红波浪）
wavy_arrow(ax, X['grl']-0.058, YB, X['gap']+0.058, YB,
           BWD_R, amp=0.013, lw=2.5)
ax.text((X['grl']+X['gap'])/2, YB-0.068,
        r'$-\alpha\cdot\mathbf{g}$ (reversed!)',
        ha='center', fontsize=8, color=BWD_R, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#FDECEA',
                  edgecolor=BWD_R, linewidth=0.8, alpha=0.95))

# GAP → x_out: 反转梯度继续
wavy_arrow(ax, X['gap']-0.058, YB, X['xout']+0.058, YB,
           BWD_R, amp=0.010, lw=2.5)

# ── 垂直连接线（前向与反向节点之间）────────────────────────────────────────
for x_key, yf_off, yb_off, color in [
    ('clf',  -0.06, +0.06, '#AAAACC'),
    ('grl',  -0.07, +0.07, '#CCAA88'),
    ('xout', -0.06, +0.06, '#AAAACC'),
]:
    ax.plot([X[x_key], X[x_key]], [YF+yf_off, YB+yb_off],
            color=color, lw=0.8, linestyle=':', zorder=2, alpha=0.6)

# ── 右侧说明面板 ─────────────────────────────────────────────────────────────
px, py, pw, ph = 0.93, 0.72, 0.145, 0.45
panel = FancyBboxPatch((px-pw/2, py-ph/2), pw, ph,
                        boxstyle='round,pad=0.01,rounding_size=0.015',
                        linewidth=1, edgecolor='#C8D0DC',
                        facecolor='#F0F4FA', alpha=0.97, zorder=6)
ax.add_patch(panel)
ax.text(px, py+ph/2-0.025, 'Key Properties', ha='center', va='center',
        fontsize=8.5, fontweight='bold', color='#333355', zorder=7)

lines = [
    (BWD_N, '● Forward: identity'),
    (BWD_N, '  $f(x) = x$'),
    ('',    ''),
    (BWD_R, '● Backward: flip'),
    (BWD_R, r'  $\nabla x \leftarrow -\alpha \nabla x$'),
    ('',    ''),
    (CLF_C, '● Classifier: normal'),
    (CLF_C, '  gradient ascent'),
    ('',    ''),
    (FWD,   '● x_out: receives'),
    (BWD_R, '  reversed gradient'),
    ('',    ''),
    ('#555', '● Effect: forces'),
    ('#555', '  domain-invariant'),
    ('#555', '  representation'),
]
for i, (c, t) in enumerate(lines):
    if not t: continue
    ax.text(px-pw/2+0.010, py+ph/2-0.07-i*0.028, t,
            ha='left', va='center', fontsize=7.2,
            color=c if c else '#888888', zorder=7)

# ── 底部 Loss 说明 ────────────────────────────────────────────────────────────
ax.text(0.47, 0.065,
        r'$\mathcal{L}_{adv} = \mathrm{CE}(\hat{d},\, d)$'
        r'$\quad\Rightarrow\quad$'
        r'$\theta_{clf}$ maximizes accuracy,'
        r'$\quad\theta_{DIDN}$ minimizes domain discriminability',
        ha='center', va='center', fontsize=9, color='#333333',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                  edgecolor='#B0B8C8', linewidth=1.0, alpha=0.95),
        zorder=8)

# ── 图例 ─────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(color=FWD,   label='Forward pass'),
    mpatches.Patch(color=BWD_N, label='Normal gradient (→ classifier)'),
    mpatches.Patch(color=BWD_R, label='Reversed gradient (→ x_out, ×−α)'),
    mpatches.Patch(color=GRL_C, label='GRL (gradient flip point)'),
    mpatches.Patch(color=CLF_C, label='Domain Classifier'),
]
ax.legend(handles=legend_items, loc='lower left', fontsize=7.5,
          framealpha=0.95, edgecolor='#C8D0DC',
          bbox_to_anchor=(0.04, 0.01), ncol=3)

# ── 保存 ─────────────────────────────────────────────────────────────────────
fig.savefig('grl_diagram.png', dpi=220, bbox_inches='tight', facecolor=BG)
fig.savefig('grl_diagram.pdf', bbox_inches='tight', facecolor=BG)
print('saved: grl_diagram.png  grl_diagram.pdf')
plt.close()
