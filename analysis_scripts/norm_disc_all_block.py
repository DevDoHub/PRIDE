"""
run_all_blocks.py
=================
对全部 16 个 ResNet block (layer1-4) 计算判别力总汇.

在 analyze_eta_squared_mmcc.py 的基础上新增:
  per-channel:
    F_domain     = MS_between / MS_within          (信噪比视角, 不受 SS_total 尺度影响)
    cohens_f     = sqrt(η²/(1-η²))                 (标准化效应量, 等价于 sigma_b/sigma_w)
    sigma_b_dom  = sqrt(SS_between_domain/df_b_dom)  (绝对域信号, GAP 单位, 尺度有关)
    sigma_w_dom  = sqrt(SS_within_domain /df_w_dom)  (域内噪声)
    sigma_b_id   = sqrt(SS_between_pid/df_b)        (绝对 ID 信号, GAP 单位, 尺度有关)
    sigma_w_id   = sqrt(SS_within_pid /df_w)        (域内 ID 噪声)
    gap_std      = 通道 GAP 总 std                  (绝对尺度, near-dead 标志)
    gap_mean / zero_rate                           (通道均值 / GAP<=0 占比)
    reliable     = gap_std>=1e-3 & zero_rate<=0.995 (η² 是否可信)
  block-level (对 C 维 GAP 向量做 L2 归一化后):
    eta2_dom_proj: 域间子空间投影 η²  (K-1=3 维, 精确高效, 捕获跨通道联合判别力)
    trace_F_dom  : trace(MS_b)/trace(MS_w) 多变量 F 统计
    eta2_id_proj : 域内 ID 子空间投影 η² (逐域 max_proj=20 均值)
    trace_F_id   : trace-F for ID (逐域均值)

关键修正 (vs 旧版):
  - eta2_i 改用去单图 PID 版本. 旧 compute_eta2_id_within 保留域内只有 1 张图的 PID,
    单图 PID within 组方差=0 会把方差从 SS_within 挪进 SS_between, 系统性抬高 η²_id
    (本数据集 51% 的域内 PID 是单图). 现与 block-level LDA (cnt>=2) 口径一致.
  - η² 是尺度无关的比率, 无法反映信号绝对大小: near-dead 通道 (如 ch959)
    可有 etaI≈0.5 但绝对信号 sig_b_id 仅活跃通道的 1/7. 同理 domain 侧也可能
    "高 etaD + 低绝对域信号". 新增 sigma_b_dom / sigma_b_id / gap_std / reliable
    左右对称, 弥补这一盲区, 避免把低信号通道误判为强判别通道.

用法:
    python analysis_scripts/norm_disc_all_blocks/run_all_blocks.py

输出:
    analysis_data/norm_disc_all_blocks/summary.txt
    analysis_data/norm_disc_all_blocks/summary.csv
    analysis_data/norm_disc_all_blocks/block_<layer>_<n>.txt  (16 个)
    analysis_data/norm_disc_all_blocks/block_<layer>_<n>_channels.csv
"""

import argparse
import json
import os
import sys
import csv

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

# ── path setup: 走到工程根目录 ──────────────────────────────────────────
_ROOT = os.path.dirname(                          # reid-strong-baseline/
    os.path.dirname(os.path.abspath(__file__))    # analysis_scripts/
)
sys.path.insert(0, _ROOT)

from analysis_scripts.analyze_eta_squared_mmcc import (
    MultiDomainDataset,
    WEIGHT_PATH, MSMT_DIR, CUHK03_DIR, SYSU_DIR, MARKET_DIR,
    IMG_SIZE, PIXEL_MEAN, PIXEL_STD,
    BALANCE_PER_DOMAIN, MAX_PER_PID, TARGET_PER_DOMAIN, RANDOM_SEED,
    compute_eta2, compute_eta2_domain,
    BLOCKS, extract_all_block_features,
)
from data.datasets.cuhk03 import CUHK03
from data.datasets.cuhksysu import CUHKSYSU
from data.datasets.msmt17 import MSMT17

# ── 配置 ────────────────────────────────────────────────────────────────
OUT_DIR    = os.path.join(_ROOT, 'analysis_data', 'norm_disc_all_blocks')
BATCH_SIZE = 64
N_WORKERS  = 4
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
THRESH     = 0.10   # η² 四象限分类阈值


def add_source_train_split(dataset, records, domain_id, domain_name):
    """Add the exact source-train records used by the ReID data loaders."""
    for img_path, pid, _ in records:
        dataset.imgs.append(img_path)
        dataset.domains.append(domain_id)
        dataset.pids.append(pid)
    print('  %-12s %6d source-train images' % (domain_name + ':', len(records)))


# ════════════════════════════ per-channel 统计 ═══════════════════════════

def compute_eta2_id_nosingleton(feats, domains, pids):
    """
    与 compute_eta2_id_within 结构一致 (逐域 η² 再均值), 但丢弃域内只有 1 张图的 PID.
    单图 PID 的 within 组方差恒为 0, 会把方差从 SS_within 挪进 SS_between,
    系统性抬高 η²_id (本数据集 51% 的域内 PID 是单图, 主要来自 CUHK-SYSU).
    这与 block-level LDA 路径 (cnt>=2) 对齐, 消除逐通道 vs block-level 的口径不一致.
    """
    per_dom = []
    for d in np.unique(domains):
        m = domains == d
        fd, pd = feats[m], pids[m]
        uniq, cnt = np.unique(pd, return_counts=True)
        valid = uniq[cnt >= 2]
        if len(valid) < 2:
            continue
        keep = np.isin(pd, valid)
        per_dom.append(compute_eta2(fd[keep], pd[keep]))
    if not per_dom:
        return np.zeros(feats.shape[1], dtype=np.float64)
    return np.mean(per_dom, axis=0).astype(np.float64)


def _id_ss(feats, domains, pids):
    """
    域内 ID 方差分解 (丢弃单图 PID), 跨域池化. 返回 (ss_b, ss_w, df_b, df_w), 各长度 C.
    用于绝对 ID 信号 sigma_b_id = sqrt(ss_b/df_b) (GAP 单位, 尺度有关 → 弥补 η² 尺度无关的盲区).
    """
    C = feats.shape[1]
    ss_b = np.zeros(C, dtype=np.float64)
    ss_w = np.zeros(C, dtype=np.float64)
    df_b = 0
    df_w = 0
    for d in np.unique(domains):
        m = domains == d
        fd, pd = feats[m], pids[m]
        uniq, cnt = np.unique(pd, return_counts=True)
        valid = uniq[cnt >= 2]
        if len(valid) < 2:
            continue
        keep = np.isin(pd, valid)
        fd2, pd2 = fd[keep], pd[keep]
        K = len(valid)
        grand = fd2.mean(0)
        ssb = np.zeros(C, dtype=np.float64)
        for c in valid:
            mm = pd2 == c
            gm = fd2[mm].mean(0)
            ssb += mm.sum() * (gm - grand) ** 2
        ssw = ((fd2 - grand) ** 2).sum(0) - ssb
        ss_b += ssb
        ss_w += ssw
        df_b += K - 1
        df_w += len(fd2) - K
    return ss_b, ss_w, df_b, df_w


def channel_stats(feats, domains, pids):
    """
    feats: (N, C) float64
    返回 dict, 每项为长度 C 的 float64 数组:
        eta2_d, eta2_i, F_dom, cohens_f,
        sigma_b_dom : sqrt(SS_between_domain/df_b_dom)  ← 绝对域信号 (GAP 单位, 尺度有关)
        sigma_w_dom : sqrt(SS_within_domain /df_w_dom)  ← 域内噪声
        sigma_b_id  : sqrt(SS_between_pid/df_b_id)  ← 绝对 ID 信号 (GAP 单位, 尺度有关)
        sigma_w_id  : sqrt(SS_within_pid /df_w_id)  ← 域内 ID 噪声
        gap_std     : 通道 GAP 总 std (绝对尺度, near-dead 标志)
        gap_mean    : 通道 GAP 均值
        zero_rate   : GAP<=0 的图占比 (post-ReLU, 真死通道≈1)
        reliable    : gap_std>=1e-3 & zero_rate<=0.995 (η² 是否可信)
    eta2_i 用去单图 PID 版本, 与 block-level LDA 口径一致.
    """
    N, C = feats.shape
    # Do not hard-code four domains: strict DG analysis uses the three source
    # datasets only, while the legacy descriptive analysis also included the
    # Market target domain.
    K = len(np.unique(domains))

    eta_d = compute_eta2_domain(feats, domains).astype(np.float64)
    eta_i = compute_eta2_id_nosingleton(feats, domains, pids).astype(np.float64)

    # 域内 ID 绝对信号 (去单图 PID, 跨域池化)
    ss_b, ss_w, df_b, df_w = _id_ss(feats, domains, pids)
    sigma_b_id = np.sqrt(np.maximum(ss_b / max(df_b, 1), 0.0))
    sigma_w_id = np.sqrt(np.maximum(ss_w / max(df_w, 1), 0.0))

    # 绝对尺度诊断
    gap_mean  = feats.mean(0)
    gap_std   = feats.std(0)
    zero_rate = (feats <= 0).mean(0)
    reliable  = (gap_std >= 1e-3) & (zero_rate <= 0.995)

    # SS 分解 (用于 F 与 domain 绝对信号)
    grand  = feats.mean(0)
    ss_tot = ((feats - grand) ** 2).sum(0)
    ss_bw  = np.zeros(C, dtype=np.float64)
    for d in np.unique(domains):
        m  = domains == d
        gm = feats[m].mean(0)
        ss_bw += m.sum() * (gm - grand) ** 2
    ss_wn = ss_tot - ss_bw

    F           = (ss_bw / max(K - 1, 1)) / np.maximum(ss_wn / max(N - K, 1), 1e-12)
    cohens_f    = np.sqrt(eta_d / np.maximum(1.0 - eta_d, 1e-9))
    sigma_b_dom = np.sqrt(np.maximum(ss_bw / max(K - 1, 1), 0.0))   # 绝对域信号
    sigma_w_dom = np.sqrt(np.maximum(ss_wn / max(N - K, 1), 0.0))   # 域内噪声

    return {
        'eta2_d': eta_d, 'eta2_i': eta_i, 'F_dom': F, 'cohens_f': cohens_f,
        'sigma_b_dom': sigma_b_dom, 'sigma_w_dom': sigma_w_dom,
        'sigma_b_id': sigma_b_id, 'sigma_w_id': sigma_w_id,
        'gap_mean': gap_mean, 'gap_std': gap_std,
        'zero_rate': zero_rate, 'reliable': reliable,
    }


# ════════════════════════════ block-level 统计 ═══════════════════════════

def _lda_svd(X, labels, max_proj):
    """LDA 共用核心: 返回 (eta2_per_dir, W) 或 (None, None)."""
    classes = np.unique(labels)
    K = len(classes)
    if K < 2 or X.shape[1] < 1:
        return None, None
    grand  = X.mean(0)
    n_k    = np.array([(labels == c).sum() for c in classes], dtype=np.float64)
    mus    = np.array([X[labels == c].mean(0) for c in classes])
    B      = np.sqrt(n_k[:, None]) * (mus - grand)       # (K, D)
    n_proj = min(K - 1, X.shape[1] - 1, X.shape[0] - 1, max_proj)
    if n_proj < 1:
        return None, None
    try:
        _, _, Vt = np.linalg.svd(B, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, None
    W = Vt[:n_proj]                        # (n_proj, D)
    Z = (X - grand) @ W.T                 # (N, n_proj)
    gz     = Z.mean(0)
    ss_tot = ((Z - gz) ** 2).sum(0)
    ss_bw  = np.zeros(n_proj)
    for c in classes:
        m  = labels == c
        gm = Z[m].mean(0)
        ss_bw += m.sum() * (gm - gz) ** 2
    eta2 = ss_bw / np.maximum(ss_tot, 1e-12)  # (n_proj,)
    return eta2, W


def lda_proj_eta2(X, labels, max_proj=20):
    """返回最大 η² (float), 用于 ID 分析."""
    eta2, _ = _lda_svd(X, labels, max_proj)
    return float(eta2.max()) if eta2 is not None else 0.0


def lda_dom_loadings(X, labels, max_proj=3):
    """
    域判别 LDA: 返回 (eta2_max, loadings).
    loadings[c] = |v1[c]|, v1 是使 eta2 最大的判别方向在原始通道空间的分量.
    loading 大 => 该通道对联合域信号贡献大, 即使单通道 etaD 不高.
    """
    eta2, W = _lda_svd(X, labels, max_proj)
    if eta2 is None:
        return 0.0, np.zeros(X.shape[1])
    best     = int(np.argmax(eta2))
    v1       = W[best]              # (D,) 最优判别方向的通道系数
    loadings = np.abs(v1)           # 绝对载荷, 与符号无关
    return float(eta2[best]), loadings


def trace_f(X, labels):
    """
    多变量 trace-F: trace(MS_between) / trace(MS_within).
    直接按通道求 SS 再求和, O(N D), 不需要 D×D 矩阵.
    """
    N, D = X.shape
    classes = np.unique(labels)
    K = len(classes)

    grand  = X.mean(0)
    ss_bw  = np.zeros(D)
    for c in classes:
        m  = labels == c
        gm = X[m].mean(0)
        ss_bw += m.sum() * (gm - grand) ** 2
    ss_tot = ((X - grand) ** 2).sum(0)
    ss_wn  = ss_tot - ss_bw

    MS_b = ss_bw.sum() / max(K - 1, 1)
    MS_w = ss_wn.sum() / max(N - K, 1)
    return float(MS_b / max(MS_w, 1e-12))


def block_level_stats(feats, domains, pids):
    """
    对 C 维 GAP 向量做 L2 归一化后计算 block-level 判别力.
    L2 归一化消除每张图整体激活幅度(亮度)的影响.
    """
    nrm = np.linalg.norm(feats, axis=1, keepdims=True)
    X   = feats / np.maximum(nrm, 1e-8)

    # 域判别 (K=4, 精确, 快) — 同时返回 loading 向量
    eta2_dom, dom_loadings = lda_dom_loadings(X, domains, max_proj=3)
    tF_dom   = trace_f(X, domains)

    # ID 判别 (逐域, 再均值)
    id_eta, id_tF = [], []
    for d in np.unique(domains):
        m = domains == d
        Xd, pd = X[m], pids[m]
        # 只保留有 ≥2 张图的 PID
        uniq, cnt = np.unique(pd, return_counts=True)
        valid = uniq[cnt >= 2]
        if len(valid) < 2:
            continue
        keep = np.isin(pd, valid)
        Xd2, pd2 = Xd[keep], pd[keep]
        id_eta.append(lda_proj_eta2(Xd2, pd2, max_proj=20))
        id_tF.append(trace_f(Xd2, pd2))

    return {
        'eta2_dom_proj': eta2_dom,
        'trace_F_dom':   tF_dom,
        'eta2_id_proj':  float(np.mean(id_eta)) if id_eta else 0.0,
        'trace_F_id':    float(np.mean(id_tF))  if id_tF  else 0.0,
        'dom_loadings':  dom_loadings,          # (C,) per-channel loading
    }


# ════════════════════════════ 输出 ══════════════════════════════════════

def write_block_txt(layer, block_no, C, N, ch, blk, path):
    def quad(d, i):
        if d >= THRESH and i <  THRESH: return 'DomainSpecific'
        if d <  THRESH and i >= THRESH: return 'IDRelevant'
        if d >= THRESH and i >= THRESH: return 'Mixed'
        return 'Noise'
    live  = ch['eta2_d'] > 1e-6
    n_live = int(live.sum())
    eta_d, eta_i = ch['eta2_d'], ch['eta2_i']

    quads = [
        ('DomainSpecific', int(((eta_d >= THRESH) & (eta_i <  THRESH)).sum())),
        ('IDRelevant',     int(((eta_d <  THRESH) & (eta_i >= THRESH)).sum())),
        ('Mixed',          int(((eta_d >= THRESH) & (eta_i >= THRESH)).sum())),
        ('Noise',          int(((eta_d <  THRESH) & (eta_i <  THRESH)).sum())),
    ]

    def ms(arr):
        return (float(arr[live].mean()) if n_live else 0.0, float(arr.max()))

    n_unrel = int((~ch['reliable']).sum())
    lines = [
        '=' * 70,
        '  %s  block%d   C=%d   N=%d' % (layer, block_no, C, N),
        '=' * 70, '',
        '  [per-channel 聚合]  活通道 %d / %d   不可靠(gap_std<1e-3或zero_rate>0.995): %d' % (
            n_live, C, n_unrel),
    ]
    for name, arr in [
        ('eta2_domain',  eta_d),
        ('eta2_id',      eta_i),
        ('sigma_b_dom',  ch['sigma_b_dom']),   # 绝对域信号 (GAP 单位)
        ('sigma_b_id',   ch['sigma_b_id']),   # 绝对 ID 信号 (GAP 单位)
        ('sigma_w_id',   ch['sigma_w_id']),
        ('gap_std',      ch['gap_std']),       # 通道绝对尺度
        ('F_domain',     ch['F_dom']),
        ('cohens_f',     ch['cohens_f']),
    ]:
        m, mx = ms(arr)
        lines.append('    %-14s  mean=%10.4f   max=%10.4f' % (name, m, mx))
    lines.append('    (eta2_id 已去单图PID, 与block-level LDA对齐; sigma_b_dom/id 为绝对量, 弥补η²尺度无关盲区)')

    lines += ['', '  [四象限分布]  thresh=%.2f' % THRESH]
    for name, n in quads:
        lines.append('    %-16s  %4d  (%.1f%%)' % (name, n, 100.0 * n / max(C, 1)))

    # ── 双段排名: 段A 域强ID弱 / 段B ID强域弱 ───────────────────────────
    # 绝对强度主, 比值辅. F_id = (sig_b_id/sig_w_id)^2 (精确 per-channel ID F).
    F_dom   = ch['F_dom']
    F_id    = (ch['sigma_b_id'] / np.maximum(ch['sigma_w_id'], 1e-12)) ** 2
    ratio_DI = F_dom / np.maximum(F_id, 1.0)          # 域优先于ID
    ratio_ID = F_id  / np.maximum(F_dom, 1.0)          # ID优先于域
    rel      = ch['reliable']
    loadings = blk['dom_loadings']

    med_DI = float(np.median(ratio_DI[rel])) if rel.any() else 0.0
    med_ID = float(np.median(ratio_ID[rel])) if rel.any() else 0.0
    mask_dom = rel & (ratio_DI >= med_DI)              # 可靠 + ID偏弱
    mask_id  = rel & (ratio_ID >= med_ID)              # 可靠 + 域偏弱

    def dual_sort(score, mask_pass, fallback):
        passed = np.where(mask_pass)[0]
        failed = np.where(~mask_pass)[0]
        o1 = passed[np.argsort(-score[passed])]
        o2 = failed[np.argsort(-fallback[failed])]
        return np.concatenate([o1, o2])

    order_dom = dual_sort(F_dom, mask_dom, F_dom)      # 段A
    order_id  = dual_sort(F_id,  mask_id,  F_id)        # 段B

    lines += [
        '',
        '  [block-level, C维GAP向量 L2归一化]',
        '    eta2_dom_proj = %.4f   eta2_id_proj = %.4f   trace_F_dom = %.1f   trace_F_id = %.2f' % (
            blk['eta2_dom_proj'], blk['eta2_id_proj'], blk['trace_F_dom'], blk['trace_F_id']),
        '',
        '  [双段排名]  绝对强度主, 比值辅 — 两段各列全部 %d 通道' % C,
        '    段A 域强ID弱 (要抑制): F_dom 降序, 过滤 ratio_DI>=中位%.1f (确保ID弱); 不满足追加在后' % med_DI,
        '    段B ID强域弱 (要保留): F_id  降序, 过滤 ratio_ID>=中位%.1f (确保域弱); 不满足追加在后' % med_ID,
        '    F_id=(sig_b_id/sig_w_id)^2; (off-criteria)=可靠但不满足比值过滤或不可靠, 仅参考.',
        '',
        '=' * 100,
        '  ▌段 A — 域强 ID 弱  (全部 %d 通道, 满足过滤者按 F_dom 降序在前)' % C,
        '=' * 100, '',
        '  %-4s %-5s %-9s %-7s %-9s %-7s %-7s %-7s %-4s %-12s' % (
            'rank', 'ch', 'F_dom', 'F_id', 'ratioDI', 'etaD', 'etaI', 'loading', 'rel', 'quadrant'),
        '  ' + '-' * 88,
    ]
    for r, c in enumerate(order_dom, 1):
        tag = '' if mask_dom[c] else ' (off-criteria)'
        lines.append('  %-4d %-5d %-9.0f %-7.1f %-9.1f %-7.4f %-7.4f %-7.4f %-4s %-12s%s' % (
            r, int(c), float(F_dom[c]), float(F_id[c]), float(ratio_DI[c]),
            float(eta_d[c]), float(eta_i[c]), float(loadings[c]),
            'Y' if bool(rel[c]) else 'N', quad(float(eta_d[c]), float(eta_i[c])), tag))

    lines += [
        '',
        '=' * 100,
        '  ▌段 B — ID 强 域弱  (全部 %d 通道, 满足过滤者按 F_id 降序在前)' % C,
        '=' * 100, '',
        '  %-4s %-5s %-7s %-9s %-9s %-7s %-7s %-7s %-4s %-12s' % (
            'rank', 'ch', 'F_id', 'F_dom', 'ratioID', 'etaD', 'etaI', 'loading', 'rel', 'quadrant'),
        '  ' + '-' * 88,
    ]
    for r, c in enumerate(order_id, 1):
        tag = '' if mask_id[c] else ' (off-criteria)'
        lines.append('  %-4d %-5d %-7.1f %-9.0f %-9.2f %-7.4f %-7.4f %-7.4f %-4s %-12s%s' % (
            r, int(c), float(F_id[c]), float(F_dom[c]), float(ratio_ID[c]),
            float(eta_d[c]), float(eta_i[c]), float(loadings[c]),
            'Y' if bool(rel[c]) else 'N', quad(float(eta_d[c]), float(eta_i[c])), tag))
    lines.append('')

    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_block_csv(layer, block_no, ch, blk, path):
    """
    输出全部 C 个通道的逐行 CSV, 按 loading 从大到小排序.
    列: ch, loading, etaD, etaI, sig_b_dom, sig_b_id, sig_w_id, gap_mean,
        gap_std, zero_rate, F_dom, cohens_f, reliable, quadrant
    """
    eta_d    = ch['eta2_d']
    eta_i    = ch['eta2_i']
    sb_dom   = ch['sigma_b_dom']
    sb_id    = ch['sigma_b_id']
    sw       = ch['sigma_w_id']
    gmean    = ch['gap_mean']
    gstd     = ch['gap_std']
    zr       = ch['zero_rate']
    rel      = ch['reliable']
    F        = ch['F_dom']
    cf       = ch['cohens_f']
    loadings = blk['dom_loadings']
    C        = len(eta_d)
    F_id     = (sb_id / np.maximum(sw, 1e-12)) ** 2
    ratio_DI = F / np.maximum(F_id, 1.0)
    ratio_ID = F_id / np.maximum(F, 1.0)

    def quad(d, i):
        if d >= THRESH and i <  THRESH: return 'DomainSpecific'
        if d <  THRESH and i >= THRESH: return 'IDRelevant'
        if d >= THRESH and i >= THRESH: return 'Mixed'
        return 'Noise'

    order = np.argsort(-F)          # 按 F_dom 降序 (与段A主排序一致)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ch', 'F_dom', 'F_id', 'ratio_DI', 'ratio_ID', 'loading',
                    'etaD', 'etaI', 'sig_b_dom', 'sig_b_id', 'sig_w_id',
                    'gap_mean', 'gap_std', 'zero_rate', 'cohens_f', 'reliable', 'quadrant'])
        for c in order:
            w.writerow([
                int(c),
                '%.4f' % float(F[c]),
                '%.4f' % float(F_id[c]),
                '%.4f' % float(ratio_DI[c]),
                '%.4f' % float(ratio_ID[c]),
                '%.6f' % float(loadings[c]),
                '%.6f' % float(eta_d[c]),
                '%.6f' % float(eta_i[c]),
                '%.6f' % float(sb_dom[c]),
                '%.6f' % float(sb_id[c]),
                '%.6f' % float(sw[c]),
                '%.6f' % float(gmean[c]),
                '%.6f' % float(gstd[c]),
                '%.6f' % float(zr[c]),
                '%.6f' % float(cf[c]),
                1 if bool(rel[c]) else 0,
                quad(float(eta_d[c]), float(eta_i[c])),
            ])


# ════════════════════════════ 主流程 ════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight-path', type=str, default=WEIGHT_PATH)
    parser.add_argument('--out-dir',     type=str, default=OUT_DIR)
    parser.add_argument('--image-height', type=int, default=IMG_SIZE[0])
    parser.add_argument('--image-width',  type=int, default=IMG_SIZE[1])
    parser.add_argument(
        '--source-only', action='store_true',
        help='Use MSMT17, CUHK03 and CUHK-SYSU only; exclude Market1501.'
    )
    parser.add_argument(
        '--layer4-only', action='store_true',
        help='Extract only the three layer4 blocks required by ETA.'
    )
    args = parser.parse_args()
    weight_path = args.weight_path
    out_dir     = args.out_dir

    os.makedirs(out_dir, exist_ok=True)
    print('DEVICE     :', DEVICE)
    print('WEIGHT_PATH:', weight_path)
    print('OUT_DIR    :', out_dir)

    # ── 数据集 ──────────────────────────────────────────────────────────
    transform = T.Compose([
        T.Resize([args.image_height, args.image_width]),
        T.ToTensor(),
        T.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    ds = MultiDomainDataset(transform)
    print('\n▶ 加载数据集 ...')
    if args.source_only:
        data_root = os.path.join(_ROOT, 'data')
        sources = [
            ('MSMT17', MSMT17(root=data_root, verbose=False).train),
            ('CUHK-SYSU', CUHKSYSU(root=data_root, verbose=False).train),
            ('CUHK03', CUHK03(root=data_root, verbose=False).train),
        ]
        for domain_id, (domain_name, records) in enumerate(sources):
            add_source_train_split(ds, records, domain_id, domain_name)
        domain_names = [name for name, _ in sources]
        split_protocol = 'source_train_only'
    else:
        # Legacy descriptive mode retained for reproducing earlier reports.
        ds.add_msmt17(MSMT_DIR,   0)
        ds.add_cuhk03(CUHK03_DIR, 1)
        ds.add_cuhk_sysu(SYSU_DIR,   2)
        ds.add_market1501(MARKET_DIR, 3)
        domain_names = ['MSMT17', 'CUHK03', 'CUHK-SYSU', 'Market1501']
        split_protocol = 'legacy_source_test_plus_target_test'
    if BALANCE_PER_DOMAIN:
        ds.balance_domains(
            max_per_pid=MAX_PER_PID,
            target_per_domain=TARGET_PER_DOMAIN,
            seed=RANDOM_SEED,
        )
    N = len(ds)
    loader = DataLoader(ds, BATCH_SIZE, shuffle=False,
                        num_workers=N_WORKERS, pin_memory=True)
    print('  N=%d' % N)

    # ── 模型 ────────────────────────────────────────────────────────────
    print('\n▶ 加载模型 ...')
    model = torch.load(weight_path, map_location='cpu')
    model.eval().to(DEVICE)

    # ── 一次前向, 提取所有 block 的 GAP 特征 ──────────────────────────
    print('\n▶ 提取所有 block GAP 特征 (一次前向) ...')
    selected_blocks = (
        [block for block in BLOCKS if block[0] == 'layer4']
        if args.layer4_only else BLOCKS
    )
    feats_all, domains, pids, _ = extract_all_block_features(
        model, loader, selected_blocks
    )

    # ── 逐 block 分析 ──────────────────────────────────────────────────
    summary_rows = []
    for (layer, idx) in selected_blocks:
        block_no = idx + 1
        key = (layer, idx)
        f = feats_all[key].astype(np.float64)   # (N, C)
        C = f.shape[1]
        print('\n▶ %-8s block%d  C=%4d' % (layer, block_no, C), flush=True)

        ch  = channel_stats(f, domains, pids)
        blk = block_level_stats(f, domains, pids)
        print('  etaD_mean=%.4f  eta2_dom_proj=%.4f  trace_F_dom=%.2f  eta2_id_proj=%.4f' % (
            float(ch['eta2_d'][ch['eta2_d'] > 1e-6].mean()) if (ch['eta2_d'] > 1e-6).any() else 0.0,
            blk['eta2_dom_proj'], blk['trace_F_dom'], blk['eta2_id_proj'],
        ))

        txt_path = os.path.join(out_dir, 'block_%s_%d.txt' % (layer, block_no))
        csv_ch_path = os.path.join(out_dir, 'block_%s_%d_channels.csv' % (layer, block_no))
        write_block_txt(layer, block_no, C, N, ch, blk, txt_path)
        write_block_csv(layer, block_no, ch, blk, csv_ch_path)
        print('  → %s  +  %s' % (os.path.basename(txt_path), os.path.basename(csv_ch_path)))

        live  = ch['eta2_d'] > 1e-6
        n_live = int(live.sum())
        eta_d, eta_i = ch['eta2_d'], ch['eta2_i']
        sig_b  = ch['sigma_b_id']
        gstd   = ch['gap_std']
        rel    = ch['reliable']
        summary_rows.append({
            'block':         '%s.%d' % (layer, block_no),
            'layer':         layer,
            'block_no':      block_no,
            'C':             C,
            'n_live':        n_live,
            'n_unreliable':  int((~rel).sum()),
            'etaD_mean':     float(eta_d[live].mean()) if n_live else 0.0,
            'etaD_max':      float(eta_d.max()),
            'etaI_mean':     float(eta_i[live].mean()) if n_live else 0.0,
            'etaI_max':      float(eta_i.max()),
            'sigB_dom_mean': float(ch['sigma_b_dom'][live].mean()) if n_live else 0.0,
            'sigB_dom_max':  float(ch['sigma_b_dom'].max()),
            'sigB_id_mean':  float(sig_b[live].mean()) if n_live else 0.0,
            'sigB_id_max':   float(sig_b.max()),
            'gap_std_mean':  float(gstd[live].mean()) if n_live else 0.0,
            'F_dom_mean':    float(ch['F_dom'][live].mean()) if n_live else 0.0,
            'cohensf_mean':  float(ch['cohens_f'][live].mean()) if n_live else 0.0,
            'n_DS':          int(((eta_d >= THRESH) & (eta_i <  THRESH)).sum()),
            'n_IR':          int(((eta_d <  THRESH) & (eta_i >= THRESH)).sum()),
            'n_MX':          int(((eta_d >= THRESH) & (eta_i >= THRESH)).sum()),
            'n_NO':          int(((eta_d <  THRESH) & (eta_i <  THRESH)).sum()),
            'eta2_dom_proj': blk['eta2_dom_proj'],
            'trace_F_dom':   blk['trace_F_dom'],
            'eta2_id_proj':  blk['eta2_id_proj'],
            'trace_F_id':    blk['trace_F_id'],
        })

    # ── summary.txt ────────────────────────────────────────────────────
    hdr = (
        '%-12s %5s %7s %5s'
        '  %9s %9s %9s %9s %9s %9s'
        '  %10s %10s  %10s %10s'
        '  %4s %4s %4s %4s'
    ) % (
        'block', 'C', 'n_live', 'n_un',
        'etaD_mean', 'etaD_max', 'etaI_mean', 'etaI_max', 'sigB_id', 'gap_std',
        'etaD_proj', 'tF_dom', 'etaI_proj', 'tF_id',
        'DS', 'IR', 'MX', 'NO',
    )
    num_domains = len(np.unique(domains))
    lines = [
        '%d domains balanced  N=%d  weight: %s' % (num_domains, N, weight_path),
        '',
        '列说明:',
        '  etaD/etaI _mean/max : per-channel η² 均值/最大值 (etaI 已去单图PID, 与block-level对齐)',
        '  sigB_id              : per-channel 绝对 ID 信号 sqrt(SS_between_pid/df_b) 均值 (GAP单位, 尺度有关)',
        '  gap_std              : per-channel GAP 总 std 均值 (绝对尺度, near-dead 标志)',
        '  n_un                 : 不可靠通道数 (gap_std<1e-3 或 zero_rate>0.995)',
        '  F_dom_mean           : per-channel F-ratio 均值 (信噪比视角, 不受SS_total尺度影响)',
        '  etaD/etaI_proj       : block-level LDA η² (C维L2归一化向量, 捕获跨通道联合判别力)',
        '  tF_dom / tF_id       : block-level trace-F (多变量F统计)',
        '  DS/IR/MX/NO          : 四象限通道数 thresh=%.2f' % THRESH,
        '  ⚠ etaI高但sigB_id小 => 高比率建立在低绝对信号上 (near-dead通道ID判别力名不副实)',
        '',
        hdr,
        '-' * len(hdr),
    ]
    for r in summary_rows:
        lines.append((
            '%-12s %5d %7d %5d'
            '  %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f'
            '  %10.4f %10.4f  %10.4f %10.4f'
            '  %4d %4d %4d %4d'
        ) % (
            r['block'], r['C'], r['n_live'], r['n_unreliable'],
            r['etaD_mean'], r['etaD_max'],
            r['etaI_mean'], r['etaI_max'],
            r['sigB_id_mean'], r['gap_std_mean'],
            r['eta2_dom_proj'], r['trace_F_dom'],
            r['eta2_id_proj'],  r['trace_F_id'],
            r['n_DS'], r['n_IR'], r['n_MX'], r['n_NO'],
        ))

    txt_path = os.path.join(out_dir, 'summary.txt')
    with open(txt_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    # ── summary.csv ────────────────────────────────────────────────────
    csv_path = os.path.join(out_dir, 'summary.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # The training entry point consumes this metadata to prevent accidental
    # target leakage through ETA initialization statistics.
    metadata = {
        'source_only': bool(args.source_only),
        'num_domains': int(num_domains),
        'domain_names': domain_names,
        'split_protocol': split_protocol,
        'num_samples': int(N),
        'image_size': [int(args.image_height), int(args.image_width)],
        'blocks': ['{}.{}'.format(layer, idx + 1)
                   for layer, idx in selected_blocks],
        'weight_path': os.path.abspath(weight_path),
    }
    with open(os.path.join(out_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print('\n' + '\n'.join(lines[-20:]))
    print('\n所有结果在:', out_dir)


if __name__ == '__main__':
    main()
