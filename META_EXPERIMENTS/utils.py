#!/usr/bin/env python3
"""
公共工具函数，被所有实验脚本 import 使用。
不要复制项目代码——直接 import。
"""

import os
import sys
import copy
import logging
import time
import numpy as np
import torch
import torch.nn as nn

# === 项目路径 ===
PROJECT_ROOT = '/root/reid-strong-baseline'
sys.path.insert(0, PROJECT_ROOT)

from data.datasets.eval_reid import eval_func

# === 数据路径 ===
DATA_DIR = os.path.join(PROJECT_ROOT, 'META_EXPERIMENTS/data')
LOG_DIR = os.path.join(PROJECT_ROOT, 'META_EXPERIMENTS/logs')
FEAT_PATH = os.path.join(DATA_DIR, 'features.npz')
BN_PARAMS_PATH = os.path.join(DATA_DIR, 'bn_params.pth')
BN_MODULES_PATH = os.path.join(DATA_DIR, 'bn_modules.pth')


def setup_logger(exp_name, log_dir=None):
    """配置 logger，同时输出到终端和文件"""
    if log_dir is None:
        log_dir = LOG_DIR
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{exp_name}_{timestamp}.log')
    
    logger = logging.getLogger(exp_name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    logger.info(f"日志文件: {log_file}")
    return logger


def load_features():
    """加载 Step0 保存的特征"""
    assert os.path.exists(FEAT_PATH), f"特征文件不存在: {FEAT_PATH}\n请先运行 step0_extract_features.py"
    
    data = np.load(FEAT_PATH)
    feats = {
        'e1': data['feats_e1'],         # Expert1 (MSMT17), (N, 2048)
        'e2': data['feats_e2'],         # Expert2 (CUHK-SYSU)
        'e3': data['feats_e3'],         # Expert3 (CUHK03)
        'agg': data['feats_agg'],       # Aggregation
        'emd_weights': data['emd_weights'],  # (N, 3), 顺序: [E2_w, E3_w, E1_w]
        'pids': data['pids'],
        'camids': data['camids'],
        'num_query': int(data['num_query']),
    }
    return feats


def load_bn_params():
    """加载 BN 参数 (dict of numpy arrays)"""
    assert os.path.exists(BN_PARAMS_PATH), f"BN 参数文件不存在: {BN_PARAMS_PATH}"
    return torch.load(BN_PARAMS_PATH, map_location='cpu')


def load_bn_modules():
    """加载完整的 BN nn.Module（用于 matched-BN 实验）"""
    assert os.path.exists(BN_MODULES_PATH), f"BN modules 文件不存在: {BN_MODULES_PATH}"
    return torch.load(BN_MODULES_PATH, map_location='cpu')


def l2_normalize(feats):
    """L2 归一化 (numpy)"""
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    return feats / norms


def apply_bn_numpy(feats, bn_params_dict):
    """手动应用 BN (numpy 版)
    y = gamma * (x - mean) / sqrt(var + eps) + beta
    """
    mean = bn_params_dict['running_mean']
    var = bn_params_dict['running_var']
    gamma = bn_params_dict['weight']
    beta = bn_params_dict['bias']
    eps = bn_params_dict['eps']
    
    # 确保 numpy
    if isinstance(mean, torch.Tensor):
        mean = mean.numpy()
        var = var.numpy()
        gamma = gamma.numpy()
        beta = beta.numpy()
    
    return gamma * (feats - mean) / np.sqrt(var + eps) + beta


def recalibrate_bn(bn_module, features_gallery, batch_size=256):
    """用 gallery 特征重新校准 BN 的 running stats，保留学到的 gamma/beta
    
    Args:
        bn_module: nn.BatchNorm1d module (会被 deepcopy，不改原始)
        features_gallery: (N_gallery, 2048) numpy array
        batch_size: 校准时的 batch size
    
    Returns:
        校准后的 bn module (eval mode)
    """
    bn = copy.deepcopy(bn_module)
    bn.weight.requires_grad_(False)   # 冻结 gamma
    bn.bias.requires_grad_(False)     # 冻结 beta
    bn.train()                         # train mode 才会更新 running stats
    bn.running_mean.zero_()
    bn.running_var.fill_(1)
    bn.momentum = None                 # 使用累积均值，不用 EMA
    
    # 转成 tensor
    if isinstance(features_gallery, np.ndarray):
        features_gallery = torch.from_numpy(features_gallery).float()
    
    with torch.no_grad():
        for i in range(0, len(features_gallery), batch_size):
            batch = features_gallery[i:i + batch_size]
            bn(batch)
    
    bn.eval()
    return bn


def apply_bn_module(feats_np, bn_module):
    """用 PyTorch BN module 处理 numpy 特征
    
    Args:
        feats_np: (N, D) numpy array
        bn_module: nn.BatchNorm1d in eval mode
    
    Returns:
        (N, D) numpy array
    """
    bn_module.eval()
    with torch.no_grad():
        feats_t = torch.from_numpy(feats_np).float()
        result = bn_module(feats_t)
    return result.numpy()


def evaluate(feats, num_query, pids, camids):
    """标准评测: 计算 mAP 和 Rank-1
    
    Args:
        feats: (N, D) numpy array, 已经 L2 归一化
        num_query: query 数量
        pids, camids: numpy arrays
    
    Returns:
        (mAP, rank1)
    """
    qf = feats[:num_query]
    gf = feats[num_query:]
    q_pids = pids[:num_query]
    g_pids = pids[num_query:]
    q_camids = camids[:num_query]
    g_camids = camids[num_query:]
    
    # 欧氏距离矩阵
    distmat = (np.sum(qf ** 2, axis=1, keepdims=True) +
               np.sum(gf ** 2, axis=1, keepdims=True).T -
               2 * qf @ gf.T)
    
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    return mAP, cmc[0]


def fuse_experts(feats_e1, feats_e2, feats_e3, w_e1, w_e2, w_e3):
    """加权融合 Expert 特征
    
    注意权重语义：w_e1/e2/e3 直接对应 Expert1/2/3
    """
    return w_e1 * feats_e1 + w_e2 * feats_e2 + w_e3 * feats_e3


def fuse_experts_emd(feats_e1, feats_e2, feats_e3, emd_weights):
    """用 EMD 权重逐样本融合
    EMD 权重顺序: [E2_w, E3_w, E1_w]
    """
    return (emd_weights[:, 0:1] * feats_e2 +
            emd_weights[:, 1:2] * feats_e3 +
            emd_weights[:, 2:3] * feats_e1)


def generate_convex_weights(step=0.1):
    """生成凸组合权重网格: w_i >= 0, sum = 1
    返回 (K, 3) 数组，每行 (w_e1, w_e2, w_e3)
    """
    weights = []
    w_range = np.arange(0, 1 + step / 2, step)
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if w3 >= -1e-6 and w3 <= 1 + 1e-6:
                weights.append([np.clip(w1, 0, 1), np.clip(w2, 0, 1), np.clip(w3, 0, 1)])
    return np.array(weights)


def generate_affine_weights(step=0.1, lo=-0.5, hi=1.5):
    """生成仿射组合权重网格: sum = 1, 允许负权重
    返回 (K, 3) 数组，每行 (w_e1, w_e2, w_e3)
    """
    weights = []
    w_range = np.arange(lo, hi + step / 2, step)
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if lo - 1e-6 <= w3 <= hi + 1e-6:
                weights.append([w1, w2, w3])
    return np.array(weights)


def grid_search(feats_e1, feats_e2, feats_e3, weights_grid, num_query, pids, camids,
                logger=None, desc="Search"):
    """网格搜索最优融合权重
    
    Args:
        weights_grid: (K, 3) 每行 (w_e1, w_e2, w_e3)
    
    Returns:
        best_w, best_mAP, best_r1, results_list
    """
    from tqdm import tqdm
    
    best_mAP = 0
    best_w = None
    best_r1 = 0
    results = []
    
    for w_e1, w_e2, w_e3 in tqdm(weights_grid, desc=desc):
        fused = fuse_experts(feats_e1, feats_e2, feats_e3, w_e1, w_e2, w_e3)
        fused_norm = l2_normalize(fused)
        mAP, r1 = evaluate(fused_norm, num_query, pids, camids)
        results.append((w_e1, w_e2, w_e3, mAP, r1))
        
        if mAP > best_mAP:
            best_mAP = mAP
            best_w = (w_e1, w_e2, w_e3)
            best_r1 = r1
    
    if logger:
        logger.info(f"  {desc} 最优: w_E1={best_w[0]:.2f}, w_E2={best_w[1]:.2f}, w_E3={best_w[2]:.2f}")
        logger.info(f"  mAP={best_mAP:.1%}, Rank-1={best_r1:.1%}")
    
    return best_w, best_mAP, best_r1, results
