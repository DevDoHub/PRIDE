#!/usr/bin/env python3
"""
Step 0: 特征提取
从训练好的模型中提取所有 Expert + Agg 特征、EMD 权重、BN 参数。
保存到 META_EXPERIMENTS/data/ 供后续实验使用。

Usage:
    cd /root/reid-strong-baseline
    python META_EXPERIMENTS/step0_extract_features.py
"""

import os
import sys
import copy
import logging
import time
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# === 项目路径 ===
PROJECT_ROOT = '/root/reid-strong-baseline'
sys.path.insert(0, PROJECT_ROOT)

from config import cfg
from data import make_data_loader
from modeling import build_model
from data.datasets.eval_reid import eval_func

# === 配置 ===
MODEL_PATH = os.path.join(PROJECT_ROOT, 'resnet50_model_110.pth')
CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs/meta_multi_expert.yml')
SAVE_DIR = os.path.join(PROJECT_ROOT, 'META_EXPERIMENTS/data')
LOG_DIR = os.path.join(PROJECT_ROOT, 'META_EXPERIMENTS/logs')

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def setup_logger(name, log_file):
    """配置 logger，同时输出到终端和文件"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []  # 清除旧的 handler
    
    formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # 文件 handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    # 终端 handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    return logger


def main():
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(LOG_DIR, f'step0_extract_{timestamp}.log')
    logger = setup_logger('step0', log_file)
    
    logger.info("=" * 80)
    logger.info("Step 0: 特征提取")
    logger.info(f"模型: {MODEL_PATH}")
    logger.info(f"保存目录: {SAVE_DIR}")
    logger.info(f"日志: {log_file}")
    logger.info("=" * 80)
    
    # ============ 1. 加载模型和数据 ============
    cfg.merge_from_file(CONFIG_PATH)
    cfg.MODEL.PRETRAIN_CHOICE = 'self'
    cfg.MODEL.PRETRAIN_PATH = ''
    cfg.MODEL.DEVICE = 'cuda'
    cfg.freeze()
    
    _, val_loader, num_query, nc, nd, dnc = make_data_loader(cfg)
    model = build_model(cfg, nc, num_domains=nd, domain_num_classes=dnc)
    model.load_param(MODEL_PATH)
    model.cuda().eval()
    
    total_samples = len(val_loader.dataset)
    num_gallery = total_samples - num_query
    logger.info(f"数据集: query={num_query}, gallery={num_gallery}, total={total_samples}")
    
    # ============ 2. 提取特征 ============
    logger.info("\n[提取特征] Forward all experts + aggregation...")
    
    feats_e1_list, feats_e2_list, feats_e3_list, feats_agg_list = [], [], [], []
    emd_w_list = []
    pids_list, camids_list = [], []
    
    with torch.no_grad():
        for imgs, pids, camids in tqdm(val_loader, desc="Extracting"):
            B = imgs.size(0)
            imgs = imgs.cuda()
            x = (imgs - model.pixel_mean) / model.pixel_std
            
            # Forward 3 experts + collect IN stats for EMD
            x_e1 = model.base(x, ids=1)
            model.get_in_expert_list(1)
            
            x_e2 = model.base(x, ids=2)
            model.get_in_expert_list(2)
            
            x_e3 = model.base(x, ids=3)
            model.get_in_expert_list(3)
            
            # Aggregation
            x_agg = model.base_agg(model.base(x, ids=4))
            
            # Collect BN stats for EMD
            model.get_bn_list()
            
            # EMD weights（与模型推理完全一致的计算方式）
            EMD_e1 = model._calculate_emd_distance_training(1)
            EMD_e2 = model._calculate_emd_distance_training(2)
            EMD_e3 = model._calculate_emd_distance_training(3)
            
            # META 原始顺序: n1=EMD_E2, n2=EMD_E3, n3=EMD_E1
            # aff[:,0]->E2, aff[:,1]->E3, aff[:,2]->E1
            n1 = EMD_e2.sum(-1, keepdim=True)
            n2 = EMD_e3.sum(-1, keepdim=True)
            n3 = EMD_e1.sum(-1, keepdim=True)
            emd_w = F.softmax(torch.cat((n1, n2, n3), dim=-1), dim=-1)  # (B, 3)
            
            # GAP (过完 GAP 但没过 BN)
            g1 = model.gap(x_e1).view(B, -1).cpu()
            g2 = model.gap(x_e2).view(B, -1).cpu()
            g3 = model.gap(x_e3).view(B, -1).cpu()
            g_agg = model.gap(x_agg).view(B, -1).cpu()
            
            feats_e1_list.append(g1)
            feats_e2_list.append(g2)
            feats_e3_list.append(g3)
            feats_agg_list.append(g_agg)
            emd_w_list.append(emd_w.cpu())
            pids_list.extend(np.asarray(pids))
            camids_list.extend(np.asarray(camids))
    
    # 拼接
    feats_e1 = torch.cat(feats_e1_list).numpy()      # (N, 2048)
    feats_e2 = torch.cat(feats_e2_list).numpy()      # (N, 2048)
    feats_e3 = torch.cat(feats_e3_list).numpy()      # (N, 2048)
    feats_agg = torch.cat(feats_agg_list).numpy()    # (N, 2048)
    emd_weights = torch.cat(emd_w_list).numpy()      # (N, 3)  [E2_w, E3_w, E1_w]
    pids = np.asarray(pids_list)
    camids = np.asarray(camids_list)
    
    logger.info(f"特征维度: {feats_e1.shape}")
    logger.info(f"EMD weights 维度: {emd_weights.shape}")
    
    # ============ 3. 保存 BN 参数 ============
    logger.info("\n[保存 BN 参数]...")
    bn_params = {}
    
    for bn_name in ['bottleneck_f_final', 'bottleneck_f_final_test', 'bottleneck_agg',
                     'bottleneck_expert1', 'bottleneck_expert2', 'bottleneck_expert3']:
        bn = getattr(model, bn_name)
        bn_params[bn_name] = {
            'weight': bn.weight.data.cpu(),        # gamma
            'bias': bn.bias.data.cpu() if bn.bias is not None else torch.zeros(bn.num_features),
            'running_mean': bn.running_mean.cpu(),
            'running_var': bn.running_var.cpu(),
            'eps': bn.eps,
            'num_features': bn.num_features,
        }
        logger.info(f"  {bn_name}: mean_avg={bn.running_mean.mean():.6f}, var_avg={bn.running_var.mean():.6f}")
    
    # ============ 4. Sanity Check ============
    logger.info("\n[Sanity Check]")
    
    from numpy.linalg import norm
    
    # 取前1000个样本做相似度检查
    n_check = min(1000, len(feats_e1))
    f1n = feats_e1[:n_check] / (norm(feats_e1[:n_check], axis=1, keepdims=True) + 1e-12)
    f2n = feats_e2[:n_check] / (norm(feats_e2[:n_check], axis=1, keepdims=True) + 1e-12)
    f3n = feats_e3[:n_check] / (norm(feats_e3[:n_check], axis=1, keepdims=True) + 1e-12)
    fan = feats_agg[:n_check] / (norm(feats_agg[:n_check], axis=1, keepdims=True) + 1e-12)
    
    cos_e1e2 = (f1n * f2n).sum(1).mean()
    cos_e1e3 = (f1n * f3n).sum(1).mean()
    cos_e2e3 = (f2n * f3n).sum(1).mean()
    logger.info(f"  cos(E1,E2)={cos_e1e2:.4f}, cos(E1,E3)={cos_e1e3:.4f}, cos(E2,E3)={cos_e2e3:.4f}")
    
    assert cos_e1e2 < 0.999, "BUG: E1==E2, features identical!"
    assert cos_e1e3 < 0.999, "BUG: E1==E3, features identical!"
    logger.info("  ✓ Expert 特征确实不同")
    
    # ⭐ 关键检查：Agg vs Expert融合 的相似度分布
    # 用 EMD 权重融合: aff[:,0]->E2, aff[:,1]->E3, aff[:,2]->E1
    feat_fused = (emd_weights[:n_check, 0:1] * feats_e2[:n_check] +
                  emd_weights[:n_check, 1:2] * feats_e3[:n_check] +
                  emd_weights[:n_check, 2:3] * feats_e1[:n_check])
    feat_fused_n = feat_fused / (norm(feat_fused, axis=1, keepdims=True) + 1e-12)
    
    cos_agg_fused = (fan * feat_fused_n).sum(1)
    logger.info(f"  cos(Agg, Expert_fused) 分布: mean={cos_agg_fused.mean():.4f}, "
                f"std={cos_agg_fused.std():.4f}, min={cos_agg_fused.min():.4f}, "
                f"max={cos_agg_fused.max():.4f}")
    
    if cos_agg_fused.mean() > 0.95:
        logger.info("  ⚠️ Agg 和 Expert_fused 高度相似 (cos>0.95)，Expert 可能冗余")
    elif cos_agg_fused.mean() > 0.85:
        logger.info("  📊 Agg 和 Expert_fused 中等相似，可能有部分互补信息")
    else:
        logger.info("  ✓ Agg 和 Expert_fused 差异明显，可能有互补信息")
    
    # EMD 权重分布
    logger.info(f"\n  EMD 权重统计:")
    logger.info(f"    E2(CSYSU): mean={emd_weights[:,0].mean():.4f}, std={emd_weights[:,0].std():.4f}")
    logger.info(f"    E3(CUHK03): mean={emd_weights[:,1].mean():.4f}, std={emd_weights[:,1].std():.4f}")
    logger.info(f"    E1(MSMT):  mean={emd_weights[:,2].mean():.4f}, std={emd_weights[:,2].std():.4f}")
    
    # ============ 5. 保存 ============
    logger.info("\n[保存文件]...")
    
    feat_path = os.path.join(SAVE_DIR, 'features.npz')
    np.savez(feat_path,
             feats_e1=feats_e1,       # Expert1 (MSMT17)
             feats_e2=feats_e2,       # Expert2 (CUHK-SYSU)
             feats_e3=feats_e3,       # Expert3 (CUHK03)
             feats_agg=feats_agg,     # Aggregation
             emd_weights=emd_weights, # (N, 3) 顺序: [E2, E3, E1]
             pids=pids,
             camids=camids,
             num_query=num_query)
    logger.info(f"  特征: {feat_path} ({os.path.getsize(feat_path) / 1e6:.1f} MB)")
    
    bn_path = os.path.join(SAVE_DIR, 'bn_params.pth')
    torch.save(bn_params, bn_path)
    logger.info(f"  BN 参数: {bn_path}")
    
    # 同时保存 BN module 的完整状态（用于 matched-BN 实验）
    bn_modules_path = os.path.join(SAVE_DIR, 'bn_modules.pth')
    bn_modules = {}
    for bn_name in ['bottleneck_f_final', 'bottleneck_f_final_test', 'bottleneck_agg']:
        bn_modules[bn_name] = copy.deepcopy(getattr(model, bn_name)).cpu()
    torch.save(bn_modules, bn_modules_path)
    logger.info(f"  BN modules: {bn_modules_path}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Step 0 完成！")
    logger.info(f"样本数: query={num_query}, gallery={num_gallery}, total={total_samples}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
