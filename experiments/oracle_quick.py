#!/usr/bin/env python3
"""
快速Oracle实验：验证凸包限制

策略：
1. 提取并保存Expert特征到文件
2. 快速网格搜索（使用numpy矢量化）
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

sys.path.append('/root/reid-strong-baseline')

from config import cfg
from data import make_data_loader
from modeling import build_model
from data.datasets.eval_reid import eval_func


def extract_and_save_features(model_path, save_path, device='cuda'):
    """提取特征并保存"""
    # 加载配置
    cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
    cfg.MODEL.DEVICE = device
    cfg.freeze()
    
    # 加载数据和模型
    print("Loading dataset and model...")
    _, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    model.load_param(model_path)
    model.to(device)
    model.eval()
    
    print(f"Dataset: {len(val_loader.dataset)} images ({num_query} query)")
    
    # 提取特征
    print("Extracting features...")
    feats_e1_list, feats_e2_list, feats_e3_list, feats_agg_list = [], [], [], []
    emd_weights_list = []
    pids_list, camids_list = [], []
    
    with torch.no_grad():
        for imgs, pids, camids in tqdm(val_loader):
            imgs = imgs.to(device)
            B = imgs.size(0)
            
            # 输入归一化
            x = (imgs - model.pixel_mean) / model.pixel_std
            
            # Forward 3个Experts
            x_e1 = model.base(x, ids=1)
            model.get_in_expert_list(1)
            x_e2 = model.base(x, ids=2)
            model.get_in_expert_list(2)
            x_e3 = model.base(x, ids=3)
            model.get_in_expert_list(3)
            x_agg = model.base_agg(model.base(x, ids=4))
            
            # 收集BN统计量
            model.get_bn_list()
            
            # 计算EMD权重
            EMD_e1 = model._calculate_emd_distance_training(1)
            EMD_e2 = model._calculate_emd_distance_training(2)
            EMD_e3 = model._calculate_emd_distance_training(3)
            n1 = EMD_e2.sum(-1, keepdim=True)
            n2 = EMD_e3.sum(-1, keepdim=True)
            n3 = EMD_e1.sum(-1, keepdim=True)
            emd_w = F.softmax(torch.cat((n1, n2, n3), dim=-1), dim=-1)
            
            # GAP
            f_e1 = model.gap(x_e1).view(B, -1).cpu()
            f_e2 = model.gap(x_e2).view(B, -1).cpu()
            f_e3 = model.gap(x_e3).view(B, -1).cpu()
            f_agg = model.gap(x_agg).view(B, -1).cpu()
            
            feats_e1_list.append(f_e1)
            feats_e2_list.append(f_e2)
            feats_e3_list.append(f_e3)
            feats_agg_list.append(f_agg)
            emd_weights_list.append(emd_w.cpu())
            pids_list.extend(np.asarray(pids))
            camids_list.extend(np.asarray(camids))
    
    # 拼接
    feats_e1 = torch.cat(feats_e1_list, dim=0).numpy()  # (N, 2048)
    feats_e2 = torch.cat(feats_e2_list, dim=0).numpy()
    feats_e3 = torch.cat(feats_e3_list, dim=0).numpy()
    feats_agg = torch.cat(feats_agg_list, dim=0).numpy()
    emd_weights = torch.cat(emd_weights_list, dim=0).numpy()
    pids = np.asarray(pids_list)
    camids = np.asarray(camids_list)
    
    # 保存BN参数（用于搜索时应用）
    bn_params = {}
    for name in ['bottleneck_f_final_test', 'bottleneck_agg']:
        bn = getattr(model, name)
        bn_params[name] = {
            'weight': bn.weight.data.cpu().numpy(),
            'bias': bn.bias.data.cpu().numpy() if bn.bias is not None else np.zeros(bn.num_features),
            'running_mean': bn.running_mean.cpu().numpy(),
            'running_var': bn.running_var.cpu().numpy(),
            'eps': bn.eps,
        }
    
    # 保存
    print(f"Saving to {save_path}...")
    np.savez(save_path,
             feats_e1=feats_e1,
             feats_e2=feats_e2,
             feats_e3=feats_e3,
             feats_agg=feats_agg,
             emd_weights=emd_weights,
             pids=pids,
             camids=camids,
             num_query=num_query)
    # BN参数单独用torch.save（npz不支持嵌套dict）
    bn_path = save_path.replace('.npz', '_bn.pth')
    torch.save(bn_params, bn_path)
    print(f"Done! Shape: {feats_e1.shape}")
    print(f"BN params saved to {bn_path}")


def apply_bn(feats, bn_params):
    """手动应用BatchNorm1d: y = gamma * (x - mean) / sqrt(var + eps) + beta"""
    mean = bn_params['running_mean']  # (C,)
    var = bn_params['running_var']    # (C,)
    gamma = bn_params['weight']       # (C,)
    beta = bn_params['bias']          # (C,)
    eps = bn_params['eps']
    return gamma * (feats - mean) / np.sqrt(var + eps) + beta


def evaluate_one(feats, num_query, pids, camids):
    """对L2归一化后的特征做一次完整评测，返回 (mAP, rank1)"""
    qf = feats[:num_query]
    gf = feats[num_query:]
    q_pids = pids[:num_query]
    g_pids = pids[num_query:]
    q_camids = camids[:num_query]
    g_camids = camids[num_query:]
    distmat = np.sum(qf**2, axis=1, keepdims=True) + np.sum(gf**2, axis=1, keepdims=True).T - 2 * qf @ gf.T
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    return mAP, cmc[0]


def grid_search_offline(data_path, step=0.05):
    """离线网格搜索（完整推理路径：融合 → BN → L2norm → concat(agg) → 评测）"""
    # 加载特征
    print(f"Loading features from {data_path}...")
    data = np.load(data_path)
    feats_e1 = data['feats_e1']  # (N, 2048) GAP后、BN前
    feats_e2 = data['feats_e2']
    feats_e3 = data['feats_e3']
    feats_agg = data['feats_agg']
    emd_weights = data['emd_weights']  # (N, 3) 逐样本EMD权重
    pids = data['pids']
    camids = data['camids']
    num_query = int(data['num_query'])
    
    # 加载BN参数
    bn_path = data_path.replace('.npz', '_bn.pth')
    print(f"Loading BN params from {bn_path}...")
    bn_params = torch.load(bn_path, map_location='cpu')
    bn_final = bn_params['bottleneck_f_final_test']
    bn_agg = bn_params['bottleneck_agg']
    
    print(f"Features shape: {feats_e1.shape}, num_query: {num_query}")
    
    # 预计算 agg 的 BN后特征（不随权重变化）
    feats_agg_bn = apply_bn(feats_agg, bn_agg)  # (N, 2048)
    
    # ============================================================
    # Step 0: 评估EMD baseline（逐样本权重，与模型真实推理一致）
    # ============================================================
    print("\n[Baseline] Evaluating per-sample EMD-softmax weights (model's real inference)...")
    # emd_weights: (N, 3) 对应 [expert2_w, expert3_w, expert1_w]
    # 与模型代码一致：aff[:,0]->E2, aff[:,1]->E3, aff[:,2]->E1
    feats_emd = (emd_weights[:, 0:1] * feats_e2 +
                 emd_weights[:, 1:2] * feats_e3 +
                 emd_weights[:, 2:3] * feats_e1)  # (N, 2048)
    feats_emd_bn = apply_bn(feats_emd, bn_final)  # 过BN
    # concat(feat_final, feat_agg)
    feats_emd_full = np.concatenate([feats_emd_bn, feats_agg_bn], axis=1)  # (N, 4096)
    feats_emd_full = feats_emd_full / (np.linalg.norm(feats_emd_full, axis=1, keepdims=True) + 1e-12)
    mAP_emd, rank1_emd = evaluate_one(feats_emd_full, num_query, pids, camids)
    print(f"  Per-sample EMD weights avg: [{emd_weights.mean(0)[0]:.3f}, {emd_weights.mean(0)[1]:.3f}, {emd_weights.mean(0)[2]:.3f}]")
    print(f"  mAP: {mAP_emd:.1%}, Rank-1: {rank1_emd:.1%}")
    
    # 也评测仅feat_final（不含agg）
    feats_emd_bn_norm = feats_emd_bn / (np.linalg.norm(feats_emd_bn, axis=1, keepdims=True) + 1e-12)
    mAP_emd_only, rank1_emd_only = evaluate_one(feats_emd_bn_norm, num_query, pids, camids)
    print(f"  [feat_final only] mAP: {mAP_emd_only:.1%}, Rank-1: {rank1_emd_only:.1%}")
    
    # ============================================================
    # Step 1: 单Expert性能
    # ============================================================
    print("\n[Single Expert] Evaluating each expert alone...")
    for name, feats_ex in [('Expert1(MSMT)', feats_e1), ('Expert2(CSYSU)', feats_e2), ('Expert3(CUHK03)', feats_e3)]:
        f_bn = apply_bn(feats_ex, bn_final)
        f_full = np.concatenate([f_bn, feats_agg_bn], axis=1)
        f_full = f_full / (np.linalg.norm(f_full, axis=1, keepdims=True) + 1e-12)
        mAP_s, rank1_s = evaluate_one(f_full, num_query, pids, camids)
        print(f"  {name}: mAP={mAP_s:.1%}, Rank-1={rank1_s:.1%}")
    
    # ============================================================
    # Step 2: Convex网格搜索（全局权重）
    # ============================================================
    print(f"\n[Convex Search] Grid search in convex space (step={step})...")
    w_range = np.arange(0, 1 + step/2, step)  # step/2 防止浮点截断
    
    weights_list = []
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if w3 >= -1e-6 and w3 <= 1 + 1e-6:
                weights_list.append([np.clip(w1,0,1), np.clip(w2,0,1), np.clip(w3,0,1)])
    weights = np.array(weights_list)
    print(f"  Total {len(weights)} combinations")
    
    best_mAP, best_weights, best_rank1 = 0, None, 0
    for i, (w1, w2, w3) in enumerate(tqdm(weights, desc="Convex")):
        # 权重含义与模型一致：w1->E2, w2->E3, w3->E1
        feats_fused = w1 * feats_e2 + w2 * feats_e3 + w3 * feats_e1
        feats_fused_bn = apply_bn(feats_fused, bn_final)
        feats_full = np.concatenate([feats_fused_bn, feats_agg_bn], axis=1)
        feats_full = feats_full / (np.linalg.norm(feats_full, axis=1, keepdims=True) + 1e-12)
        mAP, rank1 = evaluate_one(feats_full, num_query, pids, camids)
        if mAP > best_mAP:
            best_mAP, best_weights, best_rank1 = mAP, (w1, w2, w3), rank1
    
    print(f"  Best: w_E2={best_weights[0]:.2f}, w_E3={best_weights[1]:.2f}, w_E1={best_weights[2]:.2f}")
    print(f"  mAP: {best_mAP:.1%}, Rank-1: {best_rank1:.1%}")
    
    # ============================================================
    # Step 3: Affine网格搜索（允许负权重，sum=1）
    # ============================================================
    print(f"\n[Affine Search] Grid search in affine space (step={step})...")
    w_range_aff = np.arange(-0.5, 1.5 + step/2, step)
    
    weights_aff_list = []
    for w1 in w_range_aff:
        for w2 in w_range_aff:
            w3 = 1.0 - w1 - w2
            if -0.5 - 1e-6 <= w3 <= 1.5 + 1e-6:
                weights_aff_list.append([w1, w2, w3])
    weights_aff = np.array(weights_aff_list)
    print(f"  Total {len(weights_aff)} combinations")
    
    best_mAP_aff, best_weights_aff, best_rank1_aff = 0, None, 0
    for w1, w2, w3 in tqdm(weights_aff, desc="Affine"):
        feats_fused = w1 * feats_e2 + w2 * feats_e3 + w3 * feats_e1
        feats_fused_bn = apply_bn(feats_fused, bn_final)
        feats_full = np.concatenate([feats_fused_bn, feats_agg_bn], axis=1)
        feats_full = feats_full / (np.linalg.norm(feats_full, axis=1, keepdims=True) + 1e-12)
        mAP, rank1 = evaluate_one(feats_full, num_query, pids, camids)
        if mAP > best_mAP_aff:
            best_mAP_aff, best_weights_aff, best_rank1_aff = mAP, (w1, w2, w3), rank1
    
    print(f"  Best: w_E2={best_weights_aff[0]:.2f}, w_E3={best_weights_aff[1]:.2f}, w_E1={best_weights_aff[2]:.2f}")
    print(f"  mAP: {best_mAP_aff:.1%}, Rank-1: {best_rank1_aff:.1%}")
    has_negative = any(w < -1e-6 for w in best_weights_aff)
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 80)
    print("ORACLE EXPERIMENT RESULTS")
    print("Pipeline: fuse_expert_feats → BN(bottleneck_f_final_test) → cat(agg) → L2norm")
    print("=" * 80)
    print(f"EMD Baseline (per-sample weights): mAP={mAP_emd:.1%}, Rank-1={rank1_emd:.1%}")
    print(f"Convex Optimal (global weights):   mAP={best_mAP:.1%}, Rank-1={best_rank1:.1%}")
    print(f"  Weights: w_E2={best_weights[0]:.2f}, w_E3={best_weights[1]:.2f}, w_E1={best_weights[2]:.2f}")
    print(f"Affine Optimal (global, sum=1):    mAP={best_mAP_aff:.1%}, Rank-1={best_rank1_aff:.1%}")
    print(f"  Weights: w_E2={best_weights_aff[0]:.2f}, w_E3={best_weights_aff[1]:.2f}, w_E1={best_weights_aff[2]:.2f}")
    print(f"  Has negative weights: {has_negative}")
    print("---")
    print(f"Convex vs EMD:  {(best_mAP - mAP_emd)*100:+.2f}% mAP")
    print(f"Affine vs Convex: {(best_mAP_aff - best_mAP)*100:+.2f}% mAP  ← convex hull gap")
    print(f"Affine vs EMD:  {(best_mAP_aff - mAP_emd)*100:+.2f}% mAP")
    print("=" * 80)
    if best_mAP_aff - best_mAP > 0.5:
        print("⚠️  Affine >> Convex: 凸包限制是真实瓶颈！")
    else:
        print("✓  Affine ≈ Convex: 凸包限制不是主要瓶颈。")


def grid_search_noBN(data_path, step=0.05):
    """
    【方案B】跳过BN的Oracle实验：直接用GAP特征验证专家网络能力
    
    目的：
    1. 验证expert fusion本身是否学到有区分性的特征（不受BN bug影响）
    2. 对比 feat_final(noBN) vs feat_final(wrongBN)
    3. 如果noBN有效，说明专家网络本身是好的，只是BN统计量错了
       如果noBN无效，说明专家网络根本没学到有用特征
    """
    # 加载特征
    print(f"Loading features from {data_path}...")
    data = np.load(data_path)
    feats_e1 = data['feats_e1']  # (N, 2048) GAP后、BN前
    feats_e2 = data['feats_e2']
    feats_e3 = data['feats_e3']
    feats_agg = data['feats_agg']
    emd_weights = data['emd_weights']
    pids = data['pids']
    camids = data['camids']
    num_query = int(data['num_query'])
    
    # 加载BN参数（只用agg的，final的不用）
    bn_path = data_path.replace('.npz', '_bn.pth')
    print(f"Loading BN params from {bn_path}...")
    bn_params = torch.load(bn_path, map_location='cpu')
    bn_agg = bn_params['bottleneck_agg']
    
    print(f"Features shape: {feats_e1.shape}, num_query: {num_query}")
    print("=" * 80)
    print("【方案B】跳过bottleneck_f_final_test，直接用GAP特征")
    print("=" * 80)
    
    # 预计算 agg 的 BN后特征（正确的BN）
    feats_agg_bn = apply_bn(feats_agg, bn_agg)
    
    # ============================================================
    # Step 0: 验证EMD baseline（不过BN）
    # ============================================================
    print("\n[Baseline - No BN] EMD weights, feat_final直接用GAP特征...")
    feats_emd = (emd_weights[:, 0:1] * feats_e2 +
                 emd_weights[:, 1:2] * feats_e3 +
                 emd_weights[:, 2:3] * feats_e1)
    
    # 配置1: feat_final(noBN) only
    feats_emd_norm = feats_emd / (np.linalg.norm(feats_emd, axis=1, keepdims=True) + 1e-12)
    mAP_final_only, rank1_final_only = evaluate_one(feats_emd_norm, num_query, pids, camids)
    print(f"  [feat_final only, noBN]:  mAP={mAP_final_only:.1%}, Rank-1={rank1_final_only:.1%}")
    
    # 配置2: feat_final(noBN) + feat_agg(BN)
    feats_emd_full = np.concatenate([feats_emd, feats_agg_bn], axis=1)
    feats_emd_full = feats_emd_full / (np.linalg.norm(feats_emd_full, axis=1, keepdims=True) + 1e-12)
    mAP_full, rank1_full = evaluate_one(feats_emd_full, num_query, pids, camids)
    print(f"  [feat_final(noBN) + agg]:  mAP={mAP_full:.1%}, Rank-1={rank1_full:.1%}")
    
    # 配置3: feat_agg only（参考）
    feats_agg_norm = feats_agg_bn / (np.linalg.norm(feats_agg_bn, axis=1, keepdims=True) + 1e-12)
    mAP_agg_only, rank1_agg_only = evaluate_one(feats_agg_norm, num_query, pids, camids)
    print(f"  [feat_agg only]:           mAP={mAP_agg_only:.1%}, Rank-1={rank1_agg_only:.1%}")
    
    # ============================================================
    # Step 1: 单Expert性能（不过BN）
    # ============================================================
    print("\n[Single Expert - No BN] Each expert alone (noBN)...")
    expert_results = {}
    for name, feats_ex in [('Expert1_MSMT', feats_e1), 
                           ('Expert2_CSYSU', feats_e2), 
                           ('Expert3_CUHK03', feats_e3)]:
        # only
        f_norm = feats_ex / (np.linalg.norm(feats_ex, axis=1, keepdims=True) + 1e-12)
        mAP_only, rank1_only = evaluate_one(f_norm, num_query, pids, camids)
        
        # + agg
        f_full = np.concatenate([feats_ex, feats_agg_bn], axis=1)
        f_full = f_full / (np.linalg.norm(f_full, axis=1, keepdims=True) + 1e-12)
        mAP_full, rank1_full = evaluate_one(f_full, num_query, pids, camids)
        
        expert_results[name] = (mAP_only, mAP_full)
        print(f"  {name:18s}: only={mAP_only:.1%}, +agg={mAP_full:.1%}")
    
    # ============================================================
    # Step 2: Convex网格搜索（不过BN）
    # ============================================================
    print(f"\n[Convex Search - No BN] Grid search (step={step})...")
    w_range = np.arange(0, 1 + step/2, step)
    
    weights_list = []
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if w3 >= -1e-6 and w3 <= 1 + 1e-6:
                weights_list.append([np.clip(w1,0,1), np.clip(w2,0,1), np.clip(w3,0,1)])
    weights = np.array(weights_list)
    print(f"  Total {len(weights)} combinations")
    
    # 搜索 feat_final only（验证expert fusion纯净能力）
    best_mAP_only, best_w_only, best_r1_only = 0, None, 0
    for w1, w2, w3 in tqdm(weights, desc="Convex(only)"):
        feats_fused = w1 * feats_e2 + w2 * feats_e3 + w3 * feats_e1
        feats_norm = feats_fused / (np.linalg.norm(feats_fused, axis=1, keepdims=True) + 1e-12)
        mAP, rank1 = evaluate_one(feats_norm, num_query, pids, camids)
        if mAP > best_mAP_only:
            best_mAP_only, best_w_only, best_r1_only = mAP, (w1,w2,w3), rank1
    
    # 搜索 feat_final + feat_agg
    best_mAP_full, best_w_full, best_r1_full = 0, None, 0
    for w1, w2, w3 in tqdm(weights, desc="Convex(+agg)"):
        feats_fused = w1 * feats_e2 + w2 * feats_e3 + w3 * feats_e1
        feats_full = np.concatenate([feats_fused, feats_agg_bn], axis=1)
        feats_full = feats_full / (np.linalg.norm(feats_full, axis=1, keepdims=True) + 1e-12)
        mAP, rank1 = evaluate_one(feats_full, num_query, pids, camids)
        if mAP > best_mAP_full:
            best_mAP_full, best_w_full, best_r1_full = mAP, (w1,w2,w3), rank1
    
    print(f"  Best (only): w_E2={best_w_only[0]:.2f}, w_E3={best_w_only[1]:.2f}, w_E1={best_w_only[2]:.2f}")
    print(f"               mAP={best_mAP_only:.1%}, Rank-1={best_r1_only:.1%}")
    print(f"  Best (+agg): w_E2={best_w_full[0]:.2f}, w_E3={best_w_full[1]:.2f}, w_E1={best_w_full[2]:.2f}")
    print(f"               mAP={best_mAP_full:.1%}, Rank-1={best_r1_full:.1%}")
    
    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 80)
    print("【方案B结果总结】")
    print("=" * 80)
    print(f"EMD baseline (noBN):      feat_final only = {mAP_final_only:.1%}  |  +agg = {mAP_full:.1%}")
    print(f"Convex optimal (noBN):    feat_final only = {best_mAP_only:.1%}  |  +agg = {best_mAP_full:.1%}")
    print(f"feat_agg only (正确BN):                                      {mAP_agg_only:.1%}")
    print("---")
    print(f"Expert fusion贡献 (EMD):      {(mAP_final_only):.1%}  ← 不过BN时的纯净能力")
    print(f"Expert fusion贡献 (optimal):  {(best_mAP_only):.1%}  ← 最优权重下的纯净能力")
    print(f"与agg互补性:                  {(best_mAP_full - mAP_agg_only)*100:+.2f}% mAP")
    print("=" * 80)
    
    if best_mAP_only < 5.0:  # 低于5% mAP
        print("❌ Expert fusion几乎无效（<5% mAP）")
        print("   → 专家网络本身没学到有区分性的特征")
        print("   → 问题不是BN统计量，而是多专家学习机制失败")
    elif best_mAP_only < 30.0:  # 5-30% 之间
        print("⚠️  Expert fusion有一定效果但很弱（5-30% mAP）")
        print("   → 专家网络学到了部分有用信息，但远不如aggregation")
        print("   → 可能是训练策略或架构设计问题")
    else:
        print("✓  Expert fusion有明显效果（>30% mAP）")
        print("   → 专家网络学到了有用特征")
        print("   → 之前的0.9%完全是BN统计量错误导致")
        print("   → 修复BN bug后性能应该恢复")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract', action='store_true', help='Extract features')
    parser.add_argument('--search', action='store_true', help='Grid search (with BN)')
    parser.add_argument('--search_nobn', action='store_true', help='Grid search (skip BN) - 方案B')
    parser.add_argument('--model', default='/root/reid-strong-baseline/resnet50_model_110.pth')
    parser.add_argument('--features', default='/root/reid-strong-baseline/experiments/oracle_features.npz')
    parser.add_argument('--step', type=float, default=0.05)
    args = parser.parse_args()
    
    if args.extract:
        extract_and_save_features(args.model, args.features)
    
    if args.search:
        grid_search_offline(args.features, args.step)
    
    if args.search_nobn:
        grid_search_noBN(args.features, args.step)
