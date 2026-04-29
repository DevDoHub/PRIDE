# encoding: utf-8
"""
TT-AFC: Test-Time Expert Ensemble with Adaptive Feature Calibration

创新点3 — 推理策略层面
两步校准，零额外训练成本：
  Step 1: Gallery-Aware BN Calibration — 用gallery IN统计量校准Expert BN
  Step 2: Domain-Aware Adaptive Query Expansion (DA-AQE) — 距离加权邻域扩展查询特征
"""

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F

from data.datasets.eval_reid import eval_func
from utils.re_ranking import re_ranking


def inference_ttafc(cfg, model, val_loader, num_query):
    """TT-AFC inference pipeline.
    
    Three phases:
      Phase 1: Scan gallery to collect IN statistics → calibrate Expert BN layers
      Phase 2: Standard inference to extract all features
      Phase 3: Domain-Aware Adaptive Query Expansion (DA-AQE)
    
    Args:
        cfg:        config node
        model:      trained Baseline model (already load_param'd)
        val_loader: DataLoader over query+gallery (query first, gallery second, no shuffle)
        num_query:  number of query samples (first num_query entries are query)
    """
    device = cfg.MODEL.DEVICE
    logger = logging.getLogger("reid_baseline.inference_ttafc")
    logger.info("Enter TT-AFC inferencing")
    
    beta = cfg.TEST.TT_AFC_BETA
    top_k = cfg.TEST.TT_AFC_TOP_K
    qe_alpha = cfg.TEST.TT_AFC_QE_ALPHA
    do_bn_calib = cfg.TEST.TT_AFC_BN_CALIBRATION
    do_qe = cfg.TEST.TT_AFC_NEIGHBOR_REFINE  # reuse the switch
    feat_norm = cfg.TEST.FEAT_NORM
    re_rank = cfg.TEST.RE_RANKING == 'yes'
    
    logger.info(f"TT-AFC config: beta={beta}, top_k={top_k}, qe_alpha={qe_alpha}, "
                f"bn_calib={do_bn_calib}, query_expansion={do_qe}")
    
    if torch.cuda.device_count() > 1:
        import torch.nn as nn
        model = nn.DataParallel(model)
    model.to(device)
    model.eval()
    
    # Unwrap DataParallel for calling custom methods
    raw_model = model.module if hasattr(model, 'module') else model
    
    # =====================================================================
    # Phase 1: Gallery-Aware BN Calibration (hook-based, all BN layers)
    # =====================================================================
    if do_bn_calib:
        import torch.nn as nn
        logger.info("Phase 1: Collecting gallery BN input statistics via hooks...")

        # Accumulators: sum(x), sum(x^2), count — per BN layer (all on CPU)
        bn_sum   = {}
        bn_sq    = {}
        bn_count = {}
        hooks    = []

        for name, m in raw_model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                bn_sum[name]   = torch.zeros(m.num_features)
                bn_sq[name]    = torch.zeros(m.num_features)
                bn_count[name] = 0

                def _make_hook(n):
                    def _hook(module, inp):
                        x = inp[0].detach().float()
                        if x.dim() == 4:       # BN2d: (B, C, H, W)
                            dims = [0, 2, 3]
                            cnt  = x.size(0) * x.size(2) * x.size(3)
                        elif x.dim() == 3:     # BN1d: (B, C, L)
                            dims = [0, 2]
                            cnt  = x.size(0) * x.size(2)
                        else:                  # BN1d: (B, C)
                            dims = [0]
                            cnt  = x.size(0)
                        bn_sum[n]   += x.sum(dim=dims).cpu()
                        bn_sq[n]    += (x * x).sum(dim=dims).cpu()
                        bn_count[n] += cnt
                    return _hook

                hooks.append(m.register_forward_pre_hook(_make_hook(name)))

        # Run gallery samples through model (hooks collect BN inputs automatically)
        sample_idx = 0
        with torch.no_grad():
            for batch in val_loader:
                data, _, _ = batch
                data = data.to(device)
                B = data.size(0)
                gal_start = max(0, num_query - sample_idx)
                if gal_start < B:
                    raw_model(data[gal_start:])
                sample_idx += B

        for h in hooks:
            h.remove()

        # Channel-wise adaptive beta interpolation:
        #   β_c = β · sigmoid(|μ_gallery_c - μ_train_c| / σ_train_c · T)  ∈ (0, β]
        #   Channels with large normalized domain shift → β_c closer to β (strong correction)
        #   Channels already aligned → β_c near 0 (conservative, avoid over-correction)
        #   Both mean and var use the same per-channel β_c (linear interpolation).
        raw_model.save_original_bn_stats()
        num_calibrated = 0
        T = 3.0  # sigmoid temperature
        for name, m in raw_model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and bn_count.get(name, 0) > 0:
                n = bn_count[name]
                gal_mean = (bn_sum[name] / n).to(device)
                gal_var  = ((bn_sq[name] / n - (bn_sum[name] / n) ** 2)
                             .clamp(min=0).to(device))

                # Per-channel beta based on normalized mean shift
                train_std  = m.running_var.clamp(min=0).sqrt()
                shift_norm = (gal_mean - m.running_mean).abs() / (train_std + 1e-5)
                ch_beta    = (beta * torch.sigmoid(shift_norm * T)).clamp(max=1.0)

                m.running_mean.copy_((1 - ch_beta) * m.running_mean + ch_beta * gal_mean)
                m.running_var.copy_((1 - ch_beta) * m.running_var  + ch_beta * gal_var)
                num_calibrated += 1

        logger.info(f"Phase 1 done: calibrated {num_calibrated} BN layers "
                    f"(channel-adaptive beta, T={T}, global_beta={beta})")
    
    # =====================================================================
    # Phase 2: Standard inference (using forward_with_emd_storage for full features)
    # =====================================================================
    logger.info("Phase 2: Running full inference...")
    
    all_features = []   # (N, 4096)
    all_pids = []
    all_camids = []
    
    with torch.no_grad():
        for batch in val_loader:
            data, pids, camids = batch
            data = data.to(device)

            out = raw_model(data)
            # Handle both dict output (META model) and plain tensor output (DCH model)
            if isinstance(out, dict):
                feat = out['features'].cpu()
            else:
                feat = out.cpu()
            all_features.append(feat)
            all_pids.extend(np.asarray(pids))
            all_camids.extend(np.asarray(camids))
    
    all_features = torch.cat(all_features, dim=0)  # (N_total, 4096)
    all_pids = np.asarray(all_pids)
    all_camids = np.asarray(all_camids)
    
    logger.info(f"Phase 2 done: collected features for {all_features.size(0)} samples "
                f"(query={num_query}, gallery={all_features.size(0) - num_query})")
    
    # =====================================================================
    # Phase 3: Domain-Aware Adaptive Query Expansion (DA-AQE)
    # =====================================================================
    if do_qe and qe_alpha > 0:
        logger.info(f"Phase 3: Adaptive Query Expansion (top_k={top_k}, alpha={qe_alpha})...")
        
        qf = all_features[:num_query]      # (Q, 4096)
        gf = all_features[num_query:]      # (G, 4096)
        
        # Normalize for distance computation
        if feat_norm == 'yes':
            qf_norm = F.normalize(qf, dim=1, p=2)
            gf_norm = F.normalize(gf, dim=1, p=2)
        else:
            qf_norm = qf
            gf_norm = gf
        
        Q, G = qf_norm.size(0), gf_norm.size(0)
        
        # Compute initial distance matrix (Q x G)
        distmat_init = torch.pow(qf_norm, 2).sum(dim=1, keepdim=True).expand(Q, G) + \
                       torch.pow(gf_norm, 2).sum(dim=1, keepdim=True).expand(G, Q).t()
        distmat_init.addmm_(qf_norm, gf_norm.t(), beta=1, alpha=-2)
        distmat_init = distmat_init.clamp(min=0)  # numerical stability
        
        actual_k = min(top_k, G)
        topk_dists, topk_indices = distmat_init.topk(actual_k, dim=1, largest=False)
        # topk_dists: (Q, K), topk_indices: (Q, K)
        
        # Distance-weighted query expansion:
        #   weights_j = exp(-topk_dists_j) / sum(exp(-topk_dists))
        #   q_expanded = (1-alpha)*q + alpha * sum(weights_j * g_j)
        # Using ORIGINAL (un-normalized) features for expansion to preserve magnitude
        weights = torch.exp(-topk_dists)  # (Q, K)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)  # (Q, K), normalized
        
        # Gather neighbor features: (Q, K, 4096)
        expanded_qf = torch.zeros_like(qf)
        for i in range(Q):
            neighbor_feats = gf[topk_indices[i]]  # (K, 4096)
            weighted_neighbor = (weights[i].unsqueeze(-1) * neighbor_feats).sum(dim=0)  # (4096,)
            expanded_qf[i] = (1 - qe_alpha) * qf[i] + qe_alpha * weighted_neighbor
        
        # Replace query features
        all_features = torch.cat([expanded_qf, gf], dim=0)
        
        logger.info(f"Phase 3 done: expanded {Q} query features using top-{actual_k} "
                     f"distance-weighted neighbors (alpha={qe_alpha})")
    else:
        logger.info("Phase 3 skipped: query expansion disabled")
    
    # =====================================================================
    # Evaluation
    # =====================================================================
    if feat_norm == 'yes':
        logger.info("The test feature is normalized")
        final_feats = F.normalize(all_features, dim=1, p=2)
    else:
        final_feats = all_features
    
    qf = final_feats[:num_query]
    gf = final_feats[num_query:]
    q_pids = all_pids[:num_query]
    q_camids = all_camids[:num_query]
    g_pids = all_pids[num_query:]
    g_camids = all_camids[num_query:]
    
    m, n = qf.shape[0], gf.shape[0]
    distmat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
              torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    distmat.addmm_(qf, gf.t(), beta=1, alpha=-2)
    distmat = distmat.cpu().numpy()
    
    if re_rank:
        logger.info("Applying re-ranking...")
        distmat = re_ranking(qf.numpy(), gf.numpy(), k1=20, k2=6, lambda_value=0.3)
    
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    
    logger.info('Validation Results (TT-AFC)')
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    
    return cmc, mAP