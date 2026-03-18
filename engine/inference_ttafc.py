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
    # Phase 1: Gallery-Aware BN Calibration
    # =====================================================================
    if do_bn_calib:
        logger.info("Phase 1: Collecting gallery IN statistics for BN calibration...")
        raw_model.save_original_bn_stats()
        
        # Running accumulators: list of L tensors, each (C_l,) running sum
        gallery_in_mean_sum = None
        gallery_in_var_sum = None
        gallery_agg_mean_sum = None
        gallery_agg_var_sum = None
        gallery_count = 0
        num_layers = None
        num_agg_layers = None
        
        sample_idx = 0
        with torch.no_grad():
            for batch in val_loader:
                data, pids, camids = batch
                data = data.to(device)
                B = data.size(0)
                
                # Determine which samples in this batch are gallery
                start = sample_idx
                end = sample_idx + B
                gal_start_in_batch = max(0, num_query - start)
                gal_end_in_batch = B
                
                if gal_start_in_batch < gal_end_in_batch:
                    gal_data = data[gal_start_in_batch:gal_end_in_batch]
                    
                    in_stats = raw_model.forward_collect_gallery_in_stats(gal_data)
                    agg_means, agg_vars = raw_model.forward_collect_gallery_agg_bn_stats(gal_data)
                    
                    first_eid = 1
                    L = len(in_stats[first_eid][0])
                    if num_layers is None:
                        num_layers = L

                    if num_agg_layers is None:
                        num_agg_layers = len(agg_means)
                    
                    for l in range(L):
                        mean_l = (in_stats[1][0][l] + in_stats[2][0][l] + in_stats[3][0][l]) / 3.0
                        var_l = (in_stats[1][1][l] + in_stats[2][1][l] + in_stats[3][1][l]) / 3.0
                        
                        batch_mean_sum = mean_l.sum(dim=0)
                        batch_var_sum = var_l.sum(dim=0)
                        
                        if gallery_in_mean_sum is None:
                            gallery_in_mean_sum = [None] * L
                            gallery_in_var_sum = [None] * L
                        
                        if gallery_in_mean_sum[l] is None:
                            gallery_in_mean_sum[l] = batch_mean_sum.clone()
                            gallery_in_var_sum[l] = batch_var_sum.clone()
                        else:
                            gallery_in_mean_sum[l] = gallery_in_mean_sum[l] + batch_mean_sum
                            gallery_in_var_sum[l] = gallery_in_var_sum[l] + batch_var_sum

                    # Accumulate base_agg BN-input statistics
                    L_agg = len(agg_means)
                    if gallery_agg_mean_sum is None and L_agg > 0:
                        gallery_agg_mean_sum = [None] * L_agg
                        gallery_agg_var_sum = [None] * L_agg

                    for l in range(L_agg):
                        batch_agg_mean_sum = agg_means[l].sum(dim=0)
                        batch_agg_var_sum = agg_vars[l].sum(dim=0)

                        if gallery_agg_mean_sum[l] is None:
                            gallery_agg_mean_sum[l] = batch_agg_mean_sum.clone()
                            gallery_agg_var_sum[l] = batch_agg_var_sum.clone()
                        else:
                            gallery_agg_mean_sum[l] = gallery_agg_mean_sum[l] + batch_agg_mean_sum
                            gallery_agg_var_sum[l] = gallery_agg_var_sum[l] + batch_agg_var_sum
                    
                    gallery_count += (gal_end_in_batch - gal_start_in_batch)
                
                sample_idx = end
        
        if gallery_count > 0 and gallery_in_mean_sum is not None:
            gallery_in_means = [s / gallery_count for s in gallery_in_mean_sum]
            gallery_in_vars = [s / gallery_count for s in gallery_in_var_sum]
            gallery_agg_means = None
            gallery_agg_vars = None

            if gallery_agg_mean_sum is not None:
                gallery_agg_means = [s / gallery_count for s in gallery_agg_mean_sum]
                gallery_agg_vars = [s / gallery_count for s in gallery_agg_var_sum]
            
            raw_model.calibrate_bn_with_gallery(
                gallery_in_means,
                gallery_in_vars,
                beta,
                gallery_agg_means=gallery_agg_means,
                gallery_agg_vars=gallery_agg_vars,
            )
            logger.info(f"Phase 1 done: BN calibrated using {gallery_count} gallery samples, "
                        f"expert_layers={num_layers}, agg_layers={num_agg_layers}, beta={beta}")
        else:
            logger.warning("Phase 1: No gallery samples found for BN calibration!")
    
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
            
            out = raw_model.forward_with_emd_storage(data)
            all_features.append(out['features'].cpu())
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
    
    # Restore original BN stats so model is unchanged for potential re-use
    if do_bn_calib:
        raw_model.restore_original_bn_stats()
        logger.info("BN stats restored to original (pre-calibration) values")
    
    return cmc, mAP