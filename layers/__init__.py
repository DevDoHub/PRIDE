# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import logging
import torch.nn.functional as F

from .triplet_loss import TripletLoss, CrossEntropyLabelSmooth, CircleLoss
from .center_loss import CenterLoss
import torch
import torch.nn as nn

logger = logging.getLogger("reid_baseline.debug")
logger.info("Start debug")

# ============ 域对齐损失函数 ============

def mmd_rbf_loss(source, target, kernel_mul=2.0, kernel_num=5):
    """
    最大均值差异 (MMD) - 使用RBF核
    直接最小化两个域的特征分布距离
    这会让PCA/t-SNE中两个颜色混合在一起！
    """
    batch_size = int(source.size(0))
    kernels = torch.zeros(kernel_num).to(source.device)
    
    # 计算核带宽
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0 - total1) ** 2).sum(2)
    
    bandwidth = torch.sum(L2_distance.detach()) / (total.size(0) ** 2 - total.size(0))
    bandwidth = bandwidth ** 0.5
    
    # 多核MMD
    for i in range(kernel_num):
        kernels[i] = kernel_mul ** (i - kernel_num // 2)
    
    kernels = kernels * bandwidth
    
    # 计算MMD
    XX = torch.zeros(batch_size, batch_size).to(source.device)
    YY = torch.zeros(batch_size, batch_size).to(source.device)
    XY = torch.zeros(batch_size, batch_size).to(source.device)
    
    for i, gamma in enumerate(kernels):
        XX = XX + torch.exp(-L2_distance[:batch_size, :batch_size] / (gamma + 1e-8))
        YY = YY + torch.exp(-L2_distance[batch_size:, batch_size:] / (gamma + 1e-8))
        XY = XY + torch.exp(-L2_distance[:batch_size, batch_size:] / (gamma + 1e-8))
    
    loss = torch.mean(XX + YY - 2 * XY)
    return loss

def mmd_linear_loss(source, target):
    """
    简化版MMD - 线性核（更快，效果也不错）
    直接最小化两个域特征均值的距离
    """
    mean_source = source.mean(dim=0)
    mean_target = target.mean(dim=0)
    mmd = torch.sum((mean_source - mean_target) ** 2)
    return mmd

def coral_loss(source, target):
    """
    CORAL损失 (CORrelation ALignment)
    对齐源域和目标域的协方差矩阵
    
    解决问题：均值相同但特征相关性不同
    - 之前的MMD只对齐了均值
    - CORAL进一步对齐二阶统计量（协方差）
    - 这会让高阶特征关系也对齐
    
    参考论文: "Deep CORAL: Correlation Alignment for Deep Domain Adaptation"
    """
    # 🔧 数值稳定性检查：样本数必须>1
    N_s = source.size(0)
    N_t = target.size(0)
    if N_s < 2 or N_t < 2:
        return torch.tensor(0.0, device=source.device, requires_grad=True)
    
    d = source.size(1)  # 特征维度
    
    # 中心化（减去均值）
    source_centered = source - source.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    
    # 计算协方差矩阵
    # cov = (X^T X) / (n-1)
    n_source = source.size(0)
    n_target = target.size(0)
    
    cov_source = torch.mm(source_centered.t(), source_centered) / max(n_source - 1, 1)
    cov_target = torch.mm(target_centered.t(), target_centered) / max(n_target - 1, 1)
    
    # Frobenius范数：矩阵差异的度量
    # ||A - B||_F^2 = sum((A - B)^2)
    loss = torch.sum((cov_source - cov_target) ** 2) / (4 * d * d)
    
    # 🔧 限制CORAL损失的数量级，防止过大
    loss = torch.clamp(loss, max=100.0)
    
    return loss

# ============ 梯度反转层 ============

# 添加梯度反转层（Gradient Reversal Layer）
class GradientReverseFunction(torch.autograd.Function):
    """
    梯度反转层：前向传播不变，反向传播时梯度取反
    用于域对抗训练
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None

class GradientReverseLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GradientReverseLayer, self).__init__()
        self.lambda_ = lambda_
    
    def set_lambda(self, lambda_):
        """动态调整反转强度"""
        self.lambda_ = lambda_
    
    def forward(self, x):
        return GradientReverseFunction.apply(x, self.lambda_)

def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
        triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
    else:
        print('expected METRIC_LOSS_TYPE should be triplet'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)     # new add by luo
        print("label smooth on, numclasses:", num_classes)

    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return F.cross_entropy(score, target)
    elif cfg.DATALOADER.SAMPLER == 'triplet':
        def loss_func(score, feat, target):
            return triplet(feat, target)[0]
    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target):
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    return xent(score, target) + triplet(feat, target)[0]
                else:
                    return F.cross_entropy(score, target) + triplet(feat, target)[0]
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))
    else:
        print('expected sampler should be softmax, triplet or softmax_triplet, '
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func

# def domain_confusion_loss(logits):
#     """
#     logits: Finv_domain_score, shape (N, D)
#     """
#     p = torch.softmax(logits, dim=1)
#     log_p = torch.log(p + 1e-12)
#     entropy = -torch.sum(p * log_p, dim=1)  # (N,)
#     return entropy.mean()

def make_loss_with_center(cfg, num_classes, domain_num_classes=None):    # modified by gu
    """
    创建带center loss的损失函数
    
    Args:
        cfg: 配置对象
        num_classes: 全局类别数 (用于Aggregation和CenterLoss)
        domain_num_classes: 各域类别数列表，如 [1041, 5532, 767] (用于Expert)
                           如果为None，则所有Expert使用num_classes
    """
    if cfg.MODEL.NAME == 'resnet18' or cfg.MODEL.NAME == 'resnet34':
        feat_dim = 512
    else:
        feat_dim = 2048

    if cfg.MODEL.METRIC_LOSS_TYPE == 'center':
        center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss

    elif cfg.MODEL.METRIC_LOSS_TYPE == 'triplet_center':
        triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
        center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss

    else:
        print('expected METRIC_LOSS_TYPE with center should be center, triplet_center'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        # ⭐ 关键修复：为Aggregation创建全局类别数的xent
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)     # new add by luo
        print("label smooth on, numclasses (global):", num_classes)
        
        # ⭐ 为Expert创建域特定类别数的xent
        # 这是修复loss_cls_expert不下降的关键！
        # 原问题：所有Expert都使用num_classes=7340的xent
        # 导致label smoothing的概率分布不归一化到1
        if domain_num_classes is not None:
            xent_expert_list = [
                CrossEntropyLabelSmooth(num_classes=nc) 
                for nc in domain_num_classes
            ]
            print(f"label smooth for experts: {domain_num_classes}")
        else:
            # 兼容旧代码：没有domain_num_classes时使用全局xent
            xent_expert_list = [xent, xent, xent]

    # 创建GRL层用于域对抗
    grl = GradientReverseLayer(lambda_=1.0)

    def loss_func(score_expert, score_final, score_agg,
                  feat_expert, feat_final, feat_agg,
                  target, target_agg, domain_label=None,
                  feat_expert_before_bn=None, feat_final_before_bn=None,
                  feat_agg_before_bn=None):
        """META-style loss function - 完整实现
        
        ⭐⭐⭐ 关键修复：与META原始代码一致，triplet loss使用BN前的特征！⭐⭐⭐
        
        META原始配置 (Base-bagtricks.yml):
            NECK_FEAT: before  # triplet loss使用BN前的特征
        
        与META原始代码一致的损失函数组成：
        1. loss_cls_expert: Expert分类损失 (域内ID) - 使用BN后特征
        2. loss_triplet_expert: Expert triplet损失 (域内ID) - ⭐使用BN前特征！
        3. loss_metric_F_final: F_final与Expert的距离保持损失 - ⭐使用BN前的特征！
        4. loss_cls_agg: Aggregation分类损失 (全局ID) - 使用BN后特征
        5. loss_triplet_agg: Aggregation triplet损失 (全局ID) - ⭐使用BN前特征！
        
        Args:
            score_expert: classification score from current expert
            score_final: classification score from F_final (mimic features)
            score_agg: classification score from aggregation network
            feat_expert: features from current expert (BN后, 用于分类loss)
            feat_final: features from F_final (BN后, 用于分类)
            feat_agg: features from aggregation network (BN后, 用于分类)
            target: domain-specific person IDs (用于Expert)
            target_agg: global person IDs (用于Aggregation和CenterLoss)
            domain_label: domain labels
            feat_expert_before_bn: Expert特征(BN前) - ⭐用于triplet loss和metric loss
            feat_final_before_bn: F_final特征(BN前) - ⭐用于metric loss
            feat_agg_before_bn: Aggregation特征(BN前) - ⭐用于triplet loss
        
        Returns:
            total_loss: weighted sum of all losses
        """
        if cfg.MODEL.METRIC_LOSS_TYPE == 'center':
            if cfg.MODEL.IF_LABELSMOOTH == 'on':
                return xent(score_expert, target) + \
                        cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
            else:
                return F.cross_entropy(score_expert, target) + \
                        cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)

        elif cfg.MODEL.METRIC_LOSS_TYPE == 'triplet_center':
            if cfg.MODEL.IF_LABELSMOOTH == 'on':
                # ============ 完整的META Loss ============
                
                # ⭐ 根据当前domain选择正确的xent_expert ⭐
                dominant_domain = int(torch.mode(domain_label)[0].item()) if domain_label is not None else 0
                xent_expert = xent_expert_list[dominant_domain]
                
                # 1. Expert classification loss (域内ID，使用域特定的xent)
                loss_cls_expert = xent_expert(score_expert, target)
                
                # 2. Expert triplet loss (域内ID)
                # ⭐ 修复：使用BN前的特征 (与META原始代码NECK_FEAT:before一致)
                feat_for_triplet_expert = feat_expert_before_bn if feat_expert_before_bn is not None else feat_expert
                loss_triplet_expert = triplet(feat_for_triplet_expert, target)[0]
                
                # 3. Center loss (全局ID) - 使用BN后特征
                loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
                
                # ============ F_final 和 Aggregation 损失 ============
                loss_metric_F_final = torch.tensor(0.0, device=score_expert.device)
                loss_cls_agg = torch.tensor(0.0, device=score_expert.device)
                loss_triplet_agg = torch.tensor(0.0, device=score_expert.device)
                
                if score_final is not None and feat_final is not None:
                    # ⭐ 修复：使用BN前的特征计算metric loss (与META原始代码NECK_FEAT:before一致)
                    feat_for_metric_expert = feat_expert_before_bn if feat_expert_before_bn is not None else feat_expert
                    feat_for_metric_final = feat_final_before_bn if feat_final_before_bn is not None else feat_final
                    dist_expert_ap, dist_expert_an = _get_pair_distances(feat_for_metric_expert.detach(), target)
                    dist_final_ap, dist_final_an = _get_pair_distances(feat_for_metric_final, target)
                    
                    if dist_expert_ap is not None and dist_final_ap is not None:
                        y = torch.ones_like(dist_expert_ap)
                        # AP loss: Expert AP距离应该 > F_final AP距离 (F_final的同类更紧凑)
                        ap_loss = grl_ranking_loss(dist_expert_ap, dist_final_ap, y)
                        # AN loss: F_final AN距离应该 > Expert AN距离 (F_final的异类更分离)
                        an_loss = grl_ranking_loss(dist_final_an, dist_expert_an, y)
                        loss_metric_F_final = ap_loss + an_loss
                        
                        # 添加权重控制 (使用配置中的META_LOSS_WEIGHT)
                        meta_loss_weight = cfg.SOLVER.get('META_LOSS_WEIGHT', 0.5)
                        loss_metric_F_final = meta_loss_weight * loss_metric_F_final
                        
                        # 裁剪metric loss，防止爆炸 (最大值限制在10.0)
                        loss_metric_F_final = torch.clamp(loss_metric_F_final, max=10.0)
                
                if score_agg is not None and feat_agg is not None:
                    # 6. Aggregation classification loss (全局ID)
                    loss_cls_agg = xent(score_agg, target_agg)
                    
                    # 7. Aggregation triplet loss (全局ID)
                    # ⭐ 修复：使用BN前的特征 (与META原始代码NECK_FEAT:before一致)
                    feat_for_triplet_agg = feat_agg_before_bn if feat_agg_before_bn is not None else feat_agg
                    loss_triplet_agg = triplet(feat_for_triplet_agg, target_agg)[0]
                
                # ============ Total Loss ============
                total_loss = (loss_cls_expert + 
                             loss_triplet_expert + 
                             loss_center +
                             loss_metric_F_final +
                             loss_cls_agg +
                             loss_triplet_agg)
                
                # 调试：定期打印各个loss的数值（每100个batch打印一次）
                global _loss_debug_counter
                _loss_debug_counter = getattr(make_loss_with_center, '_counter', 0) + 1
                make_loss_with_center._counter = _loss_debug_counter
                if _loss_debug_counter % 100 == 0:
                    logger.info(f"\n[Loss Debug] iter={_loss_debug_counter}, domain={dominant_domain}:")
                    logger.info(f"  loss_cls_expert={loss_cls_expert.item():.4f}, loss_triplet_expert={loss_triplet_expert.item():.4f}")
                    logger.info(f"  loss_center={loss_center.item():.4f}, loss_metric_F_final={loss_metric_F_final.item():.4f}")
                    logger.info(f"  loss_cls_agg={loss_cls_agg.item():.4f}, loss_triplet_agg={loss_triplet_agg.item():.4f}")
                    logger.info(f"  total_loss={total_loss.item():.4f}\n")
                
                return total_loss
            
            else:
                # Non-label-smooth version
                # 使用BN后的特征 (与reid-strong-baseline原始一致)
                loss_cls_expert = F.cross_entropy(score_expert, target)
                loss_triplet_expert = triplet(feat_expert, target)[0]
                loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
                
                loss_metric_F_final = torch.tensor(0.0, device=score_expert.device)
                loss_cls_agg = torch.tensor(0.0, device=score_expert.device)
                loss_triplet_agg = torch.tensor(0.0, device=score_expert.device)
                
                if score_final is not None and feat_final is not None:
                    # 使用BN后的特征计算metric loss
                    dist_expert_ap, dist_expert_an = _get_pair_distances(feat_expert.detach(), target)
                    dist_final_ap, dist_final_an = _get_pair_distances(feat_final, target)
                    
                    if dist_expert_ap is not None and dist_final_ap is not None:
                        y = torch.ones_like(dist_expert_ap)
                        loss_metric_F_final = grl_ranking_loss(dist_expert_ap, dist_final_ap, y) + \
                                             grl_ranking_loss(dist_final_an, dist_expert_an, y)
                        
                        # 添加权重控制
                        meta_loss_weight = cfg.SOLVER.get('META_LOSS_WEIGHT', 0.5)
                        loss_metric_F_final = meta_loss_weight * loss_metric_F_final
                        
                        # 裁剪metric loss，防止爆炸
                        loss_metric_F_final = torch.clamp(loss_metric_F_final, max=10.0)
                
                if score_agg is not None and feat_agg is not None:
                    loss_cls_agg = F.cross_entropy(score_agg, target_agg)
                    # 使用BN后的特征做triplet loss
                    loss_triplet_agg = triplet(feat_agg, target_agg)[0]
                
                total_loss = (loss_cls_expert + loss_triplet_expert + loss_center +
                             loss_metric_F_final + loss_cls_agg + loss_triplet_agg)
                
                return total_loss

        else:
            print('expected METRIC_LOSS_TYPE with center should be center, triplet_center'
                  'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))
    
    # Helper function for metric loss
    def _get_pair_distances(features, targets):
        """Get hardest positive and negative distances
        
        与META原始代码一致的hard_example_mining
        
        Args:
            features: (N, D) feature embeddings
            targets: (N,) person IDs
            
        Returns:
            (dist_ap, dist_an) tuple or None if not enough samples
            dist_ap: (N,) hardest positive distances
            dist_an: (N,) hardest negative distances
            
        Note: Returns None if not enough samples for pair computation
        """
        n = features.size(0)
        
        # Check if we have enough samples
        unique_targets = torch.unique(targets)
        if len(unique_targets) < 2:
            # Not enough different IDs to compute positive/negative pairs
            return None, None
        
        # Compute pairwise distance matrix
        dist = torch.pow(features, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(features, features.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()
        
        # Mask for same identity
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        
        for i in range(n):
            # Hardest positive (max distance among same ID)
            pos_mask = mask[i]
            if pos_mask.sum() > 1:  # Has other samples with same ID
                dist_ap.append(dist[i][pos_mask].max().unsqueeze(0))
            else:
                # Only one sample with this ID, use 0 distance
                dist_ap.append(torch.zeros(1, device=dist.device))
            
            # Hardest negative (min distance among different IDs)
            neg_mask = mask[i] == 0
            if neg_mask.sum() > 0:  # Has samples with different IDs
                dist_an.append(dist[i][neg_mask].min().unsqueeze(0))
            else:
                # No negative samples, use large distance
                dist_an.append(torch.ones(1, device=dist.device) * 10.0)
        
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        
        return dist_ap, dist_an
    
    grl_ranking_loss = nn.MarginRankingLoss(margin=0.0)
    
    return loss_func, center_criterion


def make_loss_with_center_v2(cfg, num_classes, domain_num_classes=None):
    """Loss function for V2: Domain-Residual Decomposition (DRD)

    Losses:
        1. Agg CE:      classification on global IDs, all samples (f_inv → BNNeck_agg)
        2. Agg triplet: global IDs, backbone features f_inv (before BN)
        3. Center loss:  global IDs, agg BNNeck features
        4. Expert CE:    domain-specific IDs, domain-adapted features (f_k → BNNeck_k)
        5. Expert triplet: domain-specific IDs, f_k = f_inv + r_k (before BN)
        6. Residual reg: λ * mean(||r_k||²) — forces adapters to stay minimal

    Gradient flow analysis:
        - Agg losses (1,2,3): gradient flows to backbone via f_inv
        - Expert losses (4,5): gradient flows to backbone via f_inv (identity path in f_k = f_inv + r_k)
                                AND to adapter via r_k
        - Residual reg (6): gradient flows ONLY to adapter (pushes r_k → 0)
    """
    feat_dim = 2048

    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)

    if domain_num_classes is not None:
        xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
    else:
        xent_experts = [xent_agg] * 3

    expert_weight = getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0)
    residual_reg_weight = getattr(cfg.SOLVER, 'RESIDUAL_REG_WEIGHT', 0.1)

    def loss_func(output_dict, target_domain, target_agg):
        """
        Args:
            output_dict: dict from BaselineV2.forward() (DRD)
            target_domain: domain-specific PIDs (B,)
            target_agg: global PIDs (B,)
        """
        score_agg = output_dict['score_agg']
        feat_agg_bn = output_dict['feat_agg_bn']
        feat_before_bn = output_dict['feat_before_bn'].float()  # f_inv
        expert_outputs = output_dict['expert_outputs']

        # 1. Agg classification loss (global IDs, all samples)
        loss_cls_agg = xent_agg(score_agg, target_agg)

        # 2. Agg triplet loss (global IDs, f_inv normalized)
        loss_triplet_agg = triplet(feat_before_bn, target_agg, normalize_feature=True)[0]

        # 3. Center loss (global IDs, agg BNNeck features)
        loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn.float(), target_agg)

        # 4+5. Expert losses + 6. Residual regularization
        loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
        loss_triplet_expert = torch.tensor(0.0, device=score_agg.device)
        loss_residual_reg = torch.tensor(0.0, device=score_agg.device)
        num_active = 0

        for dout in expert_outputs:
            d = dout['domain_id']
            mask = dout['mask']
            score_d = dout['score']
            feat_d = dout['feat_before_bn'].float()  # f_k = f_inv + r_k
            r_k = dout['residual'].float()            # domain residual
            target_d = target_domain[mask]

            # 4. Expert classification (domain-specific IDs)
            loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)

            # 5. Expert triplet (domain-specific IDs, f_k before BN)
            loss_triplet_expert = loss_triplet_expert + triplet(feat_d, target_d, normalize_feature=True)[0]

            # 6. Residual regularization: ||r_k||² (per-sample mean squared L2 norm)
            loss_residual_reg = loss_residual_reg + (r_k ** 2).mean()

            num_active += 1

        if num_active > 0:
            loss_cls_expert = loss_cls_expert / num_active
            loss_triplet_expert = loss_triplet_expert / num_active
            loss_residual_reg = loss_residual_reg / num_active

        # Total loss
        total_loss = (loss_cls_agg +
                      loss_triplet_agg +
                      loss_center +
                      expert_weight * (loss_cls_expert + loss_triplet_expert) +
                      residual_reg_weight * loss_residual_reg)

        # Debug logging
        counter = getattr(loss_func, '_counter', 0) + 1
        loss_func._counter = counter
        if counter % 100 == 0:
            logger.info(f"\n[DRD Loss] iter={counter}:")
            logger.info(f"  cls_agg={loss_cls_agg.item():.4f}, trip_agg={loss_triplet_agg.item():.4f}")
            logger.info(f"  center={loss_center.item():.4f}")
            logger.info(f"  cls_expert={loss_cls_expert.item():.4f}, trip_expert={loss_triplet_expert.item():.4f}")
            logger.info(f"  residual_reg={loss_residual_reg.item():.4f} (weight={residual_reg_weight})")
            logger.info(f"  total={total_loss.item():.4f}\n")

        return total_loss


# ============ V2_DCH: Domain-Conditioned Head ============

def make_loss_with_center_v2_dch(cfg, num_classes, domain_num_classes=None):
    """V2_DCH Loss Function: Simplified, single-backbone domain generalization
    
    **Key differences from V1 (META) and V2 (DRD)**:
    - V1: 4× forward (3 expert + 1 agg), multiple BN sets, round-robin sampling → 32h, mAP=67.9%
    - V2 DRD: 1× forward + domain adapters, 9h, mAP~65%
    - V2_DCH: 1× forward, NO adapters, domain-balanced batch, ~6h, target mAP≥67%
    
    **Losses** (much simpler than V1/V2):
    1. Agg CE:       classification on global IDs, all samples
    2. Agg triplet:  global IDs, backbone features (BN-before, normalized)
    3. Center loss:  global IDs, BNNeck features
    4. Expert CE:    K domain-specific classifications (intra-domain ID)
    5. Expert triplet: K domain triplet losses (BN-before, normalized)
    
    **Gradient Flow - Core Innovation**:
    - All domains in every batch (domain-balanced sampling)
    - Backbone receives mixed gradients from all K domains simultaneously
    - Natural gradient direction consistency (no oscillation like round-robin)
    - Lightweight heads only (BNNeck + Classifier, no adapters/EMD)
    
    **Why DCH is superior**:
    - 49% fewer params (28M vs 55M for V1)
    - 5.3× faster training (6h vs 32h)
    - Single forward pass (vs 4× for V1)
    - Standard ResNet-50 inference (drop expert heads completely)
    - Domain information baked into backbone via gradient alignment
    """
    feat_dim = 2048  # ResNet-50 output dimension

    # Loss components
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)

    # Domain-specific classifiers: each domain has its own ID space
    if domain_num_classes is not None:
        xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
        print(f"[V2_DCH] Domain ID spaces: {domain_num_classes}")
    else:
        # Fallback: use global num_classes for all domains (less efficient)
        xent_experts = [xent_agg] * 3
        print(f"[V2_DCH] Warning: domain_num_classes not provided, using global num_classes={num_classes}")

    # Hyperparameters
    expert_loss_weight = getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0)  # balance agg vs expert
    didn_adv_weight = getattr(cfg.SOLVER, 'DIDN_ADV_WEIGHT', 0.1)  # DIDN adversarial loss weight

    def loss_func(output_dict, target_domain, target_agg):
        """
        Args:
            output_dict: dict from BaselineV2_DCH.forward(training=True)
                - 'score_agg': (B, num_classes) global ID scores
                - 'feat_agg_bn': (B, 2048) aggregation BNNeck features (after BN)
                - 'feat_before_bn': (B, 2048) backbone features (BN-before, for triplet)
                - 'expert_outputs': list of dicts with domain-specific predictions
            target_domain: (B,) domain-specific person IDs (intra-domain ID space)
            target_agg: (B,) global person IDs (used for agg classification & center loss)
        """
        score_agg = output_dict['score_agg']
        feat_agg_bn = output_dict['feat_agg_bn'].float()
        feat_before_bn = output_dict['feat_before_bn'].float()  # backbone features for triplet
        expert_outputs = output_dict['expert_outputs']

        # ====== Aggregation Losses ======
        # 1. Global classification loss (all samples, global ID space)
        loss_cls_agg = xent_agg(score_agg, target_agg)

        # 2. Global triplet loss (all samples, using BN-before features, normalized)
        loss_triplet_agg = triplet(feat_before_bn, target_agg, normalize_feature=True)[0]

        # 3. Center loss (all samples, using BNNeck features, global ID space)
        loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn, target_agg)

        # ====== Expert Losses (domain-specific supervision) ======
        loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
        loss_triplet_expert = torch.tensor(0.0, device=score_agg.device)
        num_active = 0

        for dout in expert_outputs:
            d = dout['domain_id']  # domain index 0, 1, or 2
            mask = dout['mask']    # boolean mask for domain d samples
            score_d = dout['score']         # (n_d, domain_num_classes[d])
            feat_d = dout['feat_before_bn']  # (n_d, 2048) BN-before features
            target_d = target_domain[mask]    # (n_d,) intra-domain IDs

            if len(target_d) > 0:
                # Domain-specific classification: intra-domain ID prediction
                loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)

                # Domain-specific triplet: intra-domain mining (BN-before, normalized)
                loss_triplet_expert = loss_triplet_expert + triplet(feat_d.float(), target_d, normalize_feature=True)[0]

                num_active += 1

        if num_active > 0:
            loss_cls_expert = loss_cls_expert / num_active
            loss_triplet_expert = loss_triplet_expert / num_active

        # ====== Total Loss ======
        total_loss = (loss_cls_agg + 
                      loss_triplet_agg + 
                      loss_center + 
                      expert_loss_weight * (loss_cls_expert + loss_triplet_expert))

        # ====== DIDN Adversarial Domain Classification Loss (GRL+CE) ======
        # 每个DIDN模块对输出特征x_out做GAP → GRL → 域分类, 推动输出去域化
        # L_adv = Σ_layers CE(domain_logits, domain_labels) / num_layers
        didn_outputs = output_dict.get('didn_outputs', [])
        domain_labels = output_dict.get('domain_labels', None)
        loss_adv = torch.tensor(0.0, device=score_agg.device)
        if didn_outputs and domain_labels is not None:
            for aux in didn_outputs:
                domain_logits = aux['domain_logits'].float()  # (B, num_domains)
                loss_adv = loss_adv + F.cross_entropy(domain_logits, domain_labels)
            loss_adv = loss_adv / len(didn_outputs)
            total_loss = total_loss + didn_adv_weight * loss_adv

        # Debug logging
        counter = getattr(loss_func, '_counter', 0) + 1
        loss_func._counter = counter
        if counter % 100 == 0:
            logger.info(f"\n[V2_DCH Loss] iter={counter}:")
            logger.info(f"  cls_agg={loss_cls_agg.item():.4f}, trip_agg={loss_triplet_agg.item():.4f}")
            logger.info(f"  center={loss_center.item():.4f}")
            logger.info(f"  cls_expert={loss_cls_expert.item():.4f}, trip_expert={loss_triplet_expert.item():.4f}")
            if didn_outputs:
                gate_mean = sum(a['gate'].mean().item() for a in didn_outputs) / len(didn_outputs)
                gate_std = sum(a['gate'].std().item() for a in didn_outputs) / len(didn_outputs)
                logger.info(f"  adv={loss_adv.item():.4f} (w={didn_adv_weight}, g_mean={gate_mean:.4f}, g_std={gate_std:.4f})")
            logger.info(f"  total={total_loss.item():.4f} (expert_weight={expert_loss_weight})\n")

        return total_loss

    return loss_func, center_criterion



def make_loss_with_center_v3(cfg, num_classes, domain_num_classes=None):
    """V3 Loss: 与V2_DCH相同的损失函数（DSBN变化在模型侧，损失不变）
    
    Losses:
    1. Agg CE (全局ID, label smoothing)
    2. Agg triplet (BN前特征, L2归一化)
    3. Center loss (BN后特征)
    4. Expert CE (域内ID, label smoothing) × K
    5. Expert triplet (域内BN前特征, L2归一化) × K
    """
    feat_dim = 2048
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)

    if domain_num_classes is not None:
        xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
        print(f"[V3 Loss] Domain ID spaces: {domain_num_classes}")
    else:
        xent_experts = [xent_agg] * 3
        print(f"[V3 Loss] Warning: domain_num_classes not provided, using global num_classes={num_classes}")

    expert_loss_weight = getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0)

    def loss_func(output_dict, target_domain, target_agg):
        score_agg = output_dict['score_agg']
        feat_agg_bn = output_dict['feat_agg_bn'].float()
        feat_before_bn = output_dict['feat_before_bn'].float()
        expert_outputs = output_dict['expert_outputs']

        # Aggregation losses
        loss_cls_agg = xent_agg(score_agg, target_agg)
        loss_triplet_agg = triplet(feat_before_bn, target_agg, normalize_feature=True)[0]
        loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn, target_agg)

        # Expert losses
        loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
        loss_triplet_expert = torch.tensor(0.0, device=score_agg.device)
        num_active = 0

        for dout in expert_outputs:
            d = dout['domain_id']
            mask = dout['mask']
            score_d = dout['score']
            feat_d = dout['feat_before_bn']
            target_d = target_domain[mask]

            if len(target_d) > 0:
                loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)
                loss_triplet_expert = loss_triplet_expert + triplet(feat_d.float(), target_d, normalize_feature=True)[0]
                num_active += 1

        if num_active > 0:
            loss_cls_expert = loss_cls_expert / num_active
            loss_triplet_expert = loss_triplet_expert / num_active

        total_loss = (loss_cls_agg +
                      loss_triplet_agg +
                      loss_center +
                      expert_loss_weight * (loss_cls_expert + loss_triplet_expert))

        counter = getattr(loss_func, '_counter', 0) + 1
        loss_func._counter = counter
        if counter % 100 == 0:
            logger.info(f"\n[V3 Loss] iter={counter}:")
            logger.info(f"  cls_agg={loss_cls_agg.item():.4f}, trip_agg={loss_triplet_agg.item():.4f}")
            logger.info(f"  center={loss_center.item():.4f}")
            logger.info(f"  cls_expert={loss_cls_expert.item():.4f}, trip_expert={loss_triplet_expert.item():.4f}")
            logger.info(f"  total={total_loss.item():.4f} (expert_weight={expert_loss_weight})\n")

        return total_loss

    return loss_func, center_criterion


# ============ V2_DCH+: Circle Loss + Metric Dropout + Cross-domain Mining ============

def make_loss_with_center_v2_dch_plus(cfg, num_classes, domain_num_classes=None):
    """V2_DCH+ Loss: 三重改进解决triplet loss坍塌问题

    改进点:
    1. Circle Loss 替代 TripletLoss — 自适应权重，永不坍塌
    2. Metric Dropout — 对度量学习特征施加dropout，打破已满足的配对
    3. Cross-domain Circle Loss — 仅挖掘跨域负样本对，强制域对齐

    损失组成:
    - Agg CE + Agg Circle(+dropout) + Center + Expert CE + Expert Circle(+dropout) + Cross-domain Circle
    """
    feat_dim = 2048

    # Circle Loss 替代 TripletLoss
    circle_scale = getattr(cfg.SOLVER, 'CIRCLE_SCALE', 64)
    circle_margin = getattr(cfg.SOLVER, 'CIRCLE_MARGIN', 0.25)
    circle = CircleLoss(scale=circle_scale, margin=circle_margin)

    # Circle Loss 权重 (circle loss 量级~6, triplet~0.08, 需要缩放)
    circle_loss_weight = getattr(cfg.SOLVER, 'CIRCLE_LOSS_WEIGHT', 0.1)

    # Metric Dropout rate
    metric_drop_rate = getattr(cfg.SOLVER, 'METRIC_DROP_RATE', 0.1)

    # Cross-domain loss weight
    cross_domain_weight = getattr(cfg.SOLVER, 'CROSS_DOMAIN_WEIGHT', 0.5)

    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)

    if domain_num_classes is not None:
        xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
        print(f"[V2_DCH+] Domain ID spaces: {domain_num_classes}")
    else:
        xent_experts = [xent_agg] * 3
        print(f"[V2_DCH+] Warning: domain_num_classes not provided")

    expert_loss_weight = getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0)
    print(f"[V2_DCH+] circle(s={circle_scale}, m={circle_margin}, w={circle_loss_weight}), "
          f"metric_drop={metric_drop_rate}, cross_domain_w={cross_domain_weight}")

    def loss_func(output_dict, target_domain, target_agg):
        score_agg = output_dict['score_agg']
        feat_agg_bn = output_dict['feat_agg_bn'].float()
        feat_before_bn = output_dict['feat_before_bn'].float()
        expert_outputs = output_dict['expert_outputs']

        # ====== Aggregation Losses ======
        # 1. CE (不变)
        loss_cls_agg = xent_agg(score_agg, target_agg)

        # 2. Circle Loss + Metric Dropout (替代triplet)
        feat_metric = F.dropout(feat_before_bn, p=metric_drop_rate, training=True)
        loss_circle_agg = circle(feat_metric, target_agg, normalize_feature=True)

        # 3. Center loss (不变)
        loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn, target_agg)

        # ====== Expert Losses ======
        loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
        loss_circle_expert = torch.tensor(0.0, device=score_agg.device)
        num_active = 0

        for dout in expert_outputs:
            d = dout['domain_id']
            mask = dout['mask']
            score_d = dout['score']
            feat_d = dout['feat_before_bn'].float()
            target_d = target_domain[mask]

            if len(target_d) > 0:
                loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)
                feat_d_metric = F.dropout(feat_d, p=metric_drop_rate, training=True)
                loss_circle_expert = loss_circle_expert + circle(feat_d_metric, target_d, normalize_feature=True)
                num_active += 1

        if num_active > 0:
            loss_cls_expert = loss_cls_expert / num_active
            loss_circle_expert = loss_circle_expert / num_active

        # ====== Cross-domain Circle Loss (P2) ======
        # 仅挖掘跨域负样本对: anchor来自域A，negative来自域B
        # 强制backbone产生域不变特征
        loss_cross = torch.tensor(0.0, device=score_agg.device)
        if cross_domain_weight > 0 and len(expert_outputs) >= 2:
            N = feat_before_bn.size(0)
            domain_per_sample = torch.full((N,), -1, dtype=torch.long, device=feat_before_bn.device)
            for dout in expert_outputs:
                domain_per_sample[dout['mask']] = dout['domain_id']

            valid = domain_per_sample >= 0
            if valid.sum() > 2:
                feat_cross = feat_before_bn[valid]
                labels_cross = target_agg[valid]
                domain_cross = domain_per_sample[valid]

                Nv = feat_cross.size(0)
                dom_col = domain_cross.view(Nv, 1)
                lab_col = labels_cross.view(Nv, 1)
                is_cross_domain = ~dom_col.eq(dom_col.t())
                is_diff_id = ~lab_col.eq(lab_col.t())
                neg_mask_cross = is_cross_domain & is_diff_id

                if neg_mask_cross.any():
                    feat_cross_drop = F.dropout(feat_cross, p=metric_drop_rate, training=True)
                    loss_cross = circle(feat_cross_drop, labels_cross,
                                        normalize_feature=True,
                                        neg_mask_override=neg_mask_cross)

        # ====== Total ======
        # circle_loss_weight 缩放所有 circle loss 项，使梯度量级与 CE 匹配
        total_loss = (loss_cls_agg +
                      circle_loss_weight * loss_circle_agg +
                      loss_center +
                      expert_loss_weight * (loss_cls_expert + circle_loss_weight * loss_circle_expert) +
                      cross_domain_weight * circle_loss_weight * loss_cross)

        # Debug logging
        counter = getattr(loss_func, '_counter', 0) + 1
        loss_func._counter = counter
        if counter % 100 == 0:
            logger.info(f"\n[V2_DCH+ Loss] iter={counter}:")
            logger.info(f"  cls_agg={loss_cls_agg.item():.4f}, circle_agg={loss_circle_agg.item():.4f}")
            logger.info(f"  center={loss_center.item():.4f}")
            logger.info(f"  cls_expert={loss_cls_expert.item():.4f}, circle_expert={loss_circle_expert.item():.4f}")
            logger.info(f"  cross_domain={loss_cross.item():.4f}")
            logger.info(f"  total={total_loss.item():.4f} (expert_w={expert_loss_weight}, circle_w={circle_loss_weight}, cross_w={cross_domain_weight})\n")

        return total_loss

    return loss_func, center_criterion


def _hard_ap_an_distances_normalized(features, labels):
    """在 L2 归一化特征空间中向量化计算每个样本的 hardest positive (max AP, 排除自身对角线) 与 hardest negative (min AN) 欧氏距离。"""
    N = features.size(0)
    if N < 2:
        return None, None
    with torch.cuda.amp.autocast(enabled=False):
        feats = F.normalize(features.float(), p=2, dim=1)
        sim = torch.mm(feats, feats.t()).float()
        dist_mat = (2.0 - 2.0 * sim).clamp(min=1e-12).sqrt()

        eq_mask = labels.unsqueeze(1).eq(labels.unsqueeze(0))
        is_neg = ~eq_mask
        is_pos = eq_mask.clone()
        is_pos.fill_diagonal_(False)

        if not (is_pos.sum(dim=1) > 0).all() or not (is_neg.sum(dim=1) > 0).all():
            dist_ap_list, dist_an_list = [], []
            for i in range(N):
                pos_d = dist_mat[i][is_pos[i]]
                neg_d = dist_mat[i][is_neg[i]]
                if pos_d.numel() > 0 and neg_d.numel() > 0:
                    dist_ap_list.append(pos_d.max())
                    dist_an_list.append(neg_d.min())
            if not dist_ap_list:
                return None, None
            return torch.stack(dist_ap_list), torch.stack(dist_an_list)

        dist_ap = dist_mat.masked_fill(~is_pos, -1.0).max(dim=1)[0]
        dist_an = dist_mat.masked_fill(~is_neg, 1e4).min(dim=1)[0]
        return dist_ap, dist_an


def make_loss_with_center_meta_didn(cfg, num_classes, domain_num_classes=None):
    """Joint Loss for BaselineMetaDIDN (Multi-Expert META + Global-DIDN + Dual-View JS).

    全程在 FP32 (autocast disabled) 下计算损失以确保大批次数值稳定性:
      1. Global-DIDN 聚合分支: 全局 ID LabelSmooth CE + L2-Norm Triplet + Center Loss
      2. 3 个域专属 BN 专家分支: 各域子批次并行计算域内 ID LabelSmooth CE + L2-Norm Triplet
      3. META Mimic F_final 分支: 跨专家 RMS-EMD 动态聚合特征与本域专家特征的距离保持损失 (MarginRankingLoss)
      4. DIDN 对抗域分类损失: Global-DIDN layer4 各模块 GRL + CE 域判别损失
    """
    feat_dim = 512 if cfg.MODEL.NAME in ('resnet18', 'resnet34') else 2048
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    ranking_loss = nn.MarginRankingLoss(margin=0.0)

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)
        if domain_num_classes is not None:
            xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
            print(f"[META_DIDN] LabelSmooth ON: global={num_classes}, experts={domain_num_classes}")
        else:
            xent_experts = [xent_agg] * 3
    else:
        xent_agg = F.cross_entropy
        xent_experts = [F.cross_entropy] * (len(domain_num_classes) if domain_num_classes else 3)

    expert_loss_weight = getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0)
    meta_loss_weight = getattr(cfg.SOLVER, 'META_LOSS_WEIGHT', 0.5)
    didn_adv_weight = getattr(cfg.SOLVER, 'DIDN_ADV_WEIGHT', 1.0)

    def loss_func(output_dict, target_domain, target_agg):
        with torch.cuda.amp.autocast(enabled=False):
            score_agg = output_dict['score_agg'].float()
            feat_agg_bn = output_dict['feat_agg_bn'].float()
            feat_before_bn = output_dict['feat_before_bn'].float()
            feat_final_before_bn = output_dict.get('feat_final_before_bn', None)
            expert_outputs = output_dict['expert_outputs']

            # 1. Global-DIDN Aggregation Losses
            loss_cls_agg = xent_agg(score_agg, target_agg)
            loss_triplet_agg = triplet(feat_before_bn, target_agg, normalize_feature=True)[0]
            loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn, target_agg)

            # 2. Domain-Specific Experts + 3. META Mimic F_final Metric Loss
            loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
            loss_triplet_expert = torch.tensor(0.0, device=score_agg.device)
            loss_metric_final = torch.tensor(0.0, device=score_agg.device)
            num_active = 0
            num_metric_active = 0

            for dout in expert_outputs:
                d = dout['domain_id']
                mask = dout['mask']
                score_d = dout['score'].float()
                feat_d = dout['feat_before_bn'].float()
                target_d = target_domain[mask]

                if len(target_d) > 1:
                    loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)
                    loss_triplet_expert = loss_triplet_expert + triplet(feat_d, target_d, normalize_feature=True)[0]
                    num_active += 1

                    if feat_final_before_bn is not None and meta_loss_weight > 0:
                        feat_final_d = feat_final_before_bn[mask].float()
                        dist_exp_ap, dist_exp_an = _hard_ap_an_distances_normalized(feat_d.detach(), target_d)
                        dist_fin_ap, dist_fin_an = _hard_ap_an_distances_normalized(feat_final_d, target_d)
                        if dist_exp_ap is not None and dist_fin_ap is not None:
                            y = torch.ones_like(dist_exp_ap)
                            m_loss_d = ranking_loss(dist_exp_ap, dist_fin_ap, y) + ranking_loss(dist_fin_an, dist_exp_an, y)
                            loss_metric_final = loss_metric_final + torch.clamp(m_loss_d, max=10.0)
                            num_metric_active += 1

            if num_active > 0:
                loss_cls_expert = loss_cls_expert / num_active
                loss_triplet_expert = loss_triplet_expert / num_active
            if num_metric_active > 0:
                loss_metric_final = (loss_metric_final / num_metric_active) * meta_loss_weight

            total_loss = (
                loss_cls_agg
                + loss_triplet_agg
                + loss_center
                + expert_loss_weight * (loss_cls_expert + loss_triplet_expert)
                + loss_metric_final
            )

            # 4. DIDN Adversarial Domain Classification Loss (GRL + CE)
            didn_outputs = output_dict.get('didn_outputs', [])
            domain_labels = output_dict.get('domain_labels', None)
            loss_adv = torch.tensor(0.0, device=score_agg.device)
            if didn_outputs and domain_labels is not None:
                for aux in didn_outputs:
                    domain_logits = aux['domain_logits'].float()
                    loss_adv = loss_adv + F.cross_entropy(domain_logits, domain_labels)
                loss_adv = loss_adv / len(didn_outputs)
                total_loss = total_loss + didn_adv_weight * loss_adv

            counter = getattr(loss_func, '_counter', 0) + 1
            loss_func._counter = counter
            if counter % 100 == 0:
                logger.info(f"\n[META_DIDN Loss] iter={counter}:")
                logger.info(f"  cls_agg={loss_cls_agg.item():.4f}, trip_agg={loss_triplet_agg.item():.4f}, center={loss_center.item():.4f}")
                logger.info(f"  cls_expert={loss_cls_expert.item():.4f}, trip_expert={loss_triplet_expert.item():.4f} (w={expert_loss_weight})")
                logger.info(f"  metric_F_final={loss_metric_final.item():.4f} (w={meta_loss_weight})")
                if didn_outputs:
                    gate_mean = sum(a['gate'].mean().item() for a in didn_outputs) / len(didn_outputs)
                    gate_std = sum(a['gate'].std().item() for a in didn_outputs) / len(didn_outputs)
                    logger.info(f"  adv={loss_adv.item():.4f} (w={didn_adv_weight}, g_mean={gate_mean:.4f}, g_std={gate_std:.4f})")
                logger.info(f"  subtotal={total_loss.item():.4f}\n")

            return total_loss

    return loss_func, center_criterion


def make_loss_with_center_vit_didn(cfg, num_classes, domain_num_classes=None, feat_dim=768):
    """Single-Backbone ViT-PRIDE Loss (FP32-protected under AMP):
    1. Global Agg CE (LabelSmooth) + Global Triplet (L2-normalized before BNNeck) + CenterLoss (768-d)
    2. Optional Multi-Domain Auxiliary Expert CE + Triplet (when EXPERT_LOSS_WEIGHT > 0)
    3. Deep 3-Block Token-DIDN Adversarial Domain Loss (progressive DANN GRL + CE)
    """
    import logging
    logger = logging.getLogger("reid_baseline.debug")

    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)
    xent_agg = CrossEntropyLabelSmooth(num_classes=num_classes)

    if domain_num_classes is not None:
        xent_experts = [CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes]
    else:
        xent_experts = [xent_agg] * 3

    expert_loss_weight = float(getattr(cfg.SOLVER, 'EXPERT_LOSS_WEIGHT', 1.0))
    didn_adv_weight = float(getattr(cfg.SOLVER, 'DIDN_ADV_WEIGHT', 1.0))

    def loss_func(output_dict, target_domain, target_agg):
        with torch.cuda.amp.autocast(enabled=False):
            score_agg = output_dict['score_agg'].float()
            feat_agg_bn = output_dict['feat_agg_bn'].float()
            feat_before_bn = output_dict['feat_before_bn'].float()
            expert_outputs = output_dict.get('expert_outputs', [])

            loss_cls_agg = xent_agg(score_agg, target_agg)
            loss_triplet_agg = triplet(feat_before_bn, target_agg, normalize_feature=True)[0]
            loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_agg_bn, target_agg)

            loss_cls_expert = torch.tensor(0.0, device=score_agg.device)
            loss_triplet_expert = torch.tensor(0.0, device=score_agg.device)
            num_active = 0

            if expert_loss_weight > 0.0 and expert_outputs:
                for dout in expert_outputs:
                    d = dout['domain_id']
                    mask = dout['mask']
                    score_d = dout['score'].float()
                    feat_d = dout['feat_before_bn'].float()
                    target_d = target_domain[mask]
                    if len(target_d) > 0:
                        loss_cls_expert = loss_cls_expert + xent_experts[d](score_d, target_d)
                        loss_triplet_expert = loss_triplet_expert + triplet(feat_d, target_d, normalize_feature=True)[0]
                        num_active += 1
                if num_active > 0:
                    loss_cls_expert = loss_cls_expert / num_active
                    loss_triplet_expert = loss_triplet_expert / num_active

            total_loss = (
                loss_cls_agg
                + loss_triplet_agg
                + loss_center
                + expert_loss_weight * (loss_cls_expert + loss_triplet_expert)
            )

            didn_outputs = output_dict.get('didn_outputs', [])
            domain_labels = output_dict.get('domain_labels', None)
            loss_adv = torch.tensor(0.0, device=score_agg.device)
            if didn_adv_weight > 0.0 and didn_outputs and domain_labels is not None:
                for aux in didn_outputs:
                    domain_logits = aux['domain_logits'].float()
                    loss_adv = loss_adv + F.cross_entropy(domain_logits, domain_labels)
                loss_adv = loss_adv / len(didn_outputs)
                total_loss = total_loss + didn_adv_weight * loss_adv

            counter = getattr(loss_func, '_counter', 0) + 1
            loss_func._counter = counter
            if counter % 100 == 0:
                logger.info(f"\n[ViT_PRIDE Loss] iter={counter}:")
                logger.info(
                    f"  cls_agg={loss_cls_agg.item():.4f}, trip_agg={loss_triplet_agg.item():.4f}, "
                    f"center={loss_center.item():.4f}"
                )
                if expert_loss_weight > 0.0 and num_active > 0:
                    logger.info(
                        f"  cls_expert={loss_cls_expert.item():.4f}, trip_expert={loss_triplet_expert.item():.4f} "
                        f"(w={expert_loss_weight})"
                    )
                if didn_outputs:
                    g_mean = sum(a['gate'].mean().item() for a in didn_outputs) / len(didn_outputs)
                    g_std = sum(a['gate'].std().item() for a in didn_outputs) / len(didn_outputs)
                    r_mean = sum((a['rho'].mean().item() if isinstance(a['rho'], torch.Tensor) else float(a['rho'])) for a in didn_outputs if 'rho' in a) / max(1, len(didn_outputs))
                    logger.info(
                        f"  adv={loss_adv.item():.4f} (w={didn_adv_weight}, g_mean={g_mean:.4f}, "
                        f"g_std={g_std:.4f}, rho={r_mean:.4f})"
                    )
                logger.info(f"  subtotal={total_loss.item():.4f}")

            return total_loss

    return loss_func, center_criterion
