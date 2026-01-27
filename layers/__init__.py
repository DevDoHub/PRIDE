# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch.nn.functional as F

from .triplet_loss import TripletLoss, CrossEntropyLabelSmooth
from .center_loss import CenterLoss
import torch
import torch.nn as nn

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

def make_loss_with_center(cfg, num_classes):    # modified by gu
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
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)     # new add by luo
        print("label smooth on, numclasses:", num_classes)

    # 创建GRL层用于域对抗
    grl = GradientReverseLayer(lambda_=1.0)

    def loss_func(score_expert, score_final, score_agg,
                  feat_expert, feat_final, feat_agg,
                  target, target_agg, domain_label=None):
        """META-style loss function - 完整实现
        
        与META原始代码一致的损失函数组成：
        1. loss_cls_expert: Expert分类损失 (域内ID)
        2. loss_triplet_expert: Expert triplet损失 (域内ID)
        3. loss_metric_F_final: F_final与Expert的距离保持损失
        4. loss_cls_agg: Aggregation分类损失 (全局ID)
        5. loss_triplet_agg: Aggregation triplet损失 (全局ID)
        
        Args:
            score_expert: classification score from current expert
            score_final: classification score from F_final (mimic features)
            score_agg: classification score from aggregation network
            feat_expert: features from current expert
            feat_final: features from F_final (mimic features)
            feat_agg: features from aggregation network
            target: domain-specific person IDs (用于Expert)
            target_agg: global person IDs (用于Aggregation和CenterLoss)
            domain_label: domain labels
        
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
                
                # 1. Expert classification loss (域内ID)
                loss_cls_expert = xent(score_expert, target)
                
                # 2. Expert triplet loss (域内ID)
                loss_triplet_expert = triplet(feat_expert, target)[0]
                
                # 3. Center loss (全局ID)
                loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
                
                # ============ F_final 和 Aggregation 损失 ============
                loss_metric_F_final = torch.tensor(0.0, device=score_expert.device)
                loss_cls_agg = torch.tensor(0.0, device=score_expert.device)
                loss_triplet_agg = torch.tensor(0.0, device=score_expert.device)
                
                if score_final is not None and feat_final is not None:
                    # 4. Metric loss: 保持Expert和F_final之间的距离关系
                    # 与META原始代码一致：
                    # dist_oral_ap, dist_oral_an = self.get_pair(expert_features.detach(), targets_expert)
                    # dist_combine_ap, dist_combine_an = self.get_pair(F_final_features, targets_expert)
                    # loss_metric = ranking_loss(dist_oral_ap, dist_combine_ap, y=1) + 
                    #               ranking_loss(dist_combine_an, dist_oral_an, y=1)
                    
                    dist_expert_ap, dist_expert_an = _get_pair_distances(feat_expert.detach(), target)
                    dist_final_ap, dist_final_an = _get_pair_distances(feat_final, target)
                    
                    if dist_expert_ap is not None and dist_final_ap is not None:
                        y = torch.ones_like(dist_expert_ap)
                        # AP loss: Expert AP距离应该 < F_final AP距离
                        ap_loss = grl_ranking_loss(dist_expert_ap, dist_final_ap, y)
                        # AN loss: F_final AN距离应该 > Expert AN距离
                        an_loss = grl_ranking_loss(dist_final_an, dist_expert_an, y)
                        loss_metric_F_final = ap_loss + an_loss
                
                if score_agg is not None and feat_agg is not None:
                    # 5. Aggregation classification loss (全局ID)
                    loss_cls_agg = xent(score_agg, target_agg)
                    
                    # 6. Aggregation triplet loss (全局ID)
                    loss_triplet_agg = triplet(feat_agg, target_agg)[0]
                
                # ============ Total Loss ============
                total_loss = (loss_cls_expert + 
                             loss_triplet_expert + 
                             loss_center +
                             loss_metric_F_final +
                             loss_cls_agg +
                             loss_triplet_agg)
                
                return total_loss
            
            else:
                # Non-label-smooth version
                loss_cls_expert = F.cross_entropy(score_expert, target)
                loss_triplet_expert = triplet(feat_expert, target)[0]
                loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat_expert, target_agg)
                
                loss_metric_F_final = torch.tensor(0.0, device=score_expert.device)
                loss_cls_agg = torch.tensor(0.0, device=score_expert.device)
                loss_triplet_agg = torch.tensor(0.0, device=score_expert.device)
                
                if score_final is not None and feat_final is not None:
                    dist_expert_ap, dist_expert_an = _get_pair_distances(feat_expert.detach(), target)
                    dist_final_ap, dist_final_an = _get_pair_distances(feat_final, target)
                    
                    if dist_expert_ap is not None and dist_final_ap is not None:
                        y = torch.ones_like(dist_expert_ap)
                        loss_metric_F_final = grl_ranking_loss(dist_expert_ap, dist_final_ap, y) + \
                                             grl_ranking_loss(dist_final_an, dist_expert_an, y)
                
                if score_agg is not None and feat_agg is not None:
                    loss_cls_agg = F.cross_entropy(score_agg, target_agg)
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