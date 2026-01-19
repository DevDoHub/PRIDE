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

    def loss_func(score, Finv_domain_score, Fspe_domain_score, ws_4, feat, target, domain_label=None):
        if cfg.MODEL.METRIC_LOSS_TYPE == 'center':
            if cfg.MODEL.IF_LABELSMOOTH == 'on':
                return xent(score, target) + \
                        cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat, target)
            else:
                return F.cross_entropy(score, target) + \
                        cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat, target)

        elif cfg.MODEL.METRIC_LOSS_TYPE == 'triplet_center':
            if cfg.MODEL.IF_LABELSMOOTH == 'on':
                # 🔥 增强版域对齐策略：
                # 1. ID分类损失 (xent)
                # 2. 域对抗损失：Finv希望欺骗域分类器（最大化熵）
                # 3. 域分类损失：Fspe希望正确分类域
                # 4. MMD损失：直接最小化两个域的特征分布距离 ⭐新增
                # 5. Triplet损失
                # 6. Center损失

                # ---- Safety checks: avoid CUDA device-side assert for out-of-range labels ----
                if target.numel() > 0:
                    t_min = int(target.min().item())
                    t_max = int(target.max().item())
                    n_cls = int(score.size(1))
                    if t_min < 0 or t_max >= n_cls:
                        raise ValueError(f"Invalid target range: min={t_min}, max={t_max}, num_classes={n_cls}")

                if domain_label is not None and domain_label.numel() > 0:
                    d_min = int(domain_label.min().item())
                    d_max = int(domain_label.max().item())
                    n_dom = int(Fspe_domain_score.size(1))
                    if d_min < 0 or d_max >= n_dom:
                        raise ValueError(f"Invalid domain_label range: min={d_min}, max={d_max}, num_domains={n_dom}")
                
                # 🔴 极简版：先让模型能正常训练，只用基础ReID损失
                loss_id = xent(score, target)
                loss_triplet = triplet(feat, target)[0]
                loss_center = cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat, target)
                
                # 基础损失：标准ReID训练
                total_loss = loss_id + loss_triplet + loss_center
                
                return total_loss
            
            else:
                return F.cross_entropy(score, target) + \
                        triplet(feat, target)[0] + \
                        cfg.SOLVER.CENTER_LOSS_WEIGHT * center_criterion(feat, target)

        else:
            print('expected METRIC_LOSS_TYPE with center should be center, triplet_center'
                  'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))
    return loss_func, center_criterion