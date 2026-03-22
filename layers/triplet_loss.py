# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
import torch
from torch import nn
import torch.nn.functional as F


def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x


def euclidean_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [m, d]
      y: pytorch Variable, with shape [n, d]
    Returns:
      dist: pytorch Variable, with shape [m, n]
    """
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist.addmm_(1, -2, x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def hard_example_mining(dist_mat, labels, return_inds=False):
    """For each anchor, find the hardest positive and negative sample.
    Args:
      dist_mat: pytorch Variable, pair wise distance between samples, shape [N, N]
      labels: pytorch LongTensor, with shape [N]
      return_inds: whether to return the indices. Save time if `False`(?)
    Returns:
      dist_ap: pytorch Variable, distance(anchor, positive); shape [N]
      dist_an: pytorch Variable, distance(anchor, negative); shape [N]
      p_inds: pytorch LongTensor, with shape [N];
        indices of selected hard positive samples; 0 <= p_inds[i] <= N - 1
      n_inds: pytorch LongTensor, with shape [N];
        indices of selected hard negative samples; 0 <= n_inds[i] <= N - 1
    NOTE: Only consider the case in which all labels have same num of samples,
      thus we can cope with all anchors in parallel.
    """

    assert len(dist_mat.size()) == 2
    assert dist_mat.size(0) == dist_mat.size(1)
    N = dist_mat.size(0)

    # shape [N, N]
    labels = labels.view(N, 1)
    is_pos = labels.eq(labels.t())
    is_neg = ~is_pos

    # Exclude self-comparisons from positives.
    diag = torch.arange(N, device=dist_mat.device)
    is_pos[diag, diag] = 0

    # Use masked max/min so we don't assume each label has the same number of samples.
    # This makes the function robust when a pid appears an uneven number of times in a batch.
    very_small = dist_mat.new_full((), -1e9)
    very_large = dist_mat.new_full((), 1e9)

    dist_ap_mat = dist_mat.clone()
    dist_ap_mat[~is_pos] = very_small
    dist_ap, relative_p_inds = dist_ap_mat.max(dim=1)

    dist_an_mat = dist_mat.clone()
    dist_an_mat[~is_neg] = very_large
    dist_an, relative_n_inds = dist_an_mat.min(dim=1)

    # If an anchor has no positive (besides itself) or no negatives, replace sentinel values.
    has_pos = is_pos.any(dim=1)
    has_neg = is_neg.any(dim=1)
    dist_ap = torch.where(has_pos, dist_ap, dist_ap.new_zeros(dist_ap.size()))
    dist_an = torch.where(has_neg, dist_an, dist_an.new_zeros(dist_an.size()))

    if return_inds:
        # When there is no valid pos/neg, fall back to self index.
        p_inds = relative_p_inds.clone()
        n_inds = relative_n_inds.clone()
        p_inds = torch.where(has_pos, p_inds, diag)
        n_inds = torch.where(has_neg, n_inds, diag)
        return dist_ap, dist_an, p_inds, n_inds

    return dist_ap, dist_an


class TripletLoss(object):
    """Modified from Tong Xiao's open-reid (https://github.com/Cysu/open-reid).
    Related Triplet Loss theory can be found in paper 'In Defense of the Triplet
    Loss for Person Re-Identification'."""

    def __init__(self, margin=None):
        self.margin = margin
        if margin is not None:
            self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        else:
            self.ranking_loss = nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, normalize_feature=False):
        if normalize_feature:
            global_feat = normalize(global_feat, axis=-1)
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(
            dist_mat, labels)
        y = dist_an.new().resize_as_(dist_an).fill_(1)
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)
        return loss, dist_ap, dist_an

class CircleLoss(nn.Module):
    """Circle Loss (Sun et al., CVPR 2020) — 自适应度量学习，永不坍塌。

    核心：为每对相似度赋予自适应权重，难样本对获得更大梯度，
    因此即使训练后期所有样本都"满足margin"，仍能获得非零梯度。

    公式 (per anchor i):
      L_i = softplus( logsumexp_j∈neg(s·αn·(sn-Δn)) + logsumexp_j∈pos(-s·αp·(sp-Δp)) )
    其中 αp = [Op - sp]+, αn = [sn - On]+

    对比 hard-margin triplet loss:
      - Triplet: max(0, d_p - d_n + m) → 当全部满足时梯度=0 (坍塌)
      - Circle:  自适应 α_p, α_n 确保永远有学习信号
    """
    def __init__(self, scale=64, margin=0.25, op=0.9, on=0.6):
        super().__init__()
        self.scale = scale     # s: logit缩放因子
        self.margin = margin   # m: 决策边界
        self.op = op           # O_p: 正样本对的最优余弦
        self.on = on           # O_n: 负样本对的最优余弦

    def forward(self, feat, labels, normalize_feature=True, neg_mask_override=None):
        """
        Args:
            feat: (N, D) 特征
            labels: (N,) 标签
            normalize_feature: 是否L2归一化 (计算余弦相似度)
            neg_mask_override: (N, N) bool, 若提供则替代默认负样本掩码
                               用于cross-domain mining等场景
        Returns:
            loss: 标量
        """
        if normalize_feature:
            feat = normalize(feat, axis=-1)

        # 余弦相似度矩阵 (N, N)
        sim_mat = torch.mm(feat, feat.t())

        N = feat.size(0)
        labels_col = labels.view(N, 1)
        is_pos = labels_col.eq(labels_col.t())  # (N, N) bool
        is_neg = ~is_pos

        # 排除自身对角线
        diag = torch.eye(N, dtype=torch.bool, device=feat.device)
        is_pos = is_pos & ~diag

        if neg_mask_override is not None:
            is_neg = neg_mask_override

        # 如果没有正对或负对，返回0
        if not is_pos.any() or not is_neg.any():
            return feat.new_zeros(1, requires_grad=True)

        delta_p = 1 - self.margin
        delta_n = self.margin

        # 自适应权重 (detach — 不参与梯度计算)
        ap = (self.op - sim_mat.detach()).clamp(min=0)  # (N, N)
        an = (sim_mat.detach() - self.on).clamp(min=0)  # (N, N)

        # Logits
        logit_p = -self.scale * ap * (sim_mat - delta_p)  # (N, N)
        logit_n = self.scale * an * (sim_mat - delta_n)    # (N, N)

        # 用-inf掩码非正/非负位置
        NEG_INF = float('-inf')
        logit_p = logit_p.masked_fill(~is_pos, NEG_INF)
        logit_n = logit_n.masked_fill(~is_neg, NEG_INF)

        # Per-anchor: L_i = softplus(logsumexp_pos_i + logsumexp_neg_i)
        lse_p = torch.logsumexp(logit_p, dim=1)  # (N,)
        lse_n = torch.logsumexp(logit_n, dim=1)  # (N,)
        per_anchor = F.softplus(lse_p + lse_n)    # (N,)

        # 仅平均有效anchor (同时有正对和负对)
        has_pos = is_pos.any(dim=1)
        has_neg = is_neg.any(dim=1)
        valid = has_pos & has_neg

        if valid.sum() == 0:
            return feat.new_zeros(1, requires_grad=True)

        return per_anchor[valid].mean()


class CrossEntropyLabelSmooth(nn.Module):
    """Cross entropy loss with label smoothing regularizer.

    Reference:
    Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    Equation: y = (1 - epsilon) * y + epsilon / K.

    Args:
        num_classes (int): number of classes.
        epsilon (float): weight.
    """
    def __init__(self, num_classes, epsilon=0.1, use_gpu=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.use_gpu = use_gpu
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        log_probs = self.logsoftmax(inputs)
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).data.cpu(), 1)
        if self.use_gpu: targets = targets.cuda()
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * log_probs).mean(0).sum()
        return loss