# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import logging
import torch.nn.functional as F

from .triplet_loss import TripletLoss, CrossEntropyLabelSmooth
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
                  feat_expert, feat_final, feat_agg, memory_features, memory_bank_old, 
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
                
                # 对memory_features进行L2归一化
                memory_features_normalized = torch.nn.functional.normalize(memory_features, p=2, dim=1)
                
                # ============ BAU风格的特征分布Loss ============
                # 🔑 设计思想：
                # - Uniform Loss (负数): 让batch内所有特征分散 → 防止特征坍塌
                # - Domain Loss (负数): 让同域内不同ID特征分散 → 增强域内判别性  
                # - Alignment Loss (正数): 让同ID特征聚合 → 保持类内紧凑
                #
                # 数学原理：
                # total_loss = ... + alignment(正) + uniform(负) + domain(负)
                # 最小化时：alignment被减小(聚合)，负值被更负(分散)
                
                # 获取权重
                alignment_loss_weight = getattr(cfg.SOLVER, 'ALIGNMENT_LOSS_WEIGHT', 1.5)
                uniform_loss_weight = getattr(cfg.SOLVER, 'UNIFORM_LOSS_WEIGHT', 1.0)
                domain_loss_weight = getattr(cfg.SOLVER, 'DOMAIN_LOSS_WEIGHT', 1.0)
                
                # 计算三个loss
                loss_uniform_raw = uniform_loss(memory_features_normalized)
                loss_domain_raw = domain_loss(f=memory_features_normalized, memory_bank_old=memory_bank_old, dids=domain_label)
                loss_alignment_raw = alignment_loss(memory_features_normalized, target_agg)
                
                # 应用权重
                loss_uniform = uniform_loss_weight * loss_uniform_raw      # 负数
                loss_domain = domain_loss_weight * loss_domain_raw         # 负数
                loss_alignment = alignment_loss_weight * loss_alignment_raw # 正数
                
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
                             loss_triplet_agg+
                             loss_alignment+
                             loss_domain+
                             loss_uniform)
                
                # 调试：定期打印各个loss的数值（每100个batch打印一次）
                global _loss_debug_counter
                _loss_debug_counter = getattr(make_loss_with_center, '_counter', 0) + 1
                make_loss_with_center._counter = _loss_debug_counter
                if _loss_debug_counter % 100 == 0:
                    logger.info(f"\n[Loss Debug] iter={_loss_debug_counter}, domain={dominant_domain}:")
                    logger.info(f"  loss_cls_expert={loss_cls_expert.item():.4f}, loss_triplet_expert={loss_triplet_expert.item():.4f}")
                    logger.info(f"  loss_center={loss_center.item():.4f}, loss_metric_F_final={loss_metric_F_final.item():.4f}")
                    logger.info(f"  loss_cls_agg={loss_cls_agg.item():.4f}, loss_triplet_agg={loss_triplet_agg.item():.4f}")
                    logger.info(f"  loss_alignment={loss_alignment_raw.item():.4f} (used={loss_alignment.item():.4f}) [聚合]")
                    logger.info(f"  loss_domain={loss_domain_raw.item():.4f} (used={loss_domain.item():.4f}) [分散]")
                    logger.info(f"  loss_uniform={loss_uniform_raw.item():.4f} (used={loss_uniform.item():.4f}) [分散]")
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
    
    def domain_loss(f, memory_bank_old, dids):
        """
        Domain内的uniform loss：让同域内不同类别的样本分散
        
        Args:
            f: 当前batch特征 (m, D)
            c: memory bank特征 (n, D) - 包含所有domain的样本
            dids: 当前batch的domain标签 (m,) - META sampler保证都是同一个domain
        """
        c = memory_bank_old.features
        m, n = f.size(0), c.size(0)
          # (n, D)
        # 🔧 安全检查：确保有足够的样本
        if m == 0 or n == 0:
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        # 计算欧氏距离矩阵 (m, n)
        xx = torch.pow(f, 2).sum(1, keepdim=True).expand(m, n)
        yy = torch.pow(c, 2).sum(1, keepdim=True).expand(n, m).t()
        dist = xx + yy - 2 * f @ c.t()
        
        # 🔧 因为每个batch只有一个domain，直接用第一个样本的domain ID
        current_domain = dids[0].item()
        
        # 创建同域mask：只选择memory bank中与当前domain相同的样本
        # memory_bank.labels应该在初始化时包含所有domain的样本
        domain_mask = (memory_bank_old.labels == current_domain).float()  # (n,)
        
        # 检查同域样本数量
        same_domain_count = domain_mask.sum().item()
        if same_domain_count < 2:
            # 同域样本太少，无法计算uniform loss
            logger.warning(f"Domain {current_domain} has only {same_domain_count} samples in memory bank")
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        # 给不同domain的位置加巨大惩罚，排序时会被排到最后
        masked_dist = dist + (9999999.) * (1 - domain_mask.unsqueeze(0))  # (m, n)
        
        # 升序排序：距离最近的在前
        sorted_dist, indices = torch.sort(masked_dist, dim=1, descending=False)
        
        # 取前k个邻居（跳过自己），只保留同域样本
        # ⚠️ 关键：不要取太多，否则会包含被mask的大距离样本
        k = min(10, same_domain_count - 1, m)  # 最多取10个邻居
        if k < 1:
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        sorted_dist = sorted_dist[:, 1:k+1]  # 跳过自己(第0个)，取前k个
        
        # 🔧 数值稳定性修复：限制距离范围，防止exp下溢
        sorted_dist = torch.clamp(sorted_dist, min=0.0, max=50.0)  # 限制最大距离
        
        # ✅ BAU原始公式（负数是正确的！）
        # loss = log(mean(exp(-2*dist))) 输出负值 ∈ (-∞, 0)
        # 最小化负值 = 让它更负 = 让exp更小 = 让dist变大 = 特征分散 ✓
        loss = sorted_dist.mul(-2).exp().mean().add(1e-8).log()
        
        return loss
    
    def uniform_loss(f):
        """
        Uniform loss: 让batch内的样本尽可能分散
        
        公式修正: loss = -log(mean(exp(-t*||zi-zj||^2)))
        这个公式本身会产生负值(因为exp的结果<1)，我们取负号使其为正值
        最小化 -loss = 最大化 log(mean(exp(-t*dist^2))) = 让dist变大 = 让特征分散
        
        Args:
            f: batch特征 (m, D)
        """
        m = f.size(0)
        if m < 2:
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        # 计算batch内所有样本对的距离
        dist = torch.pdist(f, p=2)  # (m*(m-1)/2,) 所有pair的距离
        
        # 🔧 数值稳定性修复：限制距离范围
        dist = torch.clamp(dist, min=0.0, max=50.0)
        
        # ✅ BAU原始公式（负数是正确的！）
        # loss = log(mean(exp(-2*dist²))) 输出负值 ∈ (-∞, 0)
        # 最小化负值 = 让它更负 = 让exp更小 = 让dist变大 = 特征分散 ✓
        loss = dist.pow(2).mul(-2).exp().mean().add(1e-8).log()
        
        return loss
    
    def alignment_loss(f, target):
        """
        Alignment Loss: 让同ID的样本特征接近（平衡 uniform 和 domain 的分散效果）
        
        这是适配META框架的Alignment Loss：
        - 在 batch 内计算所有样本对的距离
        - 只对同ID的样本对计算loss（正样本对）
        - 最小化同ID样本之间的距离 = 聚合效果
        
        与Triplet Loss的区别：
        - Triplet只关注hardest positive/negative
        - Alignment关注所有同ID样本对的平均距离
        - 更强的聚合约束
        
        Args:
            f: batch特征 (m, D)，已归一化
            target: person ID 标签 (m,)
        
        Returns:
            对同ID样本对的平均距离（正数）
        """
        m = f.size(0)
        if m < 2:
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        # 🔧 修复：使用sqrt后的欧氏距离，而不是距离的平方
        # 归一化特征的欧氏距离范围是 [0, 2]，比距离平方 [0, 4] 更有意义
        xx = torch.pow(f, 2).sum(1, keepdim=True).expand(m, m)
        yy = torch.pow(f, 2).sum(1, keepdim=True).expand(m, m).t()
        dist_sq = xx + yy - 2 * f @ f.t()  # (m, m) 距离的平方
        dist = torch.clamp(dist_sq, min=1e-12).sqrt()  # 欧氏距离
        
        # 创建同ID mask：只选择同ID的样本对
        target_expand = target.unsqueeze(-1)  # (m, 1)
        mask = torch.eq(target_expand, target_expand.T).float()  # (m, m)
        
        # 去除对角线（自己和自己）
        mask = mask - torch.eye(m, device=f.device)
        
        # 检查是否有同ID的样本对
        num_positive_pairs = mask.sum()
        if num_positive_pairs < 1:
            return torch.tensor(0.0, device=f.device, requires_grad=True)
        
        # 只对同ID的样本对计算平均距离
        # 这是正数，最小化它 = 让同ID特征接近 = 聚合效果
        loss = (dist * mask).sum() / num_positive_pairs
        
        return loss
    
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