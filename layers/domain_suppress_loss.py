# encoding: utf-8
"""
Domain Drift Projection: 结构性移除Agg特征中的domain-sensitive分量

核心思想：
- Expert之间的差异Δ定义了domain-sensitive directions（drift basis）
- 训练时动态计算drift basis（SVD on expert differences）+ EMA维护
- 在forward中直接投影掉Agg特征在drift方向上的分量

与loss方案的区别：
- Loss方案: 模型可以通过在其他方向放大范数来"逃避"约束，几百步就decay到0
- Projection方案: 结构性移除，模型无法逃避，梯度自然在正交补空间中优化

理论基础（验证实验）：
- Drift subspace是低秩的（仅2个方向解释98%方差）
- Drift basis完美编码domain信息（100%分类准确率）
- 移除drift方向不损害identity（mAP甚至略有提升 +0.36%）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger("reid_baseline.domain_suppress")


class DomainSuppressLoss(nn.Module):
    """
    Domain Drift Projection Module
    
    在forward中结构性移除特征的drift分量：
    f_clean = f - proj_S(f) = f - (f @ basis.T) @ basis
    
    名称保留DomainSuppressLoss以兼容已有import
    """
    
    def __init__(self, feature_dim=2048, top_k=2, momentum=0.99, warmup_iters=1000, loss_weight=0.1):
        """
        Args:
            feature_dim: 特征维度 (默认2048 for ResNet50)
            top_k: 使用drift basis的前k个主成分
            momentum: EMA更新drift basis的动量
            warmup_iters: warmup期间不做投影（等drift basis稳定）
            loss_weight: 未使用（保留参数以兼容config）
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.top_k = top_k
        self.momentum = momentum
        self.warmup_iters = warmup_iters
        
        # EMA维护的drift basis (top_k, feature_dim)
        self.register_buffer('drift_basis', torch.zeros(top_k, feature_dim))
        self.register_buffer('drift_basis_initialized', torch.tensor(False))
        self.register_buffer('iter_count', torch.tensor(0))
        
        # 用于日志
        self.last_proj_ratio = 0.0
        self.last_proj_norm = 0.0
        
    def _compute_drift_basis(self, expert_features_list):
        """
        从expert特征计算drift basis
        
        Args:
            expert_features_list: [feat_e1, feat_e2, feat_e3], each (B, feature_dim)
        
        Returns:
            drift_basis: (top_k, feature_dim) or None if computation fails
        """
        feat_e1, feat_e2, feat_e3 = expert_features_list
        
        # 计算batch内的均值差异
        mu1 = feat_e1.mean(dim=0)
        mu2 = feat_e2.mean(dim=0)
        mu3 = feat_e3.mean(dim=0)
        
        # 构建drift vectors
        drift_12 = mu1 - mu2
        drift_13 = mu1 - mu3
        drift_23 = mu2 - mu3
        
        drift_vectors = torch.stack([drift_12, drift_13, drift_23], dim=0)  # (3, feature_dim)
        
        # 检查是否有效
        total_norm = drift_vectors.norm()
        if total_norm < 1e-6:
            return None
        
        # 中心化
        drift_centered = drift_vectors - drift_vectors.mean(dim=0, keepdim=True)
        
        # SVD
        try:
            U, S, Vh = torch.linalg.svd(drift_centered, full_matrices=False)
            new_basis = Vh[:self.top_k]  # (top_k, feature_dim)
            new_basis = F.normalize(new_basis, dim=1)
            return new_basis
        except Exception as e:
            logger.debug(f"SVD failed: {e}")
            return None
    
    def update_drift_basis(self, expert_features_list):
        """
        使用当前batch的expert特征更新drift basis (EMA)
        仅在training时调用
        """
        with torch.no_grad():
            new_basis = self._compute_drift_basis(expert_features_list)
            
            if new_basis is None:
                return
            
            if not self.drift_basis_initialized:
                self.drift_basis.copy_(new_basis)
                self.drift_basis_initialized.fill_(True)
                logger.info("✅ DriftProjection: drift_basis initialized")
            else:
                updated = self.momentum * self.drift_basis + (1 - self.momentum) * new_basis
                updated = F.normalize(updated, dim=1)
                self.drift_basis.copy_(updated)
            
            self.iter_count += 1
    
    def project(self, feat):
        """
        移除特征中的drift分量
        
        f_clean = f - proj_S(f) = f - (f @ basis.T) @ basis
        
        Args:
            feat: (B, feature_dim), 需要投影的特征
        
        Returns:
            feat_clean: (B, feature_dim), 移除drift分量后的特征
        """
        # warmup期间或未初始化时不做投影
        if not self.drift_basis_initialized or self.iter_count < self.warmup_iters:
            return feat
        
        # 计算在drift basis上的投影
        # drift_basis: (top_k, feature_dim)
        # proj_coeffs: (B, top_k) = feat @ basis.T
        proj_coeffs = feat @ self.drift_basis.T
        # proj: (B, feature_dim) = coeffs @ basis
        proj = proj_coeffs @ self.drift_basis
        
        # 移除drift分量
        feat_clean = feat - proj
        
        # 日志统计（不计入计算图）
        with torch.no_grad():
            proj_norm_sq = (proj ** 2).sum(dim=1)
            feat_norm_sq = (feat ** 2).sum(dim=1) + 1e-8
            self.last_proj_ratio = (proj_norm_sq / feat_norm_sq).mean().item()
            self.last_proj_norm = torch.sqrt(proj_norm_sq).mean().item()
        
        return feat_clean
    
    def log_status(self, epoch, iteration=None):
        """打印当前状态"""
        if self.drift_basis_initialized:
            basis_norm = self.drift_basis.norm(dim=1).mean().item()
            iter_str = f", iter={iteration}" if iteration else ""
            logger.info(f"[DriftProjection] epoch={epoch}{iter_str}: "
                       f"proj_ratio={self.last_proj_ratio:.4f}, "
                       f"proj_norm={self.last_proj_norm:.4f}, "
                       f"basis_norm={basis_norm:.4f}")
