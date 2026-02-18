# encoding: utf-8
"""
Expert BN Diversity Loss (L_div)
==================================
动机：
  Oracle A2 实验证实 Expert BN 存在 collapse（跨 Expert 输出 cosine > 0.93）。
  Expert collapse → 三 Expert 对 backbone 提供冗余梯度 → backbone 无法获得来自
  多域的互补更新 → 域泛化能力下降。

方法：
  对每个迭代中 **活跃 Expert**（当前域对应的 Expert）的 BN 可学习参数
  (γ/weight 和 β/bias) 施加与其他 Expert 的 L2 距离最大化约束。
  
  L_div = -λ/K' Σ_{j≠i} ||θ_i^BN - θ_j^BN||_2

  其中 θ_i^BN = [γ_i; β_i] 为第 i 个 Expert 所有 BN 层的可学习参数拼接。
  
注意：
  - 使用 γ/β（可学习参数），**不是** running_mean/running_var（不可微）
  - frozen Expert 的参数必须 .detach()，梯度只流向活跃 Expert
  - Expert BN 命名规则：
      Expert 1: bn11, bn21, bn31, downsample.2
      Expert 2: bn12, bn22, bn32, downsample.3
      Expert 3: bn13, bn23, bn33, downsample.4
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("reid_baseline.expert_div")


class ExpertDiversityLoss:
    """
    Expert BN Diversity Loss.
    
    对活跃 Expert 的 BN 可学习参数（γ, β）施加与其他 Expert 的 L2 距离最大化。
    不继承 nn.Module（本身无可学习参数），仅持有主模型的引用。
    
    Args:
        model: Baseline 模型实例
        num_experts (int): Expert 数量（默认 3）
        loss_weight (float): λ，损失权重
    """

    def __init__(self, model, num_experts=3, loss_weight=0.01):
        self.num_experts = num_experts
        self.loss_weight = loss_weight
        # 用 list 包裹避免 nn.Module.__setattr__ 自动注册为子模块
        self._model_ref = [model]

        # 预计算每个 Expert 的 BN 层匹配规则
        # expert_id (1-based): bn suffixes list, downsample BN index
        self._bn_rules = {}
        for eid in range(1, num_experts + 1):
            self._bn_rules[eid] = {
                'suffixes': [f'bn1{eid}', f'bn2{eid}', f'bn3{eid}'],
                'downsample_idx': str(eid + 1),
            }

        logger.info(
            f"[ExpertDiversityLoss] Initialized: num_experts={num_experts}, "
            f"loss_weight={loss_weight}"
        )

    def _get_expert_bn_params(self, expert_id):
        """
        收集第 expert_id 个 Expert（1-based）所有 BN 层的 weight(γ) 和 bias(β)，
        拼接成一维向量。
        
        Returns:
            Tensor of shape [D], D = total BN params of this Expert
        """
        rule = self._bn_rules[expert_id]
        suffixes = rule['suffixes']
        ds_idx = rule['downsample_idx']

        params = []
        for name, module in self._model_ref[0].base.named_modules():
            if not isinstance(module, nn.BatchNorm2d):
                continue
            last_name = name.split('.')[-1]

            is_bottleneck_bn = last_name in suffixes
            is_downsample_bn = ('downsample' in name and last_name == ds_idx)

            if is_bottleneck_bn or is_downsample_bn:
                # weight = γ, bias = β
                params.append(module.weight.reshape(-1))
                params.append(module.bias.reshape(-1))

        if len(params) == 0:
            raise RuntimeError(
                f"[ExpertDiversityLoss] No BN params found for Expert {expert_id}! "
                f"Check BN naming convention in model."
            )

        return torch.cat(params)  # [D]

    def forward(self, active_domain_id):
        """
        计算活跃 Expert 与其他 Expert 的多样性损失。
        
        Args:
            active_domain_id (int): 当前训练域 ID（0-based），对应 Expert = active_domain_id + 1
            
        Returns:
            scalar tensor（有梯度，仅流向活跃 Expert 的 BN 参数）
        """
        active_expert_id = active_domain_id + 1  # 0-based → 1-based

        # 活跃 Expert 的 BN 参数（保留梯度）
        active_vec = self._get_expert_bn_params(active_expert_id)  # [D], requires_grad=True

        div_loss = active_vec.new_zeros(1).squeeze()
        n_pairs = 0

        for eid in range(1, self.num_experts + 1):
            if eid == active_expert_id:
                continue
            # 冻结 Expert 的参数必须 detach，避免对 frozen 参数求梯度
            other_vec = self._get_expert_bn_params(eid).detach()  # [D], no grad
            # 最大化 L2 距离 → 最小化负 L2 距离
            dist = torch.norm(active_vec - other_vec, p=2)
            div_loss = div_loss - dist  # 负号：loss 越小 → 距离越大
            n_pairs += 1

        if n_pairs > 0:
            div_loss = div_loss / n_pairs  # 归一化 pair 数量

        return self.loss_weight * div_loss

    def __call__(self, active_domain_id):
        """允许像函数一样调用（不继承 nn.Module 故手动实现）"""
        return self.forward(active_domain_id)

    @torch.no_grad()
    def compute_pairwise_cosine(self):
        """
        计算所有 Expert 对的 BN 参数余弦相似度（不含梯度，用于日志记录）。
        
        Returns:
            dict: {'e1_e2': float, 'e1_e3': float, 'e2_e3': float}
                  值越接近 1 → collapse 越严重
        """
        vecs = {}
        for eid in range(1, self.num_experts + 1):
            v = self._get_expert_bn_params(eid).detach().float()
            vecs[eid] = F.normalize(v, dim=0)

        result = {}
        for i in range(1, self.num_experts + 1):
            for j in range(i + 1, self.num_experts + 1):
                cos = torch.dot(vecs[i], vecs[j]).item()
                result[f'e{i}_e{j}'] = cos

        return result

    @torch.no_grad()
    def log_similarity(self, epoch):
        """打印当前 Expert BN 参数的跨 Expert 余弦相似度（collapse 诊断）"""
        sim = self.compute_pairwise_cosine()
        avg = sum(sim.values()) / len(sim)
        details = ' | '.join(f'{k}={v:.4f}' for k, v in sim.items())
        logger.info(
            f"[ExpertDiv] Epoch {epoch} BN cosine: avg={avg:.4f} | {details} "
            f"(1.0=collapse, 0.0=orthogonal, -1.0=max_diverse)"
        )
        return avg, sim
