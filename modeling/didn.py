# encoding: utf-8
"""
DIDN: Domain-Identity Disentangled Normalization

核心思想: IN无差别地剥离所有通道统计量(均值/方差),其中必然包含身份相关信息。
DIDN通过输入依赖的门控选择性地恢复身份相关统计量,并用对抗域损失确保被恢复的
部分不含域信息。

公式:
  x_normed = IN(x) = (x - mu) / sigma
  g = gate_net([mu, sigma]) ∈ [0,1]^{2C}     # 输入依赖的门控
  x_out = x_normed * (gamma + g_sigma * sigma) + (beta + g_mu * mu)

特例:
  g → 0: 退化为IN (仅保留可学习affine)
  g → 1: 退化为恒等+affine (无归一化效果)

对抗训练:
  x_pooled = GAP(x_out)                        # 输出特征全局池化
  domain_pred = domain_cls(GRL(x_pooled))      # GRL反转梯度
  L_adv = CE(domain_pred, domain_label)        # 推动x_out不含域信息

门控自由学习恢复身份相关统计量, 对抗损失直接作用在输出特征上,
推动整个DIDN+backbone产生域无关的表征。

与现有工作的关系:
  - IN: 无条件剥离所有统计量 (g=0)
  - BN: 用batch统计量标准化,保留域信息
  - IBN-Net: 硬切半通道 (前半IN/后半BN),无学习
  - MixStyle: 随机混合统计量 (数据增强),仅训练时
  - SNR (CVPR'20): 提取风格→编码→还原,但不区分域风格和身份风格
  - DIDN: 学习输入依赖的门控 + 对抗输出特征 → 选择性保留身份统计量, 去除域特征
"""

import math
import csv as _csv_module
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def dann_alpha_schedule(progress):
    """DANN-style progressive alpha: 0→1 as progress 0→1
    
    alpha = 2 / (1 + exp(-10 * p)) - 1
    p=0 → alpha=0, p=0.5 → alpha=0.73, p=1.0 → alpha=1.0
    """
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class GradientReversalFunction(torch.autograd.Function):
    """梯度反转层: forward不变, backward乘以-alpha"""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class DIDN(nn.Module):
    """Domain-Identity Disentangled Normalization
    
    替代BN/IN,用于ResNet的Bottleneck中。
    
    核心: 输入依赖的门控 + GRL对抗输出特征
    - 门控自由地学习恢复身份有用的统计量(mu/sigma)
    - GRL+CE域分类器作用在x_out上, 推动输出特征去域化
    
    Args:
        num_features: 通道数C
        num_domains: 域数量
        gate_hidden: 门控网络的隐藏层维度
        eps: 数值稳定性
    """
    def __init__(self, num_features, num_domains=3, gate_hidden=128, eps=1e-5,
                 eta2_dom=None, eta2_id=None):
        super().__init__()
        import numpy as np
        self.num_features = num_features
        self.eps = eps
        stat_dim = 2 * num_features

        # 门控网络: 输入统计量 → 输出 logit (不含 Sigmoid, 在 forward 里统一做)
        self.gate_net = nn.Sequential(
            nn.Linear(stat_dim, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, stat_dim),
            # 无 Sigmoid: sigmoid(gate_net(s) + channel_bias) 在 forward 里做
        )

        # per-channel 可学习 gate bias: 融入 η² 分析数据
        #   eta2 已知时: bias = logit(purity), 域强通道从负值出发(偏IN), ID强通道从正值出发(偏恢复)
        #   eta2 未知时: bias = -0.5 (sigmoid(-0.5)≈0.38, 默认偏IN)
        if eta2_dom is not None and eta2_id is not None:
            eta2_dom = np.asarray(eta2_dom, dtype=np.float32)
            eta2_id  = np.asarray(eta2_id,  dtype=np.float32)
            purity   = np.clip(eta2_id / (eta2_id + eta2_dom + 1e-8), 0.05, 0.95)
            cb       = np.log(purity / (1.0 - purity))          # logit(purity), shape (C,)
            cb_2c    = np.tile(cb, 2).astype(np.float32)        # (2C,) for g_mu and g_sigma
        else:
            cb_2c = np.full(stat_dim, -0.5, dtype=np.float32)   # 默认偏IN
        self.channel_bias = nn.Parameter(torch.from_numpy(cb_2c))

        # 域分类器
        self.grl = GradientReversal(alpha=1.0)
        self.domain_clf = nn.Sequential(
            nn.Linear(2 * num_features, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, num_domains),
        )

        # 可学习affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias   = nn.Parameter(torch.zeros(num_features))

        # gate_net 最后线性层 bias 初始化为 0 (channel_bias 已承担初始化职责)
        nn.init.constant_(self.gate_net[2].bias, 0.0)
        self._aux = None

    def set_grl_alpha(self, alpha):
        """设置GRL的梯度反转强度"""
        self.grl.alpha = alpha

    def forward(self, x):
        B, C, H, W = x.shape

        # 强制 FP32 计算: 统计量/门控/scale/shift 在 FP16 下容易溢出
        input_dtype = x.dtype
        x = x.float()

        # 逐实例统计量
        mu = x.mean(dim=[2, 3])                            # (B, C)
        var = x.var(dim=[2, 3], unbiased=False)             # (B, C)
        sigma = (var + self.eps).sqrt()                     # (B, C)

        # IN标准化
        x_normed = (x - mu.view(B, C, 1, 1)) / sigma.view(B, C, 1, 1)#In

        # 输入依赖的门控: g = sigmoid(gate_net(s) + channel_bias)
        # channel_bias 融入 η² 先验: 域强通道从负值出发(gate<0.5), ID强通道从正值出发(gate>0.5)
        s = torch.cat([mu, sigma], dim=1)                   # (B, 2C)
        g = torch.sigmoid(self.gate_net(s) + self.channel_bias)  # (B, 2C) ∈ (0,1)
        g_mu, g_sigma = g[:, :C], g[:, C:]

        # 选择性恢复: x_out = IN(x) * (gamma + g_sigma * sigma) + (beta + g_mu * mu)
        scale = self.weight.view(1, C, 1, 1) + g_sigma.view(B, C, 1, 1) * sigma.view(B, C, 1, 1)
        shift = self.bias.view(1, C, 1, 1) + g_mu.view(B, C, 1, 1) * mu.view(B, C, 1, 1)

        # 限幅: 防止 scale/shift 增长到极端值导致下游 FP16 conv 溢出
        # 标准 BN 的 gamma 通常在 [0.5, 2.0], scale=211 是病态的
        scale = scale.clamp(-50, 50)
        shift = shift.clamp(-50, 50)

        x_out = x_normed * scale + shift  # 恢复统计量了 但是统计量是经过学习的

        # 训练时: 对输出特征做对抗域分类 (在FP32下计算, 避免FP16溢出)
        if self.training:
            # 使用均值+方差拼接, 提供更丰富的统计信息给域分类器
            x_mean = x_out.mean(dim=[2, 3])                 # (B, C)
            x_var = x_out.var(dim=[2, 3])                   # (B, C)
            x_pooled = torch.cat([x_mean, x_var], dim=1)    # (B, 2C)
            domain_logits = self.domain_clf(self.grl(x_pooled))  # (B, num_domains)
            self._aux = {
                'domain_logits': domain_logits,              # GRL+CE 域分类
                'gate': g.detach(),                         # 日志用
            }
        else:
            self._aux = None

        # 恢复原始精度
        x_out = x_out.to(input_dtype)

        return x_out


class EtaGuidedChannelGate(nn.Module):
    """
    η²驱动通道注意力 (v4): SE-Net + 本地对抗域分类器
    
    设计目标: 彻底解决之前两个问题
    1. 旧方案 gate≈0.9 全地 → 换用 etaD 归一化初始化，真正压制域强通道
    2. 旧方案无域抑制信号 → 内置 GRL 域分类器，adv 梯度直接穿过 FC gate
    
    架构:
      GAP(x) → FC → sigmoid → gate   ← 输入自适应 (SE-Net style)
                     ↓
              gated_gap → GRL → domain_clf → adv loss
              (adv 梯度反传: domain_clf → GRL → FC → gate 学会去域化)
    
    初始化:
      FC bias = logit(1 - etaD_norm): 域强通道 bias 为负值 → gate 初始≈0.05 (强抑制)
                                       域弱通道 bias 为正值 → gate 初始≈0.95 (弱抑制)
      FC weight = 0: 初始 gate = sigmoid(bias), 纯由 η² 先验决定
    """
    def __init__(self, num_channels: int, eta2_dom=None, eta2_id=None,
                 num_domains: int = 3, gate_hidden: int = 64):
        super().__init__()
        import numpy as np

        # SE-Net 风格: GAP → FC → sigmoid (输入自适应通道注意力)
        self.fc = nn.Linear(num_channels, num_channels)

        if eta2_dom is not None:
            eta2_dom = np.asarray(eta2_dom, dtype=np.float32)
            # etaD_norm = etaD / max(etaD): 归一化到 [0,1], 最强域通道 norm=1
            etaD_norm = eta2_dom / (eta2_dom.max() + 1e-8)
            # gate_init = 1 - etaD_norm: 域强 → 0.05, 域弱 → 0.95
            gate_init = np.clip(1.0 - etaD_norm, 0.05, 0.95)
            bias_init = np.log(gate_init / (1.0 - gate_init)).astype(np.float32)
            self.fc.bias.data.copy_(torch.from_numpy(bias_init))
        else:
            nn.init.constant_(self.fc.bias, 2.0)   # sigmoid(2)≈0.88, 近恒等
        nn.init.zeros_(self.fc.weight)              # weight=0: 初始 gate = sigmoid(bias)

        # 本地 GRL 域分类器: adv 梯度直接穿过 fc.weight
        # forward: gated_gap → grl → domain_clf → CE loss
        # backward: CE → grl(反转) → gated_gap → (x*gate).mean → gate → fc.weight
        self.grl = GradientReversal(alpha=1.0)
        self.domain_clf = nn.Sequential(
            nn.Linear(num_channels, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, num_domains),
        )
        nn.init.normal_(self.domain_clf[0].weight, 0, 0.01)
        nn.init.zeros_(self.domain_clf[0].bias)

        self._aux = None

    def set_grl_alpha(self, alpha: float):
        self.grl.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        xf = x.float()
        gap = xf.mean(dim=[2, 3])               # (B, C) Global Average Pool
        gate = torch.sigmoid(self.fc(gap))      # (B, C) ∈ (0,1)
        out  = xf * gate.view(B, C, 1, 1)       # 通道加权

        if self.training:
            # gated_gap: 门控后的全局池化特征
            gated_gap = out.mean(dim=[2, 3])    # (B, C)
            # adv: GRL 反转梯度 → fc 学会产生使域不可分的 gate
            domain_logits = self.domain_clf(self.grl(gated_gap))
            self._aux = {
                'domain_logits': domain_logits,          # 用于 adv loss
                'gate': gate.detach().mean(0),           # 日志: 每通道均值
            }
        else:
            self._aux = None

        return out.to(x.dtype)


# 保留旧名称兼容性
EtaGuidedSpatialGate = EtaGuidedChannelGate


def load_eta2_stats_for_layer4(csv_dir: str,
                               layer: str = 'layer4',
                               num_blocks: int = 3,
                               num_channels: int = 2048):
    """
    从 norm_disc_all_block.py 的输出目录加载 layer4 各 block 的 η² 统计量。

    返回: list of dict, 长度 num_blocks
        [{'eta2_dom': np.ndarray(C,), 'eta2_id': np.ndarray(C,)}, ...]
    block 顺序对应 layer4[0], layer4[1], layer4[2]。

    示例:
        stats = load_eta2_stats_for_layer4('analysis_data/norm_disc_dch_baseline')
        # 然后传给 _make_layer_didn(eta2_stats=stats)
    """
    import numpy as np
    stats = []
    for b in range(1, num_blocks + 1):
        path = os.path.join(csv_dir, f'block_{layer}_{b}_channels.csv')
        eta2_dom = np.zeros(num_channels, dtype=np.float32)
        eta2_id  = np.zeros(num_channels, dtype=np.float32)
        if os.path.isfile(path):
            with open(path, newline='') as f:
                for row in _csv_module.DictReader(f):
                    c = int(row['ch'])
                    if c < num_channels:
                        eta2_dom[c] = float(row['etaD'])
                        eta2_id[c]  = float(row['etaI'])
        stats.append({'eta2_dom': eta2_dom, 'eta2_id': eta2_id})
    return stats


class BottleneckDIDN(nn.Module):
    """Bottleneck with DIDN replacing BN (layer4专用)"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 num_domains=3, gate_hidden=128,
                 eta2_dom=None, eta2_id=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = DIDN(planes, num_domains=num_domains, gate_hidden=gate_hidden)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = DIDN(planes, num_domains=num_domains, gate_hidden=gate_hidden)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        # bn3 (2048通道) 传入 η² 先验: per-channel bias = logit(purity)
        # 域强通道从负bias出发(偏IN), ID强通道从正bias出发(偏恢复)
        self.bn3 = DIDN(planes * 4, num_domains=num_domains, gate_hidden=gate_hidden,
                        eta2_dom=eta2_dom, eta2_id=eta2_id)
        self.downsample = downsample
        # EtaGate: SE + 本地 adv, 作用于残差输出
        self.eta_gate = EtaGuidedChannelGate(
            planes * 4, eta2_dom=eta2_dom, eta2_id=eta2_id,
            num_domains=num_domains, gate_hidden=64
        )

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))             # 标准 ReLU: 保留中间层非线性
        out = F.relu(self.bn2(self.conv2(out)))           # 标准 ReLU: 保留中间层非线性
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.eta_gate(out)   # sigmoid门控: η²驱动通道选择, 仅作用于残差输出
        return out
