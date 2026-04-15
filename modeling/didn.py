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
    def __init__(self, num_features, num_domains=3, gate_hidden=128, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        stat_dim = 2 * num_features

        # 门控网络: 输入统计量 → 输出每通道保留比例
        self.gate_net = nn.Sequential(
            nn.Linear(stat_dim, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, stat_dim),
            nn.Sigmoid()
        )

        # 域分类器: x_out → GAP(mean+var) → GRL → domain_logits
        # GRL反转梯度 → 推动输出特征不含域信息, 门控自由学习恢复身份统计量
        # 使用均值+方差拼接作为输入, 提供更丰富的域判别信息
        self.grl = GradientReversal(alpha=1.0)
        self.domain_clf = nn.Sequential(
            nn.Linear(2 * num_features, gate_hidden),  # 输入: mean(C) + var(C) = 2C
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, num_domains),
        )

        # 可学习affine (命名为weight/bias以兼容ImageNet预训练BN权重加载)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

        # 初始化gate: sigmoid(-0.5)≈0.38, 偏向IN但保留足够梯度
        nn.init.constant_(self.gate_net[2].bias, -0.5)

        # 训练时的辅助输出存储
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

        # 输入依赖的门控
        s = torch.cat([mu, sigma], dim=1)                   # (B, 2C)
        g = self.gate_net(s)                                # (B, 2C) ∈ [0,1]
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
        x_mean = x_out.mean(dim=[2, 3])                     # (B, C)
        x_var  = x_out.var(dim=[2, 3])                      # (B, C)

        if self.training:
            # 使用均值+方差拼接, 提供更丰富的统计信息给域分类器
            x_pooled = torch.cat([x_mean, x_var], dim=1)    # (B, 2C)
            domain_logits = self.domain_clf(self.grl(x_pooled))  # (B, num_domains)
            self._aux = {
                'domain_logits': domain_logits,              # GRL+CE 域分类
                'gate': g.detach(),                         # 日志用
            }
        else:
            self._aux = None

        # 可视化缓存: 训练/推理均保留 (供 visualize_didn.py 使用)
        self._vis = {
            'mu':         mu.detach(),           # (B, C) 输入均值
            'sigma':      sigma.detach(),        # (B, C) 输入标准差
            'g_mu':       g_mu.detach(),         # (B, C) 均值门控
            'g_sigma':    g_sigma.detach(),      # (B, C) 方差门控
            'scale':      scale.detach(),        # (B, C, 1, 1) 最终 scale
            'shift':      shift.detach(),        # (B, C, 1, 1) 最终 shift
            'x_in':       x.detach(),            # (B, C, H, W) DIDN输入
            'x_normed':   x_normed.detach(),     # (B, C, H, W) IN后
            'x_out':      x_out.detach(),        # (B, C, H, W) DIDN输出
            'x_mean_out': x_mean.detach(),       # (B, C) 输出均值
            'x_var_out':  x_var.detach(),        # (B, C) 输出方差
        }

        # 恢复原始精度
        x_out = x_out.to(input_dtype)

        return x_out


class BottleneckDIDN(nn.Module):
    """Bottleneck with DIDN replacing BN (layer4专用)"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 num_domains=3, gate_hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = DIDN(planes, num_domains=num_domains, gate_hidden=gate_hidden)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = DIDN(planes, num_domains=num_domains, gate_hidden=gate_hidden)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = DIDN(planes * 4, num_domains=num_domains, gate_hidden=gate_hidden)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)
