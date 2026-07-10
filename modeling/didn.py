# encoding: utf-8
"""
DIDN: Domain-Identity Disentangled Normalization

核心思想: IN无差别地剥离所有通道统计量(均值/方差),其中必然包含身份相关信息。
DIDN通过输入依赖的门控选择性地恢复身份相关统计量,并用对抗域损失确保被恢复的
部分不含域信息。

公式:
  x_normed = IN(x) = (x - mu) / sigma
  g = gate_net([mu, sigma]) ∈ [0,1]^{2C}     # 输入依赖的门控
  x_rec = x_normed * (gamma + g_sigma * sigma) + (beta + g_mu * mu)
  a_eta = sigmoid(w_eta * x_rec + alpha * eta2_id - beta_eta * eta2_dom)
  x_out = x_rec * a_eta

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

        # 可学习 affine；独立正态初始化，不继承预训练 BN affine。
        self.weight = nn.Parameter(torch.empty(num_features))
        self.bias = nn.Parameter(torch.empty(num_features))
        self.reset_affine_parameters()

        # 可选 η² 逐点激活。当前离线统计是每个 block 的 2048 维输出通道，
        # 由 BottleneckDIDN 注入到通道数匹配的 bn3。
        self.eta_gate = None
        if eta2_dom is not None and eta2_id is not None:
            self.eta_gate = EtaGuidedSpatialGate(
                num_features, eta2_dom=eta2_dom, eta2_id=eta2_id
            )

        # 初始化gate: sigmoid(-0.5)≈0.38, 偏向IN但保留足够梯度
        nn.init.constant_(self.gate_net[2].bias, -0.5)

        # 训练时的辅助输出存储
        self._aux = None

    def reset_affine_parameters(self, std=0.02):
        """独立初始化 affine，不继承预训练 BN 参数。"""
        nn.init.normal_(self.weight, mean=1.0, std=std)
        nn.init.normal_(self.bias, mean=0.0, std=std)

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

        x_rec = x_normed * scale + shift  # DIDN 选择性恢复统计量

        # η² 与 DIDN 深度融合：对恢复后的特征图做逐通道、逐像素激活。
        # 域分类器和下游网络都使用门控后的最终 x_out。
        x_out = self.eta_gate(x_rec) if self.eta_gate is not None else x_rec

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


class EtaGuidedSpatialGate(nn.Module):
    """
    η²驱动空间门控: 对 DIDN 恢复后的特征图做 per-pixel per-channel 调制。

    每个空间位置 (h,w) 独立计算 per-channel 激活权重:
        gate(b,c,h,w) = sigmoid(w_c * x(b,c,h,w) + b_c)
        out(b,c,h,w)  = x(b,c,h,w) * gate(b,c,h,w)

    初始化先验 (来自 norm_disc_all_block.py 的预分析结果):
        b_c = alpha * eta2_id[c] - beta * eta2_dom[c]
          → ID强域弱通道(b_c > 0): gate 初始 > 0.5, 倾向保留
          → 域强ID弱通道(b_c < 0): gate 初始 < 0.5, 倾向抑制
        w_c ≈ 0: 初始 gate 近似为空间常数 sigmoid(b_c),
                 随训练逐渐学习"该点特征值大时是否激活"的空间模式

    参数量: 2C (每通道 1 个 w_c + 1 个 b_c), 极其轻量。
    """
    def __init__(self, num_channels: int,
                 eta2_dom=None, eta2_id=None,
                 alpha: float = 0.5, beta: float = 0.5):
        super().__init__()
        import numpy as np
        # Depthwise Conv1×1: groups=C → 每通道独立的 (w_c, b_c)
        self.gate = nn.Conv2d(num_channels, num_channels, kernel_size=1,
                              groups=num_channels, bias=True)
        # w_c 接近 0: 初始 gate 为空间常数 sigmoid(b_c)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.01)

        if eta2_dom is not None and eta2_id is not None:
            eta2_dom = np.asarray(eta2_dom, dtype=np.float32)
            eta2_id  = np.asarray(eta2_id,  dtype=np.float32)
            prior = alpha * eta2_id - beta * eta2_dom   # (C,)
            self.gate.bias.data.copy_(torch.from_numpy(prior))
        else:
            nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) — 支持 FP16/FP32
        gate = torch.sigmoid(self.gate(x.float()).to(x.dtype))
        return x * gate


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
        self.bn3 = DIDN(
            planes * 4, num_domains=num_domains, gate_hidden=gate_hidden,
            eta2_dom=eta2_dom, eta2_id=eta2_id
        )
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
        out = self.relu(out)
        return out
