# encoding: utf-8
"""
V2_DCH: Domain-Conditioned Head (DCH) for DG-ReID

**核心创意**: 推翻V1 META繁杂的多forward+多BN设计，采用**单次forward + domain-balanced混合batch + 轻量级域头**的优雅方案。

**关键区别 vs V1 META**:
  V1: 4次forward (3 expert expert + 1 agg), 多BN集合, round-robin单域batch, EMD聚合, 32h训练
  V2_DCH: 1次forward, 标准BN, domain-balanced mixed batch, MixStyle增强, ~6h训练 (5.3x加速)

**架构**:
  ResNet-50 (标准ImageNet) 
    ↓ (单次forward)
  layer1 [64×64×64] → MixStyle 
  layer2 [256×32×32] → MixStyle
  layer3 [512×16×16]
  layer4 [2048×8×8]
    ↓ GAP
  f_inv ∈ ℝ^2048 (共享特征，无任何残差/adapter)
    ├─→ Agg Head:   BNNeck_agg → Classifier_agg(全局ID)  [推理时用]
    ├─→ Expert0:    BNNeck_0 → Classifier_0(域0 ID)        [训练时辅助]
    ├─→ Expert1:    BNNeck_1 → Classifier_1(域1 ID)        [训练时辅助]
    └─→ Expert2:    BNNeck_2 → Classifier_2(域2 ID)        [训练时辅助]

**训练特点**:
  - Mixed-domain batch: 每batch包含K=3个域的样本，domain-balanced (等数量)
  - 梯度流: backbone同时接收全域梯度(agg) + 各域梯度(expert) → 自然促进域不变性
  - MixStyle: 在layer1/2后应用，训练时随机混合batch内样本的feature统计量 → 增强泛化
  - Expert梯度均衡: 每个expert loss乘以1/K因子 → 防止大域(CUHK-SYSU 11934 IDs)对小域(CUHK03 1467 IDs)的压制

**推理流程**:
  backbone(x) → GAP → BNNeck_agg → L2归一化 → 2048-d
  (expert heads与adapters全部丢弃，推理时完全是标准ResNet-50+BNNeck)

**参数对比**:
  - V1 META: 55M params, 32h train time
  - V2_DCH: 28M params (-49%), ~6h train time (5.3x faster)
  - 主要节省: 去掉base_agg backbone(-16M), 去掉IN_cal(-), 去掉EMD affine网络(-90K)

**可证伪性**:
  F1: 改用round-robin单域batch → mAP下降>3%
  F2: 移除expert头 → mAP下降1-2%  
  F3: 移除MixStyle → mAP下降2-4%
  F4: 移除domain-balanced采样 → mAP下降1-3%
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from .didn import DIDN, BottleneckDIDN, dann_alpha_schedule


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class MixStyle(nn.Module):
    """MixStyle: 训练时特征统计量混合，推理时identity (ICLR 2021)"""
    def __init__(self, p=0.5, alpha=0.3):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x):
        if not self.training or random.random() > self.p:
            return x

        B = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True)
        sig = (var + 1e-6).sqrt()
        x_normed = (x - mu) / sig

        perm = torch.randperm(B)
        mu2, sig2 = mu[perm], sig[perm]

        lmda = torch.distributions.Beta(self.alpha, self.alpha).sample(
            (B, 1, 1, 1)).to(x.device)
        mu_mix = mu * lmda + mu2 * (1 - lmda)
        sig_mix = sig * lmda + sig2 * (1 - lmda)

        return x_normed * sig_mix + mu_mix


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None, use_post_in=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.use_post_in = use_post_in
        if use_post_in:
            self.in1 = nn.InstanceNorm2d(planes, affine=True)
            self.in2 = nn.InstanceNorm2d(planes, affine=True)
            self.in3 = nn.InstanceNorm2d(planes * 4, affine=True)

    def forward(self, x):
        residual = x
        out = self.bn1(self.conv1(x))
        if self.use_post_in:
            out = self.in1(out)
        out = self.relu(out)
        out = self.bn2(self.conv2(out))
        if self.use_post_in:
            out = self.in2(out)
        out = self.relu(out)
        out = self.bn3(self.conv3(out))
        if self.use_post_in:
            out = self.in3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class BottleneckIN(nn.Module):
    """Bottleneck with pure InstanceNorm (对齐META的Bottleneck_agg_in)
    
    META论文: "We replace all the BN layers in res_conv5 with IN layers"
    完全用IN替代BN，包括downsample路径
    """
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.InstanceNorm2d(planes, affine=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm2d(planes, affine=True)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.InstanceNorm2d(planes * 4, affine=True)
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


class ResNet(nn.Module):
    """标准ResNet-50 (torchvision风格), 支持layer4 IN模式
    
    in_layer4_mode:
      - 'none': 标准BN (DCH baseline)
      - 'post': BN后追加IN (BN+IN串联, 当前DCH+IN)
      - 'replace': 纯IN替换BN (对齐META, 推荐)
      - 'didn': DIDN替换BN (Domain-Identity Disentangled Normalization)
    """
    def __init__(self, last_stride=1, layers=(3, 4, 6, 3), use_in_layer4=False, in_layer4_mode='none',
                 num_domains=3, gate_hidden=128, eta2_stats_dir=None):
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 兼容旧参数: use_in_layer4=True 等价于 in_layer4_mode='post'
        if use_in_layer4 and in_layer4_mode == 'none':
            in_layer4_mode = 'post'

        self.layer1 = self._make_layer(Bottleneck, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(Bottleneck, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(Bottleneck, 256, layers[2], stride=2)

        if in_layer4_mode == 'replace':
            self.layer4 = self._make_layer_in(BottleneckIN, 512, layers[3], stride=last_stride)
        elif in_layer4_mode == 'didn':
            # 可选: 从预分析 CSV 加载 η² 统计量初始化 EtaGuidedSpatialGate
            eta2_stats = None
            if eta2_stats_dir is not None:
                from .didn import load_eta2_stats_for_layer4
                eta2_stats = load_eta2_stats_for_layer4(eta2_stats_dir)
            self.layer4 = self._make_layer_didn(BottleneckDIDN, 512, layers[3], stride=last_stride,
                                               num_domains=num_domains, gate_hidden=gate_hidden,
                                               eta2_stats=eta2_stats)
        else:
            self.layer4 = self._make_layer(Bottleneck, 512, layers[3], stride=last_stride,
                                           use_post_in=(in_layer4_mode == 'post'))

        # MixStyle: 在layer1/2后应用
        self.mix_style1 = MixStyle(p=0.5, alpha=0.3)
        self.mix_style2 = MixStyle(p=0.5, alpha=0.3)

        # BN统计初始化
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, use_post_in=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample, use_post_in=use_post_in)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, use_post_in=use_post_in))
        return nn.Sequential(*layers)

    def _make_layer_in(self, block, planes, blocks, stride=1):
        """Make layer with pure InstanceNorm (对齐META的_make_layer_in)"""
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(planes * block.expansion, affine=True),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def _make_layer_didn(self, block, planes, blocks, stride=1, num_domains=3, gate_hidden=128,
                         eta2_stats=None):
        """Make layer with DIDN (Domain-Identity Disentangled Normalization)

        eta2_stats: list of dicts [{'eta2_dom': array(C,), 'eta2_id': array(C,)}, ...]
                    由 load_eta2_stats_for_layer4() 加载，用于初始化 EtaGuidedSpatialGate。
                    为 None 时退化为原始 DIDN（gate bias=0）。
        """
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                DIDN(planes * block.expansion, num_domains=num_domains, gate_hidden=gate_hidden),
            )
        s0 = eta2_stats[0] if eta2_stats else None
        layers = [block(self.inplanes, planes, stride, downsample,
                        num_domains=num_domains, gate_hidden=gate_hidden,
                        eta2_dom=s0['eta2_dom'] if s0 else None,
                        eta2_id=s0['eta2_id']  if s0 else None)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            si = eta2_stats[i] if eta2_stats and i < len(eta2_stats) else None
            layers.append(block(self.inplanes, planes,
                               num_domains=num_domains, gate_hidden=gate_hidden,
                               eta2_dom=si['eta2_dom'] if si else None,
                               eta2_id=si['eta2_id']  if si else None))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.mix_style1(x)      # MixStyle after layer1 (training only)
        x = self.layer2(x)
        x = self.mix_style2(x)      # MixStyle after layer2 (training only)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def load_param(self, model_path):
        """加载标准ImageNet预训练权重"""
        param_dict = torch.load(model_path, map_location='cpu')
        for k, v in param_dict.items():
            if 'fc' in k:
                continue
            if k in self.state_dict() and self.state_dict()[k].shape == v.shape:
                self.state_dict()[k].copy_(v)


class BaselineV2_DCH(nn.Module):
    """Domain-Conditioned Head (DCH): 简化的、快速的、优雅的DG-ReID方案
    
    相比V1 META的优势:
    1. 单次forward pass (vs 4次)
    2. 标准ResNet-50 (vs 多BN分支)
    3. 参数减少50% (vs 55M)
    4. 训练时间减少5.3x (vs 32h)
    5. 推理时完全标准 (vs concat 4096-d)
    
    核心机制:
    - Domain-balanced mixed batch: 所有K个域的数据在一个batch里，等数量
    - Backbone梯度：同时接收全域(agg)和各域(expert)的梯度 → 自然偏向域不变方向
    - MixStyle: 特征统计量混合 → 跨域泛化
    - 轻量级heads: 只有BNNeck+Classifier (无adapter, 无EMD, 无affine网络)
    """
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat,
                 model_name, pretrain_choice, num_domains=3,
                 domain_num_classes=None, use_in_layer4=False,
                 in_layer4_mode='none', gate_hidden=128, eta2_stats_dir=None):
        super().__init__()

        self.num_domains = num_domains
        self.num_classes = num_classes
        self.neck_feat = neck_feat
        self.domain_num_classes = domain_num_classes or [num_classes] * num_domains

        # 标准ResNet-50 + MixStyle (+ 可选layer4 IN/DIDN)
        self.backbone = ResNet(last_stride=last_stride, use_in_layer4=use_in_layer4,
                               in_layer4_mode=in_layer4_mode,
                               num_domains=num_domains, gate_hidden=gate_hidden,
                               eta2_stats_dir=eta2_stats_dir)

        if pretrain_choice == 'imagenet' and model_path:
            self.backbone.load_param(model_path)
            print('✅ Loading pretrained ResNet-50 ImageNet model')

        self.gap = nn.AdaptiveAvgPool2d(1)

        # Aggregation Head (全局ID分类，推理时使用)
        self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_agg.bias.requires_grad_(False)
        self.bottleneck_agg.apply(weights_init_kaiming)
        self.classifier_agg = nn.Linear(self.in_planes, num_classes, bias=False)
        self.classifier_agg.apply(weights_init_classifier)

        # Domain Expert Heads (K个域头，训练时辅助监督)
        self.expert_bnnecks = nn.ModuleList()
        self.expert_classifiers = nn.ModuleList()

        for d in range(num_domains):
            bn = nn.BatchNorm1d(self.in_planes)
            bn.bias.requires_grad_(False)
            bn.apply(weights_init_kaiming)
            self.expert_bnnecks.append(bn)

            clf = nn.Linear(self.in_planes, self.domain_num_classes[d], bias=False)
            clf.apply(weights_init_classifier)
            self.expert_classifiers.append(clf)

        # 兼容旧参数
        if use_in_layer4 and in_layer4_mode == 'none':
            in_layer4_mode = 'post'
        mode_tag = {'none': '', 'post': '+BN_IN_layer4', 'replace': '+IN_layer4', 'didn': '+DIDN_layer4'}[in_layer4_mode]
        print(f'[DCH{mode_tag}] 1 backbone + {num_domains} domain heads, params ~{self._count_params()/1e6:.1f}M')

    def _count_params(self):
        """计算总参数数"""
        return sum(p.numel() for p in self.parameters())

    def update_grl_alpha(self, current_iter, total_iters):
        """DANN-style GRL alpha schedule: 渐进增强对抗强度
        
        解决问题: alpha=1.0从头开始 → 域分类器永远学不到有意义的信号
        方案: alpha从0渐进到1, 让域分类器先学会区分域, 再逐步反转梯度
        覆盖: DIDN 模块 + EtaGuidedChannelGate 模块
        """
        from .didn import EtaGuidedChannelGate
        progress = min(current_iter / max(total_iters, 1), 1.0)
        alpha = dann_alpha_schedule(progress)
        for module in self.modules():
            if isinstance(module, (DIDN, EtaGuidedChannelGate)):
                module.set_grl_alpha(alpha)
        return alpha

    def forward(self, x, domain_labels=None):
        """
        Args:
            x: (B, 3, H, W)
            domain_labels: (B,) 企图标签, 训练时需要
        
        Returns:
            训练: dict with scores and features
            推理: (B, 2048) BNNeck_agg features
        """
        feat_map = self.backbone(x)
        f_inv = self.gap(feat_map).flatten(1)  # (B, 2048)

        # 收集 DIDN + EtaGuidedChannelGate 辅助输出 (训练时用于 adv loss)
        didn_outputs = []
        if self.training:
            from .didn import EtaGuidedChannelGate
            for module in self.backbone.modules():
                if isinstance(module, (DIDN, EtaGuidedChannelGate)) and module._aux is not None:
                    didn_outputs.append(module._aux)
                    module._aux = None  # 清理引用

        if self.training:
            # Aggregation: 全样本 → 全局ID分类
            f_agg_bn = self.bottleneck_agg(f_inv)
            score_agg = self.classifier_agg(f_agg_bn)

            # Expert Heads: 域内样本 → 域ID分类
            expert_outputs = []
            for d in range(self.num_domains):
                mask = (domain_labels == d)
                n_d = mask.sum().item()
                if n_d > 1:  # BN需要>=2个样本
                    f_inv_d = f_inv[mask]
                    f_d_bn = self.expert_bnnecks[d](f_inv_d)
                    score_d = self.expert_classifiers[d](f_d_bn)

                    expert_outputs.append({
                        'domain_id': d,
                        'mask': mask,
                        'score': score_d,
                        'feat_bn': f_d_bn,
                        'feat_before_bn': f_inv_d,
                    })

            return {
                'score_agg': score_agg,
                'feat_agg_bn': f_agg_bn,
                'feat_before_bn': f_inv,        # BN前特征 (triplet loss)
                'expert_outputs': expert_outputs,
                'didn_outputs': didn_outputs,    # DIDN对抗域预测 (空列表当非 DIDN 模式)
                'domain_labels': domain_labels,  # 透传域标签给损失函数
            }
        else:
            # 推理: 仅使用 agg (完全标准 ResNet-50 + BNNeck)
            f_agg_bn = self.bottleneck_agg(f_inv)
            if self.neck_feat == 'before':
                return f_inv
            return f_agg_bn

    def load_param(self, trained_path):
        """加载训练好的模型"""
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        else:
            param_dict = checkpoint

        new_param = {}
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            if 'classifier' in kk:
                continue
            new_param[kk] = v

        own_state = self.state_dict()
        for k, v in new_param.items():
            if k in own_state and own_state[k].shape == v.shape:
                own_state[k].copy_(v)
