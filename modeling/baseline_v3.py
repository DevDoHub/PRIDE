# encoding: utf-8
"""
V3: Domain-Routed BN + MixStyle + Domain-Conditioned Heads

核心创新：在单次forward中通过DomainRoutedBN实现DSBN（域特定BatchNorm），
结合MixStyle跨域统计增强和轻量级domain head，达到与V1 META（4×forward）
同等的域归一化能力，训练速度提升5×。

关键区别 vs V1 META:
  V1: 4×forward (3 expert + 1 agg), 每层4套BN通过不同forward路由,
      round-robin单域batch, EMD聚合, base_agg额外backbone, 55M params, 32h
  V3: 1×forward, 每层K套BN通过域标签路由(DomainRoutedBN),
      domain-balanced mixed batch, MixStyle增强, 无额外backbone, ~25M params, ~6h

关键区别 vs V2_DCH:
  V2_DCH: 标准单套BN → backbone无法精确归一化各域 → mAP仅33%@epoch10
  V3: DomainRoutedBN → 每个域用精确的BN统计量 → 预期mAP≥65%

架构:
  ResNet-50 with DomainRoutedBN (共享conv, K=3套BN per位置)
    ↓ (单次forward, 域路由)
  layer1 → MixStyle
  layer2 → MixStyle
  layer3
  layer4
    ↓ GAP
  f ∈ ℝ^2048
    ├→ Agg:  BNNeck_agg → Clf_agg(全局ID)    [推理用]
    ├→ Exp0: BNNeck_0 → Clf_0(域0 ID)         [训练辅助]
    ├→ Exp1: BNNeck_1 → Clf_1(域1 ID)         [训练辅助]
    └→ Exp2: BNNeck_2 → Clf_2(域2 ID)         [训练辅助]

推理:
  backbone(x) → GAP → BNNeck_agg → L2归一化 → 2048-d
  DomainRoutedBN推理时使用K个域BN参数的平均 (域无关)

参数: ~25M (比V1少55%, 比V2_DCH少10%)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random


# ============================================================
# 工具函数
# ============================================================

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


# ============================================================
# DomainRoutedBN: 核心模块
# ============================================================

class DomainRoutedBN2d(nn.Module):
    """域路由BatchNorm2d
    
    训练时: 根据domain_labels将不同域的样本路由到对应的BN子模块
    推理时: 使用所有域BN参数的平均值（域无关归一化）
    
    这在单次forward中实现了等效于V1 META多次forward的DSBN效果。
    """
    def __init__(self, num_features, num_domains=3, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.num_domains = num_domains
        self.eps = eps
        self.momentum = momentum
        
        # K个独立的BN子模块，每个有自己的running_mean/var和gamma/beta
        self.bns = nn.ModuleList([
            nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
            for _ in range(num_domains)
        ])
    
    def forward(self, x, domain_labels=None):
        if self.training:
            if domain_labels is None:
                # 回退：无域标签时用第一个BN（不应该发生）
                return self.bns[0](x)
            
            # 按域路由到不同BN
            out = torch.zeros_like(x)
            for d in range(self.num_domains):
                mask = (domain_labels == d)
                if mask.sum() > 1:  # BN需要>=2样本
                    out[mask] = self.bns[d](x[mask])
                elif mask.sum() == 1:
                    # 只有1个样本时BN不稳定，用eval模式
                    self.bns[d].eval()
                    out[mask] = self.bns[d](x[mask])
                    self.bns[d].train()
            return out
        else:
            # 推理时：使用所有域BN参数的平均
            avg_mean = sum(bn.running_mean for bn in self.bns) / self.num_domains
            avg_var = sum(bn.running_var for bn in self.bns) / self.num_domains
            avg_weight = sum(bn.weight for bn in self.bns) / self.num_domains
            avg_bias = sum(bn.bias for bn in self.bns) / self.num_domains
            return F.batch_norm(x, avg_mean, avg_var, avg_weight, avg_bias,
                                False, 0, self.eps)


# ============================================================
# MixStyle
# ============================================================

class MixStyle(nn.Module):
    """MixStyle (ICLR 2021): 训练时特征统计量随机混合，推理时identity"""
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


# ============================================================
# DomainRouted ResNet-50 Bottleneck
# ============================================================

class BottleneckDR(nn.Module):
    """Bottleneck with DomainRoutedBN (替代标准BN2d)"""
    expansion = 4
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, num_domains=3):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = DomainRoutedBN2d(planes, num_domains)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = DomainRoutedBN2d(planes, num_domains)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = DomainRoutedBN2d(planes * 4, num_domains)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample  # 如果有downsample，也包含DomainRoutedBN
    
    def forward(self, x, domain_labels=None):
        residual = x
        out = self.relu(self.bn1(self.conv1(x), domain_labels))
        out = self.relu(self.bn2(self.conv2(out), domain_labels))
        out = self.bn3(self.conv3(out), domain_labels)
        if self.downsample is not None:
            residual = self.downsample(x, domain_labels)
        out += residual
        return self.relu(out)


class DownsampleDR(nn.Module):
    """Downsample module with DomainRoutedBN"""
    def __init__(self, inplanes, outplanes, stride, num_domains=3):
        super().__init__()
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=stride, bias=False)
        self.bn = DomainRoutedBN2d(outplanes, num_domains)
    
    def forward(self, x, domain_labels=None):
        return self.bn(self.conv(x), domain_labels)


# ============================================================
# DomainRouted ResNet-50
# ============================================================

class ResNetDR(nn.Module):
    """ResNet-50 with DomainRoutedBN at every BN position
    
    所有conv权重共享，每个BN层有K个域特定子模块。
    训练时根据domain_labels路由，推理时使用平均BN参数。
    """
    def __init__(self, last_stride=1, num_domains=3):
        super().__init__()
        self.inplanes = 64
        self.num_domains = num_domains
        
        # Stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = DomainRoutedBN2d(64, num_domains)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=last_stride)
        
        # MixStyle after layer1 and layer2
        self.mix_style1 = MixStyle(p=0.5, alpha=0.3)
        self.mix_style2 = MixStyle(p=0.5, alpha=0.3)
        
        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = DownsampleDR(self.inplanes, planes * 4, stride, self.num_domains)
        
        layers = nn.ModuleList()
        layers.append(BottleneckDR(self.inplanes, planes, stride, downsample, self.num_domains))
        self.inplanes = planes * 4
        for _ in range(1, blocks):
            layers.append(BottleneckDR(self.inplanes, planes, num_domains=self.num_domains))
        return layers  # 返回ModuleList而非Sequential，因为forward需要传domain_labels
    
    def forward(self, x, domain_labels=None):
        x = self.conv1(x)
        x = self.bn1(x, domain_labels)
        x = self.relu(x)
        x = self.maxpool(x)
        
        for block in self.layer1:
            x = block(x, domain_labels)
        if self.training:
            x = self.mix_style1(x)
        
        for block in self.layer2:
            x = block(x, domain_labels)
        if self.training:
            x = self.mix_style2(x)
        
        for block in self.layer3:
            x = block(x, domain_labels)
        
        for block in self.layer4:
            x = block(x, domain_labels)
        
        return x
    
    def load_param(self, model_path):
        """加载标准ImageNet预训练权重到DomainRoutedBN结构
        
        ImageNet权重只有1套BN参数，我们将其复制到K个域BN子模块中。
        """
        param_dict = torch.load(model_path, map_location='cpu')
        
        own_state = self.state_dict()
        loaded = 0
        skipped = 0
        
        for name, param in param_dict.items():
            if 'fc' in name:
                skipped += 1
                continue
            
            # 处理BN参数映射：ImageNet的 "bn1.weight" → 我们的 "bn1.bns.0.weight" ... "bn1.bns.K-1.weight"
            # 同样处理 layer内的 bn
            matched = False
            for own_name, own_param in own_state.items():
                # 直接匹配（conv等非BN参数）
                if own_name == name and own_param.shape == param.shape:
                    own_param.copy_(param)
                    loaded += 1
                    matched = True
                    break
            
            if not matched:
                # 尝试BN映射：原始的 "xxx.bn1.weight" → "xxx.bn1.bns.{d}.weight"
                # 也处理downsample里的BN
                for d in range(self.num_domains):
                    # 替换 ".bnX." → ".bnX.bns.{d}." (Bottleneck内的bn1/bn2/bn3)
                    # 也直接匹配 stem 的 "bn1." → "bn1.bns.{d}."
                    mapped_name = None
                    
                    # 通用策略：在state_dict中查找对应的domain-routed版本
                    # 例如 "layer1.0.bn1.weight" → "layer1.0.bn1.bns.{d}.weight"
                    # 例如 "bn1.weight" → "bn1.bns.{d}.weight"
                    # 例如 "layer1.0.downsample.1.weight" → "layer1.0.downsample.bn.bns.{d}.weight"
                    
                    # 情况1：直接在BN名后插入 .bns.{d}
                    parts = name.split('.')
                    for i, part in enumerate(parts):
                        if part.startswith('bn') and part[2:].isdigit():
                            # e.g., "layer1.0.bn1.weight" → "layer1.0.bn1.bns.{d}.weight"
                            new_parts = parts[:i+1] + ['bns', str(d)] + parts[i+1:]
                            mapped_name = '.'.join(new_parts)
                            break
                    
                    # 情况2：downsample — 标准ResNet的downsample是Sequential:
                    # downsample.0 = Conv2d, downsample.1 = BatchNorm2d 
                    # 我们的是DownsampleDR: .conv = Conv2d, .bn = DomainRoutedBN2d
                    if mapped_name is None and 'downsample' in name:
                        if '.downsample.1.' in name:
                            # "layer1.0.downsample.1.weight" → "layer1.0.downsample.bn.bns.{d}.weight"
                            mapped_name = name.replace('.downsample.1.', f'.downsample.bn.bns.{d}.')
                        elif '.downsample.0.' in name:
                            # conv部分：已经被直接匹配处理了，但如果没有就映射
                            mapped_name = name.replace('.downsample.0.', '.downsample.conv.')
                    
                    if mapped_name and mapped_name in own_state:
                        if own_state[mapped_name].shape == param.shape:
                            own_state[mapped_name].copy_(param)
                            if d == 0:
                                loaded += 1
        
        # 处理downsample conv的直接映射（非BN部分）
        for name, param in param_dict.items():
            if 'downsample.0.' in name and 'fc' not in name:
                mapped = name.replace('.downsample.0.', '.downsample.conv.')
                if mapped in own_state and own_state[mapped].shape == param.shape:
                    own_state[mapped].copy_(param)
        
        print(f'[ResNetDR] Loaded {loaded} params from ImageNet pretrained (skipped {skipped} fc params)')
        print(f'[ResNetDR] Each BN param copied to {self.num_domains} domain-specific BN sub-modules')


# ============================================================
# V3 主模型
# ============================================================

class BaselineV3(nn.Module):
    """V3: DomainRoutedBN + MixStyle + Domain-Conditioned Heads
    
    训练: 1次forward, 域路由BN, 混合域batch
    推理: backbone(平均BN) → GAP → BNNeck_agg → 2048-d
    """
    in_planes = 2048
    
    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat,
                 model_name, pretrain_choice, num_domains=3,
                 domain_num_classes=None):
        super().__init__()
        
        self.num_domains = num_domains
        self.num_classes = num_classes
        self.neck_feat = neck_feat
        self.domain_num_classes = domain_num_classes or [num_classes] * num_domains
        
        # DomainRouted ResNet-50 backbone
        self.backbone = ResNetDR(last_stride=last_stride, num_domains=num_domains)
        
        if pretrain_choice == 'imagenet' and model_path:
            self.backbone.load_param(model_path)
            print('✅ Loading pretrained ResNet-50 into DomainRoutedBN backbone')
        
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
        
        total_params = sum(p.numel() for p in self.parameters())
        bn_params = sum(p.numel() for m in self.modules() if isinstance(m, nn.BatchNorm2d) for p in m.parameters())
        print(f'[V3] Total params: {total_params/1e6:.1f}M (BN params: {bn_params/1e3:.1f}K)')
        print(f'[V3] {num_domains} domain-routed BN sets + MixStyle + {num_domains} expert heads')
    
    def forward(self, x, domain_labels=None):
        # 单次forward，domain_labels控制BN路由
        feat_map = self.backbone(x, domain_labels)
        f = self.gap(feat_map).flatten(1)  # (B, 2048)
        
        if self.training:
            # Aggregation
            f_agg_bn = self.bottleneck_agg(f)
            score_agg = self.classifier_agg(f_agg_bn)
            
            # Expert Heads
            expert_outputs = []
            for d in range(self.num_domains):
                mask = (domain_labels == d)
                n_d = mask.sum().item()
                if n_d > 1:
                    f_d = f[mask]
                    f_d_bn = self.expert_bnnecks[d](f_d)
                    score_d = self.expert_classifiers[d](f_d_bn)
                    expert_outputs.append({
                        'domain_id': d,
                        'mask': mask,
                        'score': score_d,
                        'feat_bn': f_d_bn,
                        'feat_before_bn': f_d,
                    })
            
            return {
                'score_agg': score_agg,
                'feat_agg_bn': f_agg_bn,
                'feat_before_bn': f,
                'expert_outputs': expert_outputs,
            }
        else:
            # 推理：DomainRoutedBN自动用平均参数
            f_agg_bn = self.bottleneck_agg(f)
            return f_agg_bn