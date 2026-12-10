# encoding: utf-8
"""
BaselineMetaDIDN: Multi-Expert Domain-Invariant Framework (META + Global-DIDN)

深度融合 META 多专家架构与我们框架 (MixStyle + DIDN 门控选择性恢复 + GRL 域对抗 + 双视图强增强 JS 一致性)，
并针对混合域超大批次 (DomainBalancedMixedPKSampler, 3 域严格 1:1:1 均分) 做了数值稳定性与显存优化：

1. 多专家共享卷积 + 域专属 BN 主干 (self.base, ResNet-50):
   - ids = 1, 2, 3: 3 个源域专家各自的专属 BN 通道 (bn*1, bn*2, bn*3)，仅在纯本域子批次上以 train 模式并行更新，
     不加 MixStyle 以保证域专属 BN 分布与 53 层 IN_cal 统计量 100% 纯净。
   - 所有 IN_cal 实例统计量强制在 FP32 下计算 (避免 Conv 后未归一化激活值在 AMP FP16 下求方差溢出为 Inf/NaN)。
   - 53 层按通道均方根 (RMS) Wasserstein/EMD 距离: 既消除 C=64 与 C=2048 的维度量级偏差，又完整保留跨专家绝对距离远近，
     送入 affine_experts 动态预测跨专家融合权重 (训练做 Mimic F_final 距离保持学习，推理融合 3 专家输出 feat_final)。

2. 全局聚合分支升级为 Global-DIDN (ids=4 + self.base_agg):
   - conv1 ~ layer2: 共享 base 卷积 + 独立全局 BN (bn*4)，并在 layer1、layer2 后施加跨 3 域 MixStyle(p=0.5, alpha=0.3)
     (不触碰专家分支的 IN_cal 缓存)。
   - layer3: Global-BN (Bottleneck_agg_bn)
   - layer4: BottleneckDIDN + DIDN downsample (输入依赖门控选择性恢复身份统计量 + 渐进式 DANN GRL 对抗去域)。

3. 推理输出:
   - 分别提取多专家动态融合特征 feat_final (2048-d) 与 Global-DIDN 特征 feat_agg (2048-d)，
     各自 L2 归一化消除范数尺度差异后拼接为 4096-d 联合表征。
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.resnet import ResNet as MetaResNet, Bottleneck as MetaBottleneck, Bottleneck_agg_bn, IN_cal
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


class FP32_IN_cal(IN_cal):
    """FP32 安全的 IN_cal 子类 (100% 支持 Ignite ModelCheckpoint torch.save 序列化)。"""
    def forward(self, x):
        N, C, H, W = x.size()
        with torch.no_grad():
            xf = x.detach().float().view(N, C, -1)
            self.mean_in = xf.mean(-1)
            self.var_in = xf.var(-1, unbiased=False)
        return x


class MixStyle(nn.Module):
    """MixStyle (ICLR 2021): 仅用于 Global-DIDN 浅层分支，在 3 域混合批次上做跨域风格统计量混合。"""
    def __init__(self, p=0.5, alpha=0.3):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x):
        if not self.training or random.random() > self.p:
            return x
        B = x.size(0)
        if B < 2:
            return x
        # 与 baseline_v2_dch.py MixStyle 保持一致 (layer1/2 BN+ReLU 后激活值范围约 [0, 6]，原生精度安全且省 ~8GiB 显存)
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True, unbiased=False)
        sig = (var + 1e-6).sqrt()
        x_normed = (x - mu) / sig

        perm = torch.randperm(B, device=x.device)
        mu2, sig2 = mu[perm], sig[perm]

        lmda = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1, 1)).to(
            device=x.device, dtype=x.dtype
        )
        mu_mix = mu * lmda + mu2 * (1.0 - lmda)
        sig_mix = sig * lmda + sig2 * (1.0 - lmda)
        return x_normed * sig_mix + mu_mix


class ResNetAggDIDN(nn.Module):
    """Global Aggregation Deep Branch (layer3 Global-BN + layer4 Global-DIDN)."""
    def __init__(self, last_stride=1, layers=(3, 4, 6, 3), num_domains=3, gate_hidden=128):
        super().__init__()
        self.inplanes = 512
        self.num_domains = num_domains
        self.gate_hidden = gate_hidden

        self.layer3 = self._make_layer_bn(Bottleneck_agg_bn, 256, layers[2], stride=2)
        self.layer4 = self._make_layer_didn(512, layers[3], stride=last_stride)

    def _make_layer_bn(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.ModuleList(layers)

    def _make_layer_didn(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * BottleneckDIDN.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * BottleneckDIDN.expansion,
                          kernel_size=1, stride=stride, bias=False),
                DIDN(planes * BottleneckDIDN.expansion,
                     num_domains=self.num_domains, gate_hidden=self.gate_hidden),
            )
        layers = [BottleneckDIDN(self.inplanes, planes, stride, downsample,
                                 num_domains=self.num_domains, gate_hidden=self.gate_hidden)]
        self.inplanes = planes * BottleneckDIDN.expansion
        for _ in range(1, blocks):
            layers.append(BottleneckDIDN(self.inplanes, planes,
                                         num_domains=self.num_domains, gate_hidden=self.gate_hidden))
        return nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layer3:
            x = layer(x)
        for layer in self.layer4:
            x = layer(x)
        return x

    def load_param(self, model_path):
        param_dict = torch.load(model_path, map_location='cpu')
        if isinstance(param_dict, dict) and 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']

        own_state = self.state_dict()
        loaded = 0
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            if kk in own_state and own_state[kk].shape == v.shape:
                own_state[kk].copy_(v)
                loaded += 1
        print(f'[ResNetAggDIDN] Loaded {loaded}/{len(own_state)} params from ImageNet pretrain ({model_path})')


class BaselineMetaDIDN(nn.Module):
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat,
                 model_name, pretrain_choice, num_domains=3, domain_num_classes=None,
                 gate_hidden=128, emd_hidden=256):
        super().__init__()
        assert model_name == 'resnet50', f'BaselineMetaDIDN currently supports resnet50, got {model_name}'
        assert num_domains == 3, f'MetaResNet backbone has 3 expert BN slots + 1 agg slot, got num_domains={num_domains}'

        self.num_classes = num_classes
        self.num_domains = num_domains
        self.num_experts = num_domains
        self.neck = neck
        self.neck_feat = neck_feat
        self.domain_num_classes = (
            list(domain_num_classes) if domain_num_classes is not None
            else [num_classes] * num_domains
        )

        # 1. 多专家主干 + Global-DIDN 深层主干
        self.base = MetaResNet(last_stride=last_stride, block=MetaBottleneck, layers=[3, 4, 6, 3])
        self.base_agg = ResNetAggDIDN(last_stride=last_stride, layers=[3, 4, 6, 3],
                                      num_domains=num_domains, gate_hidden=gate_hidden)

        if pretrain_choice == 'imagenet' and model_path:
            self.base.load_param(model_path)
            print(f'[BaselineMetaDIDN] Loaded ImageNet pretrain for multi-expert base ({model_path})')
            self.base_agg.load_param(model_path)

        # 显存与数值稳定性加固:
        # (a) 启用 base 内 ReLU inplace=True (与 torchvision / BaselineV2_DCH 对齐，省去 48 份空间特征图暂存)
        # (b) 将所有 IN_cal 升级为 FP32 方差计算，防止 AMP FP16 下卷积未归一化值平方溢出
        for m in self.base.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = True
            elif isinstance(m, IN_cal):
                m.__class__ = FP32_IN_cal

        # 2. Global 分支浅层跨域风格混合 (与 75.8% v2_didn 对齐，仅作用于 ids=4 全局路径)
        self.mix_style1 = MixStyle(p=0.5, alpha=0.3)
        self.mix_style2 = MixStyle(p=0.5, alpha=0.3)

        # 3. 静态构建 53 层 (IN_cal, expert_bns) 引用表，并冻结 base.layer3/4 中永不使用的第 4 套冗余 BN
        self._emd_layer_pairs = []
        self._expert_bn_modules = {1: [], 2: [], 3: [], 4: []}
        self._unused_bn4_params = set()
        self._build_bn_and_emd_index()

        self.num_emd_layers = len(self._emd_layer_pairs)
        assert self.num_emd_layers == 53, f'Expected 53 EMD layers in ResNet-50, got {self.num_emd_layers}'

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.feature_dropout = nn.Dropout(p=0.2)

        # 4. Global-DIDN Aggregation Head
        self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_agg.bias.requires_grad_(False)
        self.bottleneck_agg.apply(weights_init_kaiming)

        self.classifier_agg = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier_agg.apply(weights_init_classifier)

        # 5. Domain-Specific Expert Heads (3 domains)
        self.expert_bnnecks = nn.ModuleList()
        self.expert_classifiers = nn.ModuleList()
        for d in range(self.num_domains):
            bn = nn.BatchNorm1d(self.in_planes)
            bn.bias.requires_grad_(False)
            bn.apply(weights_init_kaiming)
            self.expert_bnnecks.append(bn)

            clf = nn.Linear(self.in_planes, self.domain_num_classes[d], bias=False)
            clf.apply(weights_init_classifier)
            self.expert_classifiers.append(clf)

        # 6. Adaptive EMD Weight Prediction Networks (保留跨专家绝对距离尺度，不用 LayerNorm 抹除均值!)
        self.affine_experts = nn.ModuleList()
        for _ in range(self.num_experts):
            net = nn.Sequential(
                nn.Linear(self.num_emd_layers, emd_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(emd_hidden, 1),
            )
            nn.init.kaiming_normal_(net[0].weight, a=0, mode='fan_out')
            nn.init.constant_(net[0].bias, 0.0)
            nn.init.normal_(net[2].weight, std=0.01)
            nn.init.constant_(net[2].bias, 0.0)
            self.affine_experts.append(net)

        print(
            f'[BaselineMetaDIDN] {self.num_experts} Domain-BN Experts + {self.num_emd_layers}-layer RMS-EMD F_final '
            f'+ MixStyle + Global-DIDN layer4 | Trainable params: {self._count_trainable_params()/1e6:.2f}M'
        )

    def _count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _mark_unused_bn(self, bn_mod):
        bn_mod.eval()
        for p in bn_mod.parameters():
            p.requires_grad_(False)
            self._unused_bn4_params.add(id(p))

    def _build_bn_and_emd_index(self):
        self._emd_layer_pairs.append((
            self.base.in1,
            {1: self.base.bn11, 2: self.base.bn12, 3: self.base.bn13}
        ))
        self._expert_bn_modules[1].append(self.base.bn11)
        self._expert_bn_modules[2].append(self.base.bn12)
        self._expert_bn_modules[3].append(self.base.bn13)
        self._expert_bn_modules[4].append(self.base.bn14)

        for layer_idx, layer_list in enumerate(
            [self.base.layer1, self.base.layer2, self.base.layer3, self.base.layer4], start=1
        ):
            for block in layer_list:
                for pos in (1, 2, 3):
                    in_mod = getattr(block, f'in{pos}')
                    bns = {
                        1: getattr(block, f'bn{pos}1'),
                        2: getattr(block, f'bn{pos}2'),
                        3: getattr(block, f'bn{pos}3'),
                    }
                    bn4 = getattr(block, f'bn{pos}4')
                    for e_id, bn_mod in bns.items():
                        assert in_mod.num_features == bn_mod.num_features
                        self._expert_bn_modules[e_id].append(bn_mod)
                    if layer_idx <= 2:
                        self._expert_bn_modules[4].append(bn4)
                    else:
                        self._mark_unused_bn(bn4)
                    self._emd_layer_pairs.append((in_mod, bns))

                if block.downsample is not None:
                    in_ds = block.downsample[1]
                    assert isinstance(in_ds, IN_cal)
                    bns_ds = {
                        1: block.downsample[2],
                        2: block.downsample[3],
                        3: block.downsample[4],
                    }
                    for e_id, bn_mod in bns_ds.items():
                        assert in_ds.num_features == bn_mod.num_features
                        self._expert_bn_modules[e_id].append(bn_mod)
                    if layer_idx <= 2:
                        self._expert_bn_modules[4].append(block.downsample[5])
                    else:
                        self._mark_unused_bn(block.downsample[5])
                    self._emd_layer_pairs.append((in_ds, bns_ds))

    def keep_unused_bn_frozen(self):
        """供 trainer unfreeze_backbone 后调用，确保 layer3/4 中未使用的 bn*4 永不恢复 requires_grad。"""
        for layer_list in (self.base.layer3, self.base.layer4):
            for block in layer_list:
                for pos in (1, 2, 3):
                    self._mark_unused_bn(getattr(block, f'bn{pos}4'))
                if block.downsample is not None:
                    self._mark_unused_bn(block.downsample[5])

    def _set_branch_bn_train_mode(self, branch_id, is_train_mode):
        for bn in self._expert_bn_modules[branch_id]:
            bn.train(is_train_mode)

    def _is_backbone_frozen(self):
        return not self.base.conv1.weight.requires_grad

    def _forward_global_shallow(self, x):
        """Global-DIDN 浅层路径 (conv1 ~ layer2, 使用 bn*4):
        1) 跳过 IN_cal 以节省计算且不污染专家统计量
        2) 在 layer1、layer2 后执行跨 3 域 MixStyle (仅训练态生效，推理态自动恒等)
        """
        x = self.base.conv1(x)
        x = self.base.bn14(x)
        x = self.base.relu(x)
        x = self.base.maxpool(x)

        for block in self.base.layer1:
            residual = x
            out = block.relu(block.bn14(block.conv1(x)))
            out = block.relu(block.bn24(block.conv2(out)))
            out = block.bn34(block.conv3(out))
            if block.downsample is not None:
                residual = block.downsample[5](block.downsample[0](x))
            out = block.relu(out + residual)
            x = out
        x = self.mix_style1(x)

        for block in self.base.layer2:
            residual = x
            out = block.relu(block.bn14(block.conv1(x)))
            out = block.relu(block.bn24(block.conv2(out)))
            out = block.bn34(block.conv3(out))
            if block.downsample is not None:
                residual = block.downsample[5](block.downsample[0](x))
            out = block.relu(out + residual)
            x = out
        x = self.mix_style2(x)
        return x

    def _compute_current_emd(self, expert_id):
        """计算逐通道均方根 (RMS) 53 层 Wasserstein/EMD 距离:
        W_l = sqrt( mean_c[ (mu_bn - mu_in)^2 + (sigma_bn - sigma_in)^2 ] + eps )
        既消除不同层通道数 (64..2048) 的维度偏差，又完整保留跨专家绝对距离远近!
        返回: (N_sub, 53) float32 Tensor
        """
        eps = 1e-6
        emd_cols = []
        for in_mod, bns in self._emd_layer_pairs:
            bn_mod = bns[expert_id]
            u_bn = bn_mod.running_mean.detach().float().unsqueeze(0)
            v_bn = bn_mod.running_var.detach().float().clamp(min=0.0).unsqueeze(0)

            u_in = in_mod.mean_in.detach().float()
            v_in = in_mod.var_in.detach().float().clamp(min=0.0)

            diff_mean_sq = (u_bn - u_in).pow(2).mean(dim=-1)
            diff_std_sq = ((v_bn + eps).sqrt() - (v_in + eps).sqrt()).pow(2).mean(dim=-1)
            w_dist = (diff_mean_sq + diff_std_sq + eps).sqrt().unsqueeze(-1)
            emd_cols.append(w_dist)

        return torch.cat(emd_cols, dim=-1)

    def update_grl_alpha(self, current_iter, total_iters):
        progress = min(current_iter / max(total_iters, 1), 1.0)
        alpha = dann_alpha_schedule(progress)
        for module in self.base_agg.modules():
            if isinstance(module, DIDN):
                module.set_grl_alpha(alpha)
        return alpha

    def forward(self, x, domain_labels=None, is_train=None):
        training_mode = self.training if is_train is None else (self.training and bool(is_train))

        if training_mode:
            assert domain_labels is not None, 'domain_labels is required during BaselineMetaDIDN training'
            N = x.size(0)
            backbone_frozen = self._is_backbone_frozen()

            expert_outputs = []
            feat_final_before_bn = torch.zeros(N, self.in_planes, device=x.device, dtype=torch.float32)

            # ============ 1. 3 个域专家并行纯本域训练 + 跨专家 RMS-EMD 动态聚合 (F_final) ============
            for d in range(self.num_domains):
                mask = (domain_labels == d)
                n_d = int(mask.sum().item())
                if n_d <= 1:
                    continue

                x_d = x[mask]
                own_expert_id = d + 1

                # (a) 本域专家在纯本域子批次上训练前向
                self._set_branch_bn_train_mode(own_expert_id, not backbone_frozen)
                fmap_own = self.base(x_d, ids=own_expert_id)
                feat_d_before_bn = self.gap(fmap_own).flatten(1)
                feat_d_bn = self.expert_bnnecks[d](feat_d_before_bn)
                score_d = self.expert_classifiers[d](self.feature_dropout(feat_d_bn))

                expert_outputs.append({
                    'domain_id': d,
                    'mask': mask,
                    'score': score_d,
                    'feat_bn': feat_d_bn,
                    'feat_before_bn': feat_d_before_bn,
                })

                # (b) 其余 K-1 个异域专家在 eval + no_grad 下提取跨专家特征与 53 层 RMS-EMD 距离
                other_feats = []
                other_logits = []
                for other_d in range(self.num_domains):
                    if other_d == d:
                        continue
                    other_e_id = other_d + 1
                    self._set_branch_bn_train_mode(other_e_id, False)
                    with torch.no_grad():
                        fmap_other = self.base(x_d, ids=other_e_id)
                        pooled_other = self.gap(fmap_other).flatten(1).float()
                        emd_other = self._compute_current_emd(other_e_id)
                    if not backbone_frozen:
                        self._set_branch_bn_train_mode(other_e_id, True)

                    with torch.cuda.amp.autocast(enabled=False):
                        logit_other = self.affine_experts[other_d](emd_other.float())
                    other_feats.append(pooled_other)
                    other_logits.append(logit_other)

                aff = F.softmax(torch.cat(other_logits, dim=-1), dim=-1)
                feat_final_d = torch.zeros_like(other_feats[0])
                for j, f_other in enumerate(other_feats):
                    feat_final_d = feat_final_d + aff[:, j:j + 1] * f_other

                feat_final_before_bn[mask] = feat_final_d

            # ============ 2. Global-DIDN 全局聚合分支 (MixStyle + Global-BN layer3 + Global-DIDN layer4) ============
            self._set_branch_bn_train_mode(4, not backbone_frozen)
            x_mid = self._forward_global_shallow(x)
            fmap_agg = self.base_agg(x_mid)

            didn_outputs = []
            for module in self.base_agg.modules():
                if isinstance(module, DIDN) and module._aux is not None:
                    didn_outputs.append(module._aux)
                    module._aux = None

            feat_agg_before_bn = self.gap(fmap_agg).flatten(1)
            feat_agg_bn = self.bottleneck_agg(feat_agg_before_bn)
            score_agg = self.classifier_agg(feat_agg_bn)

            return {
                'score_agg': score_agg,
                'feat_agg_bn': feat_agg_bn,
                'feat_before_bn': feat_agg_before_bn,
                'feat_final_before_bn': feat_final_before_bn,
                'expert_outputs': expert_outputs,
                'didn_outputs': didn_outputs,
                'domain_labels': domain_labels,
            }

        else:
            # ============ 推理模式 (未见目标域) ============
            expert_feats = []
            expert_logits = []
            for d in range(self.num_domains):
                e_id = d + 1
                fmap_e = self.base(x, ids=e_id)
                pooled_e = self.gap(fmap_e).flatten(1).float()
                emd_e = self._compute_current_emd(e_id)
                logit_e = self.affine_experts[d](emd_e.float()).float()
                expert_feats.append(pooled_e)
                expert_logits.append(logit_e)

            aff = F.softmax(torch.cat(expert_logits, dim=-1), dim=-1)
            feat_final_out = (
                aff[:, 0:1] * expert_feats[0]
                + aff[:, 1:2] * expert_feats[1]
                + aff[:, 2:3] * expert_feats[2]
            )

            x_mid = self._forward_global_shallow(x)
            fmap_agg = self.base_agg(x_mid)
            feat_agg_before_bn = self.gap(fmap_agg).flatten(1).float()

            if self.neck_feat == 'after':
                feat_agg_out = self.bottleneck_agg(feat_agg_before_bn)
            else:
                feat_agg_out = feat_agg_before_bn

            feat_final_norm = F.normalize(feat_final_out, p=2, dim=1)
            feat_agg_norm = F.normalize(feat_agg_out, p=2, dim=1)
            return torch.cat([feat_final_norm, feat_agg_norm], dim=1)

    def load_param(self, trained_path):
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            param_dict = checkpoint['model']
        elif hasattr(checkpoint, 'state_dict'):
            param_dict = checkpoint.state_dict()
        else:
            param_dict = checkpoint

        own_state = self.state_dict()
        loaded = 0
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            if 'classifier' in kk:
                continue
            if kk in own_state and own_state[kk].shape == v.shape:
                own_state[kk].copy_(v)
                loaded += 1
        print(f'[BaselineMetaDIDN] Loaded {loaded} trained parameters from {trained_path}')
