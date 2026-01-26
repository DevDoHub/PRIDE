# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
from torch import nn

from .backbones.resnet import ResNet, BasicBlock, Bottleneck, ResNet_agg, Bottleneck_agg
from .backbones.senet import SENet, SEResNetBottleneck, SEBottleneck, SEResNeXtBottleneck
from .backbones.resnet_ibn_a import resnet50_ibn_a


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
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
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class Baseline(nn.Module):
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat, model_name, pretrain_choice, num_domains=2):
        super(Baseline, self).__init__()
        if model_name == 'resnet18':
            self.in_planes = 512
            self.base = ResNet(last_stride=last_stride, 
                               block=BasicBlock, 
                               layers=[2, 2, 2, 2])
        elif model_name == 'resnet34':
            self.in_planes = 512
            self.base = ResNet(last_stride=last_stride,
                               block=BasicBlock,
                               layers=[3, 4, 6, 3])
        elif model_name == 'resnet50':
            self.base = ResNet(last_stride=last_stride,
                               block=Bottleneck,
                               layers=[3, 4, 6, 3])
            self.base_agg = ResNet_agg(last_stride=last_stride,
                               block=Bottleneck_agg,
                               layers=[3, 4, 6, 3])
        elif model_name == 'resnet101':
            self.base = ResNet(last_stride=last_stride,
                               block=Bottleneck, 
                               layers=[3, 4, 23, 3])
        elif model_name == 'resnet152':
            self.base = ResNet(last_stride=last_stride, 
                               block=Bottleneck,
                               layers=[3, 8, 36, 3])
            
        elif model_name == 'se_resnet50':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 4, 6, 3], 
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride) 
        elif model_name == 'se_resnet101':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 4, 23, 3], 
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)
        elif model_name == 'se_resnet152':
            self.base = SENet(block=SEResNetBottleneck, 
                              layers=[3, 8, 36, 3],
                              groups=1, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)  
        elif model_name == 'se_resnext50':
            self.base = SENet(block=SEResNeXtBottleneck,
                              layers=[3, 4, 6, 3], 
                              groups=32, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride) 
        elif model_name == 'se_resnext101':
            self.base = SENet(block=SEResNeXtBottleneck,
                              layers=[3, 4, 23, 3], 
                              groups=32, 
                              reduction=16,
                              dropout_p=None, 
                              inplanes=64, 
                              input_3x3=False,
                              downsample_kernel_size=1, 
                              downsample_padding=0,
                              last_stride=last_stride)
        elif model_name == 'senet154':
            self.base = SENet(block=SEBottleneck, 
                              layers=[3, 8, 36, 3],
                              groups=64, 
                              reduction=16,
                              dropout_p=0.2, 
                              last_stride=last_stride)
        elif model_name == 'resnet50_ibn_a':
            self.base = resnet50_ibn_a(last_stride)

        if pretrain_choice == 'imagenet':
            self.base.load_param(model_path)
            print('Loading pretrained ImageNet model......')

        self.gap = nn.AdaptiveAvgPool2d(1)
        # self.gap = nn.AdaptiveMaxPool2d(1)
        self.num_classes = num_classes
        self.num_domains = int(num_domains) if num_domains is not None else 2
        self.neck = neck
        self.neck_feat = neck_feat
        
        # 防止过度拟合的特征Dropout
        self.feature_dropout = nn.Dropout(p=0.2)  # 适度dropout，增强泛化

        # 融合 invariant feature 和 style feature 的 FC
        # 输入为 cat(F_inv, F_sty)，维度是 2 * in_planes，输出保持 in_planes 维
        self.style_fuse = nn.Linear(self.in_planes * 2, self.in_planes)
        self.style_fuse.apply(weights_init_kaiming)

        if self.neck == 'no':
            self.classifier = nn.Linear(self.in_planes, self.num_classes)
            # self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)     # new add by luo
            # self.classifier.apply(weights_init_classifier)  # new add by luo
        elif self.neck == 'bnneck':
            self.bottleneck = nn.BatchNorm1d(self.in_planes)
            self.bottleneck.bias.requires_grad_(False)  # no shift
            self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
            self.domain_classifier = nn.Linear(self.in_planes, self.num_domains, bias=False)  # domain classifier for MMC

            self.bottleneck.apply(weights_init_kaiming)
            self.classifier.apply(weights_init_classifier)

        # 融合 F_inv 和 F_spe_norm 的 1x1 Conv，输入 2048 通道，输出 1024 通道
        self.fuse_conv = nn.Conv2d(1024 * 2, 1024, kernel_size=1, bias=False)
        self.fuse_conv.apply(weights_init_kaiming)
        
        # 简化版风格增强：历史上只支持 2-domain，这里保留字段以兼容旧 checkpoint
        self.style_bn_0 = nn.BatchNorm1d(self.in_planes, affine=False)  # domain 0 (legacy)
        self.style_bn_1 = nn.BatchNorm1d(self.in_planes, affine=False)  # domain 1 (legacy)
        
    def forward(self, x, domain_label=None, is_train=True):
        # 提取基础特征
        global_feat_map = self.base(x, domain_label)  # (B, C, H, W)

        global_feat_map_agg = self.base_agg(x)  # (B, C, H, W)
        
        # === CDVM跨域风格增强 (论文Eq. 6-8) === 🔴 暂时禁用
        # 在feature map上计算统计量，每个域有B*H*W个样本点，数值稳定
        if self.training and domain_label is not None:
            B, C, H, W = global_feat_map.shape
            unique_domains = torch.unique(domain_label).tolist()
            
            if len(unique_domains) >= 2:
                # Step 1: 计算每个域的统计量 (论文Eq.6)
                domain_stats = {}
                for d in unique_domains:
                    mask = (domain_label == d)
                    if mask.sum() > 0:
                        feat_d = global_feat_map[mask]  # (N_d, C, H, W)
                        mu_d = feat_d.mean(dim=(0, 2, 3))  # (C,)
                        std_d = feat_d.view(feat_d.size(0), feat_d.size(1), -1).std(dim=(0, 2)) + 1e-5
                        domain_stats[int(d)] = (mu_d, std_d)
                
                if len(domain_stats) >= 2:
                    # Step 2: 计算跨域方差 δ(μ), δ(σ)
                    all_mu = torch.stack([v[0] for v in domain_stats.values()])
                    all_sigma = torch.stack([v[1] for v in domain_stats.values()])
                    delta_mu = all_mu.var(dim=0, unbiased=False)
                    delta_sigma = all_sigma.var(dim=0, unbiased=False)
                    
                    # 🔧 限制delta上界，防止极端方差导致数值爆炸
                    delta_mu = torch.clamp(delta_mu, max=1.0)
                    delta_sigma = torch.clamp(delta_sigma, max=0.5)
                    
                    # Step 3: 高斯采样（降低方差，更保守的增强）
                    eps_mu = torch.randn_like(delta_mu) * 0.3  # 降低从1.0到0.3
                    eps_sigma = torch.randn_like(delta_sigma) * 0.3
                    
                    # Step 4: 为每个域做风格替换
                    feat_map_aug = global_feat_map.clone()
                    donors = sorted(domain_stats.keys())
                    
                    for d in donors:
                        mask = (domain_label == d)
                        if not mask.any():
                            continue
                        
                        # 其他域的平均统计量
                        other_mu = torch.stack([domain_stats[i][0] for i in donors if i != d]).mean(dim=0)
                        other_sigma = torch.stack([domain_stats[i][1] for i in donors if i != d]).mean(dim=0)
                        
                        # 弹性扩展 - 论文Eq.7
                        hat_mu = other_mu + eps_mu * delta_mu.sqrt()
                        hat_sigma = other_sigma + eps_sigma * delta_sigma.sqrt()
                        # 🔧 严格限制hat_sigma范围，防止数值不稳定
                        hat_sigma = torch.clamp(hat_sigma, min=1e-3, max=10.0)
                        
                        # 风格替换 - 论文Eq.8
                        mu_d, std_d = domain_stats[d]
                        # 🔧 同样限制std_d，防止除以过小的数
                        std_d = torch.clamp(std_d, min=1e-3)
                        
                        feat_d = feat_map_aug[mask]
                        
                        # 广播到(1, C, 1, 1)
                        mu_d = mu_d.view(1, -1, 1, 1)
                        std_d = std_d.view(1, -1, 1, 1)
                        hat_mu = hat_mu.view(1, -1, 1, 1)
                        hat_sigma = hat_sigma.view(1, -1, 1, 1)
                        
                        # 标准化 + 重建
                        feat_norm = (feat_d - mu_d) / std_d
                        # 🔧 限制归一化后的范围，防止极端值
                        feat_norm = torch.clamp(feat_norm, min=-5.0, max=5.0)
                        feat_map_aug[mask] = feat_norm * hat_sigma + hat_mu
                    
                    # 融合原始和增强特征
                    global_feat_map = 0.7 * global_feat_map + 0.3 * feat_map_aug
        
        # Global Average Pooling
        global_feat = self.gap(global_feat_map)
        global_feat = global_feat.view(global_feat.shape[0], -1)
        
        # F_inv用于ID分类，F_spe用于域分类
        F_inv = global_feat
        F_spe = global_feat.clone()
        
        # BN层处理
        if self.neck == 'no':
            feat = F_inv
        elif self.neck == 'bnneck':
            feat = self.bottleneck(F_inv)
        
        # Dropout
        if self.training:
            feat_for_cls = self.feature_dropout(feat)
        else:
            feat_for_cls = feat

        if self.training:
            cls_score = self.classifier(feat_for_cls)
            Finv_domain_score = self.domain_classifier(feat)
            Fspe_domain_score = self.domain_classifier(F_spe)
            return cls_score, Finv_domain_score, Fspe_domain_score, feat, 0
        else:
            if self.neck_feat == 'after':
                return feat
            else:
                return global_feat

    def load_param(self, trained_path):
        # robust loading: handle checkpoints that store a dict with 'state_dict',
        # handle 'module.' prefix from DataParallel, skip classifier layers,
        # and avoid KeyError for unexpected/missing keys.
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            param_dict = checkpoint['model']
        else:
            param_dict = checkpoint.state_dict()

        # normalize keys (remove 'module.' if present) and filter out classifier
        new_param = {}
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            if 'classifier' in kk:
                continue
            new_param[kk] = v

        own_state = self.state_dict()
        # copy parameters that match
        for k, v in new_param.items():
            if k in own_state:
                try:
                    own_state[k].copy_(v)
                except Exception:
                    print(f"Skipped copying parameter {k}: shape mismatch")
            else:
                print(f"Skipping unexpected key in checkpoint: {k}")

        # report missing keys (for user's info)
        missing = set(own_state.keys()) - set(new_param.keys())
        if missing:
            print(f"Warning: the following keys are missing in the checkpoint and left as initialized ({len(missing)}):\n",
                  ', '.join(list(missing)[:10]) + (', ...' if len(missing) > 10 else ''))
