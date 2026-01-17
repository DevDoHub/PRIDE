# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
from torch import nn

from .backbones.resnet import ResNet, BasicBlock, Bottleneck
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

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat, model_name, pretrain_choice):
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
        self.neck = neck
        self.neck_feat = neck_feat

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
            self.domain_classifier = nn.Linear(self.in_planes, 2, bias=False)  # domain classifier for MMC

            self.bottleneck.apply(weights_init_kaiming)
            self.classifier.apply(weights_init_classifier)

        # 融合 F_inv 和 F_spe_norm 的 1x1 Conv，输入 2048 通道，输出 1024 通道
        self.fuse_conv = nn.Conv2d(1024 * 2, 1024, kernel_size=1, bias=False)
        self.fuse_conv.apply(weights_init_kaiming)
    def forward(self, x, domain_label=None, is_train=True):

        # global_feat_map, F_inv_4_map, F_spe_4_map, ws_4 = self.base(x)  # feature maps (b, C, H, W)
        global_feat_map = self.base(x)

        # try:
        #     unique_domains = torch.unique(domain_label)
        # except:
        #     print('2')
        # # GAP 得到'向量 形式的特征
        global_feat = self.gap(global_feat_map)  # (b, C, 1, 1)
        # F_inv_4 = self.gap(F_inv_4_map).view(F_inv_4_map.shape[0], -1)  # (B, C)
        # F_spe_4 = self.gap(F_spe_4_map).view(F_spe_4_map.shape[0], -1)  # (B, C)

        # # ---------- Style 统计与重构 ----------
        # eps = 1e-5
        # B, C, H, W = F_spe_4_map.shape

        # # 每个样本占位 mu, sigma — 现在按 (B, C, H, W) 保存，每个样本保留每个通道每个空间位置的统计
        # mu = torch.zeros(B, C, H, W, device=F_spe_4_map.device, dtype=F_spe_4_map.dtype)
        # sigma = torch.ones(B, C, H, W, device=F_spe_4_map.device, dtype=F_spe_4_map.dtype)

        # # 确保 unique_domains 非空
        # if domain_label is None:
        #     unique_domains = [0]
        # else:
        #     unique_domains = torch.unique(domain_label).tolist()
        #     if len(unique_domains) == 0:
        #         unique_domains = [0]  # fallback

        # # 收集每个 domain 的统计（按 channel+spatial）
        # domain_stats = {}
        # for d in unique_domains:
        #     mask = (domain_label == d)
        #     if mask.any():
        #         feat_d = F_spe_4_map[mask]                       # (n, C, H, W)
        #         mu_d = feat_d.mean(dim=0, keepdim=True)         # (1, C, H, W)
        #         var_d = feat_d.var(dim=0, unbiased=False, keepdim=True)  # (1, C, H, W)
        #         sigma_d = (var_d + eps).sqrt()                  # (1, C, H, W)
        #         domain_stats[d] = (mu_d, sigma_d)

        #         n_mask = mask.sum().item()
        #         mu[mask] = mu_d.expand(n_mask, C, H, W)
        #         sigma[mask] = sigma_d.expand(n_mask, C, H, W)

        # # 域间多样性
        # if len(domain_stats) > 1:
        #     all_mu = torch.stack([v[0].squeeze(0) for v in domain_stats.values()], dim=0)      # (D, C, H, W)
        #     all_sigma = torch.stack([v[1].squeeze(0) for v in domain_stats.values()], dim=0)   # (D, C, H, W)
        #     delta_mu = all_mu.var(dim=0, unbiased=False)       # (C, H, W)
        #     delta_sigma = all_sigma.var(dim=0, unbiased=False) # (C, H, W)
        # else:
        #     delta_mu = torch.zeros_like(mu[0])    # mu[0] is (C, H, W)
        #     delta_sigma = torch.zeros_like(sigma[0])

        # # 高斯扰动
        # eps_mu = torch.randn_like(delta_mu)
        # eps_sigma = torch.randn_like(delta_sigma)

        # # 构造 hat_mu, hat_sigma
        # hat_mu = torch.zeros_like(mu)
        # hat_sigma = torch.zeros_like(sigma)

        # for d in domain_stats:
        #     mask = (domain_label == d)
        #     if mask.any():
        #         # 非当前域统计
        #         other_domains = [v[0].squeeze(0) for v in domain_stats.values()]
        #         other_sigmas  = [v[1].squeeze(0) for v in domain_stats.values()]


        #         if len(other_domains) > 0:
        #             other_mu = torch.stack(other_domains, dim=0).mean(dim=0)      # (C, H, W)
        #             other_sigma = torch.stack(other_sigmas, dim=0).mean(dim=0)   # (C, H, W)
        #             hat_mu_d = other_mu + eps_mu * delta_mu                        # (C, H, W)
        #             hat_sigma_d = other_sigma + eps_sigma * delta_sigma            # (C, H, W)
        #             n_mask = mask.sum().item()
        #             hat_mu[mask] = hat_mu_d.unsqueeze(0).expand(n_mask, C, H, W)
        #             hat_sigma[mask] = hat_sigma_d.unsqueeze(0).expand(n_mask, C, H, W)
        #         else:
        #             # 只有一个 domain，直接用自身（已经是 per-sample 形状）
        #             hat_mu[mask] = mu[mask]
        #             hat_sigma[mask] = sigma[mask]

        # # 域级标准化 & 重建风格特征
        # F_spe_norm = (F_spe_4_map - mu) / (sigma + eps)
        # F_sty = hat_sigma * F_spe_norm + hat_mu  # (B, C, H, W)

        # F_inv_4_map, F_spe_norm: (B, 1024, 16, 8)
        # F_cat = torch.cat([F_inv_4_map, F_spe_4_map], dim=1)  # (B, 2048, 16, 8)
        # F_fused = self.fuse_conv(F_cat)   

        # global_feat = self.gap(self.base.layer4(global_feat_map))  # 继续往下走剩余的 layer4
        global_feat = global_feat.view(global_feat.shape[0], -1)
        
        if self.neck == 'no':
            feat = global_feat
        elif self.neck == 'bnneck':
            feat = self.bottleneck(global_feat)  # normalize for angular softmax

        if self.training:
            cls_score = self.classifier(feat)
            Finv_domain_score = self.domain_classifier(feat)  # domain classifier for MMC 
            Fspe_domain_score = self.domain_classifier(feat)

            return cls_score, Finv_domain_score,Fspe_domain_score, global_feat, 0  # global feature for triplet loss
        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return feat
            else:
                # print("Test with feature before BN")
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
