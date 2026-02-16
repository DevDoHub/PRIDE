# encoding: utf-8
"""
CDN Baseline v6: Continuous Domain Normalization with Adaptive z-Prediction

Core innovation over v4: Replace fixed z_mean at inference with per-sample
z_pred from a lightweight style encoder → domain predictor network.

Architecture:
  - CDN Branch: ResNet50 with CDN layers (hypernetwork-generated affine)
  - Global Branch: ResNet_agg (BN layer3 + IN layer4, same as META)
  - Domain Embeddings: learnable z_k on unit sphere (L2 normalized)
  - Hypernetwork: z -> h(z) -> per-layer (Δγ, Δβ)
  - [v6 NEW] StyleEncoder: lightweight conv (no BN) → IN statistics
  - [v6 NEW] DomainPredictor: style → z_pred (L2 normalized)

Training: v4 losses + MSE(z_pred, z_k.detach()) alignment loss
Inference: z_test = DomainPredictor(StyleEncoder(x)) per sample
"""

import torch
from torch import nn
import torch.nn.functional as F

from .backbones.resnet import ResNet, Bottleneck, ResNet_agg, Bottleneck_agg_bn, Bottleneck_agg_in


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


class DomainHypernetwork(nn.Module):
    """Maps domain coordinate z to shared hidden representation h(z).
    
    Each CDN layer has its own lightweight projection heads (in Bottleneck).
    This module only produces the shared intermediate representation.
    """
    def __init__(self, domain_dim=64, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(domain_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, z):
        """z: (d,) or (N, d) -> h: (hidden_dim,) or (N, hidden_dim)"""
        return self.net(z)


class StyleEncoder(nn.Module):
    """Lightweight encoder to extract domain-related style statistics.
    
    Key design choices:
    - NO BatchNorm → completely domain-agnostic (no running stats contamination)
    - Extracts Instance Normalization statistics (per-channel mean/std)
    - Processes raw image directly → no dependency on CDN backbone
    - Decoupled from backbone → no gradient conflict (lesson from v5)
    """
    def __init__(self, style_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=4, padding=3),    # (N, 32, 64, 32) for 256x128 input
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),   # (N, 64, 32, 16)
            nn.ReLU(inplace=True),
        )
        # IN statistics: per-channel mean + std → 128-d, then project to style_dim
        self.fc = nn.Linear(128, style_dim)
    
    def forward(self, x):
        """x: (N, 3, H, W) normalized images → style: (N, style_dim)"""
        feat = self.conv(x)               # (N, 64, H', W')
        mu = feat.mean(dim=[2, 3])        # (N, 64) — channel-wise mean
        std = (feat.var(dim=[2, 3]) + 1e-6).sqrt()  # (N, 64) — stable std
        stats = torch.cat([mu, std], dim=1)  # (N, 128)
        return self.fc(stats)             # (N, style_dim)


class DomainPredictor(nn.Module):
    """Predicts domain embedding z from style statistics.
    
    Trained with MSE(z_pred, z_k.detach()) to align with known domain embeddings.
    At inference, produces adaptive z_test per sample instead of fixed z_mean.
    This breaks the "convex hull limitation" of discrete expert approaches.
    """
    def __init__(self, style_dim=64, domain_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(style_dim, domain_dim),
            nn.ReLU(inplace=True),
            nn.Linear(domain_dim, domain_dim),
        )
    
    def forward(self, style):
        """style: (N, style_dim) → z_pred: (N, domain_dim) L2-normalized"""
        return F.normalize(self.net(style), dim=-1)


class CDNBaseline(nn.Module):
    """CDN model for Domain Generalizable Person Re-identification.
    
    Two branches:
    1. CDN Branch: ResNet50 backbone with CDN normalization
       - BN(affine=True, track_running_stats=False) + hypernetwork-generated affine residual
       - Always uses batch stats → avoids running stats corruption from multi-z forward passes
       - Controlled by continuous domain coordinate z
    2. Global Branch: ResNet_agg (BN layer3 + IN layer4)
       - Same as META's global branch for domain-invariant features
    """
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat,
                 model_name, pretrain_choice, num_domains=3,
                 domain_dim=64, hidden_dim=16, domain_num_classes=None,
                 style_dim=64):
        super().__init__()
        
        self.num_domains = num_domains
        self.domain_dim = domain_dim
        self.hidden_dim = hidden_dim
        self.neck = neck
        self.neck_feat = neck_feat
        
        # === Domain-specific class counts (like META Expert) ===
        # domain_num_classes: [1041, 11934, 767] for MSMT17/CUHK-SYSU/CUHK03
        self.domain_num_classes = domain_num_classes if domain_num_classes is not None else [num_classes] * num_domains
        
        # === Domain Embeddings (on unit sphere) ===
        self.domain_embeddings = nn.Parameter(torch.randn(num_domains, domain_dim))
        nn.init.normal_(self.domain_embeddings, 0, 0.1)
        
        # === Hypernetwork ===
        self.hypernetwork = DomainHypernetwork(domain_dim, hidden_dim)
        
        # === [v6] Style Encoder + Domain Predictor ===
        # Learns to predict z from image appearance (IN statistics)
        # Training: align z_pred with z_k; Inference: replace z_mean with z_pred
        self.style_encoder = StyleEncoder(style_dim=style_dim)
        self.domain_predictor = DomainPredictor(style_dim=style_dim, domain_dim=domain_dim)
        
        # === CDN Backbone (ResNet50 with CDN layers) ===
        self.base = ResNet(last_stride=last_stride,
                           block=Bottleneck,
                           layers=[3, 4, 6, 3],
                           cdn_hidden_dim=hidden_dim)
        
        # === Global Branch (same as META) ===
        self.base_agg = ResNet_agg(last_stride=last_stride,
                                    block=Bottleneck_agg_bn,
                                    layers=[3, 4, 6, 3])
        
        # Load pretrained weights
        if pretrain_choice == 'imagenet' and model_path:
            self.base.load_param(model_path)
            print('Loading pretrained ImageNet model for CDN base...')
            self._init_cdn_bn_from_pretrained()
            print('Initialized CDN BN from pretrained BN parameters.')
            self.base_agg.load_param(model_path)
            print('Loading pretrained ImageNet model for base_agg...')
        
        # === Pooling ===
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # === Classification Heads ===
        self.num_classes = num_classes
        
        if neck == 'bnneck':
            # CDN branch: per-domain bottleneck BN (like META per-expert BN)
            self.bottleneck_cdn_list = nn.ModuleList()
            for d in range(num_domains):
                bn = nn.BatchNorm1d(self.in_planes)
                bn.bias.requires_grad_(False)
                bn.apply(weights_init_kaiming)
                self.bottleneck_cdn_list.append(bn)
            
            # CDN branch: inference-only bottleneck BN (like META bottleneck_f_final_test)
            # Separate from training BNs to avoid running stats contamination
            self.bottleneck_cdn_test = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_cdn_test.bias.requires_grad_(False)
            self.bottleneck_cdn_test.apply(weights_init_kaiming)
            
            # Global branch bottleneck BN
            self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_agg.bias.requires_grad_(False)
            self.bottleneck_agg.apply(weights_init_kaiming)
            
            # CDN branch: per-domain classifiers (domain-specific class count)
            # META Expert uses domain-specific num_classes, CDN should too
            self.classifier_cdn_list = nn.ModuleList()
            for d in range(num_domains):
                cls = nn.Linear(self.in_planes, self.domain_num_classes[d], bias=False)
                cls.apply(weights_init_classifier)
                self.classifier_cdn_list.append(cls)
            
            # Global classifier (global num_classes, same as META Aggregation)
            self.classifier_agg = nn.Linear(self.in_planes, num_classes, bias=False)
            self.classifier_agg.apply(weights_init_classifier)
        
        # Pixel normalization
        pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
        pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)
        self.register_buffer('pixel_mean', pixel_mean)
        self.register_buffer('pixel_std', pixel_std)
    
    def _init_cdn_bn_from_pretrained(self):
        """Copy pretrained BN affine parameters (from bn11) to CDN BN modules.
        
        After load_param, bn11 has pretrained weights/bias/running_stats.
        CDN BN (affine=True, track_running_stats=False) starts from
        default init (weight=1, bias=0, no running stats).
        We copy bn11's affine params (weight, bias) so CDN BN starts at
        the pretrained operating point. Running stats are NOT copied since
        CDN BN uses batch stats (track_running_stats=False).
        """
        def _copy_bn(src, dst):
            """Copy affine parameters. Skip running stats if dst doesn't track them."""
            if dst.affine and src.affine:
                dst.weight.data.copy_(src.weight.data)
                dst.bias.data.copy_(src.bias.data)
            if dst.track_running_stats and src.track_running_stats:
                dst.running_mean.copy_(src.running_mean)
                dst.running_var.copy_(src.running_var)
                if hasattr(src, 'num_batches_tracked'):
                    dst.num_batches_tracked.copy_(src.num_batches_tracked)
        
        # Initial conv BN
        _copy_bn(self.base.bn11, self.base.cdn_bn_init)
        
        # All Bottleneck layers
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self.base, layer_name)
            for block in layer:
                if hasattr(block, 'cdn_bn1'):
                    _copy_bn(block.bn11, block.cdn_bn1)
                    _copy_bn(block.bn21, block.cdn_bn2)
                    _copy_bn(block.bn31, block.cdn_bn3)
                if hasattr(block, 'cdn_ds_bn') and block.downsample is not None:
                    _copy_bn(block.downsample[2], block.cdn_ds_bn)  # ds BN expert 1
    
    def get_domain_z(self, domain_idx):
        """Get L2-normalized domain embedding for given domain index."""
        z = self.domain_embeddings[domain_idx]  # (domain_dim,)
        return F.normalize(z, dim=-1)
    
    def get_all_domain_z(self):
        """Get all L2-normalized domain embeddings. Shape: (K, domain_dim)"""
        return F.normalize(self.domain_embeddings, dim=-1)
    
    def get_mean_z(self):
        """Get mean of all domain embeddings (for inference). Shape: (domain_dim,)"""
        all_z = self.get_all_domain_z()  # (K, d)
        return all_z.mean(dim=0)  # (d,) — not re-normalized, center of sphere
    
    def _forward_cdn_branch(self, x, h_z, domain_idx=None):
        """Forward through CDN backbone with domain representation h_z.
        
        Args:
            x: (N, 3, H, W) normalized images
            h_z: (hidden_dim,) or (N, hidden_dim) hypernetwork output
            domain_idx: int, domain index for domain-specific classifier (training only)
        Returns:
            feat_before_bn: (N, 2048) features before bottleneck BN
            feat_after_bn: (N, 2048) features after bottleneck BN
            score: (N, domain_num_classes[d]) classification logits (or None for inference)
        """
        x = self.base(x, h_z=h_z)  # (N, 2048, H', W')
        feat_before_bn = self.gap(x).view(x.size(0), -1)  # (N, 2048)
        
        if self.neck == 'bnneck':
            if domain_idx is not None and self.training:
                # Training: use domain-specific bottleneck BN
                feat_after_bn = self.bottleneck_cdn_list[domain_idx](feat_before_bn)
            else:
                # Inference: use test-only bottleneck BN
                feat_after_bn = self.bottleneck_cdn_test(feat_before_bn)
        else:
            feat_after_bn = feat_before_bn
        
        score = None
        if domain_idx is not None and self.training:
            # Training: domain-specific classifier with domain-local class count
            score = self.classifier_cdn_list[domain_idx](feat_after_bn)
        
        return feat_before_bn, feat_after_bn, score
    
    def _forward_global_branch(self, x):
        """Forward through global branch (BN+IN, same as META).
        
        Global branch uses ids=4 for first 2 layers, then ResNet_agg for layers 3-4.
        """
        x = self.base(x, ids=4)  # Only through layer1+layer2 with BN-g (ids=4)
        x = self.base_agg(x)      # layer3(BN) + layer4(IN)
        feat_before_bn = self.gap(x).view(x.size(0), -1)
        
        if self.neck == 'bnneck':
            feat_after_bn = self.bottleneck_agg(feat_before_bn)
        else:
            feat_after_bn = feat_before_bn
        
        score = self.classifier_agg(feat_after_bn)
        return feat_before_bn, feat_after_bn, score

    def forward(self, x, domain_label=None, is_train=True):
        """
        CDN v6 Forward:
        
        Training:
            1. CDN branch with z_k (domain k's embedding) — unchanged from v4
            2. Global branch (domain-invariant) — unchanged from v4
            3. [v6 NEW] StyleEncoder → DomainPredictor → z_pred for alignment loss
        
        Inference:
            1. [v6 NEW] StyleEncoder → DomainPredictor → z_pred per sample
            2. CDN branch with per-sample h_pred (replaces fixed z_mean)
            3. Global branch
            4. Return concatenated features
        
        Args:
            x: (N, 3, H, W) images (raw pixels, not normalized)
            domain_label: (N,) domain indices
            is_train: training or inference flag
        """
        # Normalize input
        x = (x - self.pixel_mean) / self.pixel_std
        batch_size = x.size(0)
        
        if self.training and is_train:
            # === Determine current domain ===
            if domain_label is not None and domain_label.numel() > 0:
                dominant_domain = int(torch.mode(domain_label)[0].item())
            else:
                dominant_domain = 0
            
            # === CDN Branch with domain z_k (unchanged from v4) ===
            z_k = self.get_domain_z(dominant_domain)  # (d,)
            h_k = self.hypernetwork(z_k)               # (hidden_dim,)
            cdn_before, cdn_after, score_cdn = self._forward_cdn_branch(
                x, h_k, domain_idx=dominant_domain)
            
            # === Global Branch (unchanged from v4) ===
            agg_before, agg_after, score_agg = self._forward_global_branch(x)
            
            # === [v6] z-Prediction (auxiliary, does not affect CDN/Global branches) ===
            # StyleEncoder processes normalized x directly (no backbone dependency)
            style = self.style_encoder(x)        # (N, style_dim)
            z_pred = self.domain_predictor(style) # (N, domain_dim) L2-normalized
            
            return {
                'score_cdn': score_cdn,
                'score_agg': score_agg,
                'feat_cdn': cdn_after,
                'feat_agg': agg_after,
                'feat_cdn_before_bn': cdn_before,
                'feat_agg_before_bn': agg_before,
                'dominant_domain': dominant_domain,
                # v6 additions for z-alignment loss
                'z_pred': z_pred,          # (N, domain_dim) predicted
                'z_target': z_k.detach(),  # (domain_dim,) detached — no grad to domain_embeddings from this loss
            }
        
        else:
            # === [v6] Inference with batch-adaptive z_pred ===
            # Per-sample z_pred → average to batch-level z_test
            # WHY batch-level? CDN BN uses batch_stats (track_running_stats=False).
            # Per-sample z creates different affine residuals per sample, 
            # cascading into noisy batch stats at deeper layers.
            # Batch-averaged z keeps stats clean while adapting to test domain.
            style = self.style_encoder(x)         # (N, style_dim)
            z_pred = self.domain_predictor(style)  # (N, domain_dim) per-sample
            z_test = z_pred.mean(dim=0)            # (domain_dim,) batch-level
            z_test = F.normalize(z_test, dim=-1)   # re-normalize after averaging
            h_test = self.hypernetwork(z_test)     # (hidden_dim,) single vector
            
            cdn_before, cdn_after, _ = self._forward_cdn_branch(x, h_test)
            agg_before, agg_after, _ = self._forward_global_branch(x)
            
            # Respect neck_feat config: 'before' → BN前特征, 'after' → BN后特征
            if self.neck_feat == 'before':
                features = torch.cat((cdn_before, agg_before), dim=-1)
            else:
                features = torch.cat((cdn_after, agg_after), dim=-1)
            return features

    def load_param(self, trained_path):
        """Load trained model parameters."""
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            param_dict = checkpoint['model']
        else:
            param_dict = checkpoint.state_dict()

        new_param = {}
        for k, v in param_dict.items():
            kk = k[7:] if k.startswith('module.') else k
            new_param[kk] = v

        own_state = self.state_dict()
        loaded, skipped = 0, 0
        for k, v in new_param.items():
            if k in own_state:
                try:
                    own_state[k].copy_(v)
                    loaded += 1
                except Exception:
                    skipped += 1
            else:
                skipped += 1
        print(f"Loaded {loaded} params, skipped {skipped}")
