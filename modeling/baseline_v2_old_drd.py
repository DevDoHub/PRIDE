# encoding: utf-8
"""
V2: Domain-Residual Decomposition (DRD) for DG-ReID

Core idea (Information Bottleneck Principle):
    Domain-specific lightweight adapters with stop-gradient absorb domain
    residuals, making backbone gradients naturally domain-invariant.

Architecture:
    Standard ResNet-50 (shared backbone, standard BN)
        → MixStyle after layer1/2 (training-time cross-domain style mixing)
        → GAP → f_inv (2048-d, domain-invariant backbone feature)
        ├── Expert k: r_k = adapter_k(stopgrad(f_inv))   [domain-specific residual]
        │              f_k = f_inv + r_k                  [domain-adapted feature]
        │              → BNNeck_k → Classifier_k (domain k IDs)
        └── Agg:       f_inv → BNNeck_agg → Classifier_agg (global IDs)

    + Residual regularization: λ * Σ_k ||r_k||²
      Forces adapters to capture only what's minimally needed for domain-specific
      ReID, preventing backbone from encoding domain-specific information.

Why it works (gradient analysis):
    f_k = f_inv + adapter_k(f_inv.detach())

    Expert loss L_k(f_k) gradient to backbone:
        dL_k/df_inv = dL_k/df_k  (identity path, since d(f_inv+r_k)/df_inv = I)

    But this gradient is evaluated at f_k = f_inv + r_k, NOT at f_inv.
    Since the adapter has absorbed domain-specific needs into r_k, the loss
    L_k at f_k is lower and the remaining gradient is about domain-GENERAL
    improvements — the backbone receives cleaner, domain-invariant gradients.

    Meanwhile, residual regularization ||r_k||² pressures adapters to stay
    small, which is only possible when the backbone itself is domain-invariant
    (so adapters need less compensation). This creates a virtuous cycle:
        better backbone → smaller residuals → cleaner gradients → better backbone

Training: 1 forward pass, mixed-domain batches, domain routing at adapter+head level
Inference: backbone → BNNeck_agg → 2048-d (adapters & expert heads discarded)
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F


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


# ============ Standard ResNet-50 + MixStyle ============


class MixStyle(nn.Module):
    """MixStyle (Zhou et al., ICLR 2021).

    Training-time feature augmentation: randomly mixes instance-level feature
    statistics (mean/std) across samples within a batch. When batches contain
    samples from multiple domains, this creates cross-domain style combinations,
    forcing the backbone to learn representations invariant to style/domain.

    At inference time, MixStyle is identity — the final model is a standard ResNet-50.
    """

    def __init__(self, p=0.5, alpha=0.3):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x):
        if not self.training:
            return x
        if random.random() > self.p:
            return x

        B = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True)
        sig = (var + 1e-6).sqrt()
        x_normed = (x - mu) / sig

        # Shuffle to mix statistics across (potentially different) domains
        perm = torch.randperm(B)
        mu2, sig2 = mu[perm], sig[perm]

        lmda = torch.distributions.Beta(self.alpha, self.alpha).sample(
            (B, 1, 1, 1)).to(x.device)
        mu_mix = mu * lmda + mu2 * (1 - lmda)
        sig_mix = sig * lmda + sig2 * (1 - lmda)

        return x_normed * sig_mix + mu_mix


class StandardBottleneck(nn.Module):
    """Standard ResNet Bottleneck."""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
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


class StandardResNet(nn.Module):
    """Standard ResNet-50 with MixStyle for domain generalization.

    Architecture is standard ResNet-50 (identical to torchvision).
    MixStyle modules are inserted after layer1 and layer2 as training-time
    feature augmentation. They are identity at inference.
    """

    def __init__(self, last_stride=1, layers=(3, 4, 6, 3)):
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(StandardBottleneck, 64, layers[0])
        self.layer2 = self._make_layer(StandardBottleneck, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(StandardBottleneck, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(StandardBottleneck, 512, layers[3], stride=last_stride)

        # MixStyle: cross-domain feature statistics mixing (training only)
        self.mix_style1 = MixStyle(p=0.5, alpha=0.3)
        self.mix_style2 = MixStyle(p=0.5, alpha=0.3)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.mix_style1(x)   # training: cross-domain style mixing; inference: identity
        x = self.layer2(x)
        x = self.mix_style2(x)   # training: cross-domain style mixing; inference: identity
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def load_param(self, model_path):
        """Load standard ImageNet pretrained weights (torchvision format)"""
        param_dict = torch.load(model_path, map_location='cpu')
        for k, v in param_dict.items():
            if 'fc' in k:
                continue
            if k in self.state_dict() and self.state_dict()[k].shape == v.shape:
                self.state_dict()[k].copy_(v)


class DomainAdapter(nn.Module):
    """Lightweight domain-specific adapter for capturing domain residuals.

    Architecture: Linear(2048→hidden) → ReLU → Linear(hidden→2048)

    fc2 is initialized to zero so r_k starts at zero, meaning training begins
    as if no adapter exists (f_k = f_inv + 0 = f_inv). The adapter gradually
    learns to capture domain-specific residuals as training progresses.

    Parameters per adapter: 2048*hidden + hidden + hidden*2048 + 2048
    With hidden=512: ~2.1M params (discarded at inference)
    """

    def __init__(self, in_dim=2048, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, in_dim)

        # fc1: kaiming init for ReLU activation
        nn.init.kaiming_normal_(self.fc1.weight, a=0, mode='fan_out')
        nn.init.constant_(self.fc1.bias, 0.0)
        # fc2: zero init → r_k starts at zero for stable training start
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        """
        Args:
            x: f_inv.detach() — stop-gradient backbone features (B_k, 2048)
        Returns:
            r_k: domain-specific residual (B_k, 2048)
        """
        return self.fc2(self.relu(self.fc1(x)))


class BaselineV2(nn.Module):
    """Domain-Residual Decomposition (DRD) for DG-ReID

    Architecture:
        ResNet-50 + MixStyle → GAP → f_inv (2048)
        ├── Expert k: r_k = adapter_k(stopgrad(f_inv))
        │              f_k = f_inv + r_k
        │              → BNNeck_k → Classifier_k (domain k IDs)
        └── Agg: f_inv → BNNeck_agg → Classifier_agg (global IDs)

    Training:
        - Single forward pass through shared backbone
        - Domain adapters compute residuals from stop-gradient backbone features
        - Expert heads operate on domain-adapted features f_k = f_inv + r_k
        - Agg head operates on raw backbone features f_inv
        - Residual regularization ||r_k||² keeps adapters minimal

    Inference:
        - backbone → BNNeck_agg → 2048-d (adapters & expert heads discarded)
    """
    in_planes = 2048

    def __init__(self, num_classes, last_stride, model_path, neck, neck_feat,
                 model_name, pretrain_choice, num_domains=3,
                 domain_num_classes=None, adapter_hidden_dim=512):
        super().__init__()

        self.num_domains = num_domains
        self.num_classes = num_classes
        self.neck_feat = neck_feat
        self.domain_num_classes = domain_num_classes or [num_classes] * num_domains

        # === Shared Backbone: Standard ResNet-50 + MixStyle ===
        self.backbone = StandardResNet(last_stride=last_stride)

        if pretrain_choice == 'imagenet' and model_path:
            self.backbone.load_param(model_path)
            print('Loading pretrained standard ResNet-50 ImageNet model...')

        self.gap = nn.AdaptiveAvgPool2d(1)

        # === Aggregation Head (used at inference) ===
        self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_agg.bias.requires_grad_(False)
        self.bottleneck_agg.apply(weights_init_kaiming)

        self.classifier_agg = nn.Linear(self.in_planes, num_classes, bias=False)
        self.classifier_agg.apply(weights_init_classifier)

        # === Domain Adapters (training-time only, capture domain residuals) ===
        self.adapters = nn.ModuleList([
            DomainAdapter(in_dim=self.in_planes, hidden_dim=adapter_hidden_dim)
            for _ in range(num_domains)
        ])

        # === Domain Expert Heads (training-time scaffolding) ===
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

        print(f'[DRD] {num_domains} domain adapters (hidden={adapter_hidden_dim}), '
              f'adapter params per domain: {self.in_planes * adapter_hidden_dim * 2 / 1e6:.1f}M')

    def forward(self, x, domain_labels=None):
        """
        Args:
            x: input images (B, 3, H, W)
            domain_labels: domain IDs (B,), required for training

        Training returns dict with all outputs for loss computation.
        Inference returns agg BNNeck features (B, 2048).
        """
        feat_map = self.backbone(x)
        f_inv = self.gap(feat_map).flatten(1)  # (B, 2048) — domain-invariant backbone feature

        if self.training:
            # === Aggregation Head: all samples through backbone features ===
            feat_agg_bn = self.bottleneck_agg(f_inv)
            score_agg = self.classifier_agg(feat_agg_bn)

            # === Expert Heads with Domain Adapters ===
            # Each adapter computes domain-specific residual from stop-gradient
            # backbone features. The residual is added to f_inv to form f_k.
            expert_outputs = []
            for k in range(self.num_domains):
                mask = (domain_labels == k)
                n_k = mask.sum().item()
                if n_k > 1:  # BN needs >= 2 samples
                    f_inv_k = f_inv[mask]

                    # Domain residual with stop-gradient (KEY MECHANISM)
                    # stop-gradient prevents adapter from backpropagating to backbone
                    # → adapter learns domain-specific residuals independently
                    # → backbone receives clean gradients via the identity path in f_k
                    r_k = self.adapters[k](f_inv_k.detach())
                    f_k = f_inv_k + r_k  # domain-adapted feature

                    feat_k_bn = self.expert_bnnecks[k](f_k)
                    score_k = self.expert_classifiers[k](feat_k_bn)

                    expert_outputs.append({
                        'domain_id': k,
                        'mask': mask,
                        'score': score_k,
                        'feat_bn': feat_k_bn,
                        'feat_before_bn': f_k,       # f_inv + r_k (for triplet loss)
                        'residual': r_k,              # for residual regularization
                    })

            return {
                'score_agg': score_agg,
                'feat_agg_bn': feat_agg_bn,
                'feat_before_bn': f_inv,    # backbone feature (for agg triplet loss)
                'expert_outputs': expert_outputs,
            }

        else:
            # Inference: only backbone + agg BNNeck (adapters & experts discarded)
            feat_agg_bn = self.bottleneck_agg(f_inv)
            if self.neck_feat == 'before':
                return f_inv
            return feat_agg_bn

    def load_param(self, trained_path):
        """Load trained model checkpoint"""
        checkpoint = torch.load(trained_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            param_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            param_dict = checkpoint['model']
        else:
            param_dict = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint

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
