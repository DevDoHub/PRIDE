# encoding: utf-8
"""
Single-Backbone ViT-PRIDE (`v2_vit_didn`) & Pure ViT Baseline (`vit_baseline`) for DG-ReID.

Transplants the full PRIDE framework onto OpenAI CLIP ViT-B/16 (768-d):
  1. Shallow Patch-MixStyle (after Stage-1 & Stage-2 Transformer blocks)
  2. Deep 3-Block Residual Token-DIDN + DANN progressive GRL adversarial disentanglement
  3. Dual-View strong style augmentation + JS consistency (in V2 trainer)
  4. Multi-domain auxiliary expert BNNecks & ID heads (training-only, zero inference cost)

Setting `use_mixstyle=False, in_layer4_mode='none'` with `JS_LOSS_WEIGHT=0, EXPERT_LOSS_WEIGHT=0`
degenerates cleanly to the pure CLIP ViT-B/16 baseline (`origin/vit-dg` Phase 0).
"""

import torch
import torch.nn as nn

from .backbones.vit import build_vit_pride
from .didn import DIDN, dann_alpha_schedule


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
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


class BaselineViTDIDN(nn.Module):
    def __init__(
        self,
        num_classes,
        model_path,
        neck='bnneck',
        neck_feat='before',
        pretrain_choice='clip',
        num_domains=3,
        domain_num_classes=None,
        stride_size=16,
        use_mixstyle=True,
        in_layer4_mode='didn',
        gate_hidden=128,
        use_expert_heads=True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = int(num_domains) if num_domains is not None else 3
        self.neck = neck
        self.neck_feat = neck_feat
        self.use_expert_heads = bool(use_expert_heads)
        self.domain_num_classes = domain_num_classes or [num_classes] * self.num_domains

        load_path = model_path if pretrain_choice in ('clip', 'imagenet') else None
        self.backbone = build_vit_pride(
            pretrain_path=load_path,
            stride_size=stride_size,
            use_mixstyle=use_mixstyle,
            in_layer4_mode=in_layer4_mode,
            num_domains=self.num_domains,
            gate_hidden=gate_hidden,
        )
        self.in_planes = self.backbone.output_dim  # 768

        # Global Aggregation Head
        self.bottleneck_agg = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_agg.bias.requires_grad_(False)
        self.bottleneck_agg.apply(weights_init_kaiming)

        self.classifier_agg = nn.Linear(self.in_planes, num_classes, bias=False)
        self.classifier_agg.apply(weights_init_classifier)

        # Training-only Domain Auxiliary Heads (discarded at inference)
        self.expert_bnnecks = nn.ModuleList()
        self.expert_classifiers = nn.ModuleList()
        if self.use_expert_heads:
            for d in range(self.num_domains):
                bn = nn.BatchNorm1d(self.in_planes)
                bn.bias.requires_grad_(False)
                bn.apply(weights_init_kaiming)
                self.expert_bnnecks.append(bn)

                clf = nn.Linear(self.in_planes, self.domain_num_classes[d], bias=False)
                clf.apply(weights_init_classifier)
                self.expert_classifiers.append(clf)

        infer_params = sum(
            p.numel() for n, p in self.named_parameters()
            if not n.startswith('classifier_')
            and not n.startswith('expert_')
            and '.domain_clf.' not in n
        )
        total_params = sum(p.numel() for p in self.parameters())
        tag = f"ViT-PRIDE(stride={stride_size}, mixstyle={use_mixstyle}, mode={in_layer4_mode}, experts={self.use_expert_heads})"
        print(f"[{tag}] Inference params: {infer_params/1e6:.2f}M | Total train params: {total_params/1e6:.2f}M")

    # Flag read by trainer.py: during Epoch 1 linear-probing warmup, keep entire ViT+TokenDIDN frozen
    # so domain_clf never gets a 1-epoch head start against a frozen backbone!
    freeze_didn_during_warmup = True

    def update_grl_alpha(self, current_iter, total_iters, freeze_iters=1193):
        if current_iter <= freeze_iters:
            alpha = 0.0
        else:
            eff_cur = current_iter - freeze_iters
            eff_tot = max(total_iters - freeze_iters, 1)
            progress = min(eff_cur / eff_tot, 1.0)
            alpha = dann_alpha_schedule(progress)
        for module in self.modules():
            if isinstance(module, DIDN):
                module.set_grl_alpha(alpha)
        return alpha

    def forward(self, x, domain_labels=None):
        f_inv = self.backbone(x)  # (B, 768)

        didn_outputs = []
        if self.training:
            for module in self.backbone.modules():
                if isinstance(module, DIDN) and module._aux is not None:
                    didn_outputs.append(module._aux)
                    module._aux = None

        if self.training:
            f_agg_bn = self.bottleneck_agg(f_inv)
            score_agg = self.classifier_agg(f_agg_bn)

            expert_outputs = []
            if self.use_expert_heads and domain_labels is not None:
                for d in range(self.num_domains):
                    mask = (domain_labels == d)
                    n_d = int(mask.sum().item())
                    if n_d > 1:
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
                'feat_before_bn': f_inv,
                'expert_outputs': expert_outputs,
                'didn_outputs': didn_outputs,
                'domain_labels': domain_labels,
            }
        else:
            if self.neck_feat == 'after':
                return self.bottleneck_agg(f_inv)
            return f_inv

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
        print(f"[BaselineViTDIDN] Loaded {loaded} trained parameters from {trained_path}")
