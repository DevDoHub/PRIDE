"""
ViT-based ReID model.

Phase 0: Simple CLIP ViT-B/16 fine-tune (global classifier, no domain prompts)
Phase 1: + Domain Prompts (domain-specific conditioning via learnable tokens)
"""

import torch.nn as nn

from .backbones.vit import build_vit


def weights_init_kaiming(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.BatchNorm1d):
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class BaselineViT(nn.Module):
    """ViT ReID Model.

    Phase 0: CLIP ViT-B/16 → [CLS] 768-dim → BNNeck → classifier (global IDs)
             No domain prompts, no multi-expert. Single forward pass.

    Phase 1: + Domain prompts for domain-specific conditioning (TBD)
    """

    def __init__(self, num_classes, pretrain_path, neck, neck_feat,
                 num_domains=3, domain_num_classes=None):
        super().__init__()
        self.neck_feat = neck_feat          # 'before' or 'after'
        self.num_classes = num_classes
        self.num_domains = num_domains

        # ViT-B/16 backbone
        self.vit = build_vit(pretrain_path)
        self.feat_dim = self.vit.output_dim  # 768

        # BNNeck (same role as in CNN Baseline)
        self.bottleneck = nn.BatchNorm1d(self.feat_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        # Global classifier (all source domain IDs)
        self.classifier = nn.Linear(self.feat_dim, num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

    def forward(self, x, domain_label=None, is_train=True):
        """
        Args:
            x: [B, 3, H, W] images
            domain_label: [B] domain IDs (unused in Phase 0, kept for interface compat)
            is_train: training vs inference mode

        Returns:
            Training: dict with score/feat keys (compatible with existing trainer)
            Inference: feature tensor [B, feat_dim]
        """
        # ViT forward → [CLS] features
        feat = self.vit(x)                    # [B, 768]
        feat_bn = self.bottleneck(feat)       # [B, 768]

        if is_train:
            score = self.classifier(feat_bn)  # [B, num_classes]

            # Return format compatible with existing trainer interface
            return {
                'score_expert': score,        # used by trainer for logging; loss ignores
                'score_final': None,          # no F_final in ViT Phase 0
                'score_agg': score,           # used by loss and accuracy
                'feat_expert': feat_bn,
                'feat_final': None,
                'feat_agg': feat_bn,
                'feat_expert_before_bn': feat,
                'feat_final_before_bn': None,
                'feat_agg_before_bn': feat,
            }
        else:
            # Inference: return features for ReID matching
            if self.neck_feat == 'after':
                return feat_bn
            else:
                return feat
