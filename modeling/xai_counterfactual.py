"""Counterfactual cross-domain-style disentanglement for DG-ReID."""

import torch
import torch.nn as nn


class CounterfactualStyleDisentangler(nn.Module):
    """Explain cross-domain style changes with a bounded low-rank residual."""

    requires_counterfactual = True

    def __init__(self, feature_dim, rank, num_domains, initial_basis,
                 feature_mean, hidden_dim=256, max_residual_ratio=0.20,
                 style_strength=0.8, style_levels=2):
        super().__init__()
        if initial_basis.shape != (feature_dim, rank):
            raise ValueError(
                f'initial_basis must be {(feature_dim, rank)}, got '
                f'{tuple(initial_basis.shape)}'
            )
        if not 0.0 < max_residual_ratio < 1.0:
            raise ValueError('max_residual_ratio must be in (0, 1)')
        if not 0.0 < style_strength <= 1.0:
            raise ValueError('style_strength must be in (0, 1]')

        self.feature_dim = feature_dim
        self.rank = rank
        self.num_domains = num_domains
        self.max_residual_ratio = float(max_residual_ratio)
        self.style_strength = float(style_strength)
        if style_levels < 1:
            raise ValueError('style_levels must be >= 1')
        self.style_levels = int(style_levels)
        self.effective_style_strength = 1.0 - (
            1.0 - self.style_strength
        ) ** self.style_levels

        with torch.cuda.amp.autocast(enabled=False):
            initial_basis = torch.linalg.qr(
                initial_basis.float(), mode='reduced'
            ).Q
        self.basis_raw = nn.Parameter(initial_basis.clone())
        self.register_buffer('basis_initial', initial_basis.clone())
        self.register_buffer('feature_mean', feature_mean.float().clone())

        self.coefficient_net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank),
        )
        nn.init.normal_(self.coefficient_net[-1].weight, std=1e-4)
        nn.init.zeros_(self.coefficient_net[-1].bias)

        capture_hidden = max(32, 4 * rank)
        self.style_classifier = nn.Sequential(
            nn.Linear(rank, capture_hidden),
            nn.GELU(),
            nn.Linear(capture_hidden, num_domains),
        )

    def orthogonal_basis(self):
        with torch.cuda.amp.autocast(enabled=False):
            return torch.linalg.qr(
                self.basis_raw.float(), mode='reduced'
            ).Q

    def forward(self, features):
        input_dtype = features.dtype
        with torch.cuda.amp.autocast(enabled=False):
            features_fp32 = features.float()
            centered = features_fp32 - self.feature_mean.float().view(1, -1)
            basis = self.orthogonal_basis()
            raw_code = self.coefficient_net(centered)

            raw_norm = raw_code.norm(dim=1, keepdim=True)
            feature_norm = features_fp32.norm(
                dim=1, keepdim=True
            ).clamp_min(1e-12)
            maximum_norm = self.max_residual_ratio * feature_norm
            scale = torch.minimum(
                torch.ones_like(raw_norm),
                maximum_norm / raw_norm.clamp_min(1e-12)
            )
            effective_code = raw_code * scale
            domain_component = effective_code @ basis.t()
            identity_features = features_fp32 - domain_component
            style_logits = self.style_classifier(effective_code)

        return {
            'identity_features': identity_features.to(input_dtype),
            'domain_component': domain_component.to(input_dtype),
            'domain_code': effective_code,
            'domain_logits': style_logits,
            'teacher_features': features.detach(),
            'residual_ratio': (
                domain_component.norm(dim=1).mean()
                / features_fp32.norm(dim=1).mean().clamp_min(1e-12)
            ),
            'cap_active_ratio': (scale < 1.0).float().mean(),
        }


def soft_style_cross_entropy(logits, original_domains, donor_domains,
                             donor_strength):
    """Cross entropy for the exact original/donor statistic mixture."""
    num_domains = logits.size(1)
    original = torch.nn.functional.one_hot(
        original_domains, num_classes=num_domains
    ).float()
    donor = torch.nn.functional.one_hot(
        donor_domains, num_classes=num_domains
    ).float()
    target = (1.0 - donor_strength) * original + donor_strength * donor
    return -(target * torch.nn.functional.log_softmax(
        logits.float(), dim=1
    )).sum(dim=1).mean()
