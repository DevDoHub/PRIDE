# coding: utf-8
"""
Minimal implementation of core components described in the CDVM paper:
- Gradient Reversal Layer (GRL)
- Domain classifier
- Global-Local disentanglement module
- Disentanglement losses: ws / inv / spe
- Simple cross-domain variation sampler (feature-level)

This is an illustrative, lightweight implementation meant for inspection
and experimentation rather than production training.
"""
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd=1.0):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg().mul(ctx.lambd), None


def grad_reverse(x, lambd=1.0):
    return GradientReversalFunction.apply(x, lambd)


class DomainClassifier(nn.Module):
    """Small domain classifier used for inv/spe losses.

    Input: feature vector (N, C) or feature map (N, C, H, W).
    Output: logits over K domains.
    """
    def __init__(self, in_channels, num_domains, mid=256):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, num_domains)
        )

    def forward(self, x):
        # accept (N,C,H,W) or (N,C)
        if x.dim() == 4:
            x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)


class GlobalLocalModule(nn.Module):
    """Global-local disentanglement module.

    Given an intermediate feature map F (N, C, H, W), returns:
      - F_inv: feature map from the global branch
      - F_spe_k: per-domain feature map from local branch for domain k

    The local branches are stored in a ModuleList and selected based on a domain id.
    """
    def __init__(self, in_channels, mid_channels, num_domains):
        super().__init__()
        self.num_domains = num_domains
        # lightweight 1x1 convs to project features
        self.global_branch = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.local_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, 1),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True)
            ) for _ in range(num_domains)
        ])

    def forward(self, F, domain_ids: torch.Tensor):
        """
        F: (N, C, H, W)
        domain_ids: (N,) long tensor in [0, num_domains-1]
        returns: F_inv (N, mid, H, W), F_spe (N, mid, H, W)
        where F_spe is the local-branch output chosen per-sample.
        """
        F_inv = self.global_branch(F)
        # build F_spe by selecting per-sample local branch
        out = torch.zeros_like(F_inv)
        for k in range(self.num_domains):
            mask = (domain_ids == k)
            if mask.any():
                sel = F[mask]
                out[mask] = self.local_branches[k](sel)
        return F_inv, out


def ws_param_discrepancy(global_module: nn.Module, local_modules: List[nn.Module]):
    """Compute parameter-space cosine similarity between global and locals.

    We flatten parameters and compute cosine similarity averaged across layers.
    Lower similarity => more discrepancy. Return positive scalar loss to minimize
    (we can use the mean cosine value as L_ws).
    """
    def flatten_params(m: nn.Module):
        return torch.cat([p.view(-1) for p in m.parameters() if p is not None])

    g = flatten_params(global_module)
    if g.numel() == 0:
        return torch.tensor(0.0, device=next(global_module.parameters()).device)
    loss = 0.0
    for lm in local_modules:
        l = flatten_params(lm)
        if l.numel() == 0:
            continue
        # pad shorter to match (not expected frequently)
        if g.numel() != l.numel():
            m = min(g.numel(), l.numel())
            gg = g[:m]
            ll = l[:m]
        else:
            gg = g
            ll = l
        cos = F.cosine_similarity(gg, ll, dim=0)
        loss = loss + cos
    loss = loss / max(1, len(local_modules))
    return loss


class CrossDomainSampler(nn.Module):
    """Simple feature-level sampler to produce augmented representations.

    Given global feature vectors and a pool of style vectors (local outputs),
    synthesize augmented features via additive / affine combination.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, global_feat, style_feat, alpha=1.0):
        """
        global_feat: (N, Cg) or (N, Cg, H, W)
        style_feat: (N, Cs) or (N, Cs, H, W) -- assumed pooled to vectors
        returns augmented feature vector (N, out_channels)
        """
        # convert maps to vectors if needed
        if global_feat.dim() == 4:
            global_vec = F.adaptive_avg_pool2d(global_feat, 1).view(global_feat.size(0), -1)
        else:
            global_vec = global_feat
        if style_feat.dim() == 4:
            style_vec = F.adaptive_avg_pool2d(style_feat, 1).view(style_feat.size(0), -1)
        else:
            style_vec = style_feat

        mixed = global_vec + alpha * style_vec
        return self.proj(mixed)


def compute_disentanglement_losses(global_module: nn.Module,
                                   local_modules: List[nn.Module],
                                   domain_classifier: nn.Module,
                                   F_inv, F_spe, domain_ids, grl_lambda=1.0):
    """Compute L_ws, L_inv, L_spe as described in paper.

    - L_ws: parameter-space cosine similarity between global and local parameters.
    - L_inv: domain classifier loss on F_inv with GRL applied (so global tries to fool).
    - L_spe: domain classifier loss on F_spe (local tries to maximize domain predictability).
    """
    device = F_inv.device
    # L_ws: we want to maximize discrepancy -> use cosine similarity as term to minimize
    L_ws = ws_param_discrepancy(global_module, local_modules)

    # L_inv: apply GRL to F_inv, then domain classifier + CE
    grl_feat = grad_reverse(F_inv, grl_lambda)
    logits_inv = domain_classifier(grl_feat)
    L_inv = F.cross_entropy(logits_inv, domain_ids.to(device))

    # L_spe: domain classifier on F_spe (no GRL)
    logits_spe = domain_classifier(F_spe)
    L_spe = F.cross_entropy(logits_spe, domain_ids.to(device))

    return L_ws, L_inv, L_spe


__all__ = [
    'GradientReversalFunction', 'grad_reverse', 'DomainClassifier',
    'GlobalLocalModule', 'ws_param_discrepancy', 'CrossDomainSampler',
    'compute_disentanglement_losses'
]
