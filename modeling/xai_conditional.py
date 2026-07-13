"""Conditional low-rank domain residual with an alternating strong probe."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalDomainResidual(nn.Module):
    """Remove a sample-dependent domain residual from the ReID embedding.

    The residual always lies in an orthogonal low-rank basis, but its
    coefficients are predicted non-linearly for each image.  The ReID path
    receives only ``identity_features``.
    """

    def __init__(self, feature_dim, rank, num_domains, initial_basis,
                 feature_mean, hidden_dim=256, probe_hidden=256,
                 max_residual_ratio=0.20):
        super().__init__()
        if initial_basis.shape != (feature_dim, rank):
            raise ValueError(
                f'initial_basis must be {(feature_dim, rank)}, got '
                f'{tuple(initial_basis.shape)}'
            )
        self.feature_dim = feature_dim
        self.rank = rank
        self.num_domains = num_domains
        if not 0.0 < max_residual_ratio < 1.0:
            raise ValueError('max_residual_ratio must be in (0, 1)')
        self.max_residual_ratio = float(max_residual_ratio)

        with torch.cuda.amp.autocast(enabled=False):
            initial_basis = torch.linalg.qr(
                initial_basis.float(), mode='reduced'
            ).Q
        self.basis_raw = nn.Parameter(initial_basis.clone())
        self.register_buffer('basis_initial', initial_basis.clone())
        self.register_buffer('feature_mean', feature_mean.float().clone())
        # Fixed Johnson-Lindenstrauss sketch for tractable second-order
        # alignment.  It is a buffer and cannot learn to hide domain signals.
        self.sketch_dim = min(128, feature_dim)
        sketch = torch.randn(feature_dim, self.sketch_dim, dtype=torch.float32)
        sketch = torch.linalg.qr(sketch, mode='reduced').Q
        self.register_buffer('covariance_sketch', sketch)

        self.coefficient_net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank),
        )
        # Start close to the exact DCH baseline; the capture/removal objectives
        # must earn every removed component rather than deleting random ID axes.
        nn.init.normal_(self.coefficient_net[-1].weight, std=1e-4)
        nn.init.zeros_(self.coefficient_net[-1].bias)

        self.domain_capture = nn.Sequential(
            nn.Linear(rank, max(32, 4 * rank)),
            nn.GELU(),
            nn.Linear(max(32, 4 * rank), num_domains),
        )

        # This probe is optimized independently on detached identity features.
        # During the generator step its parameters are frozen, while gradients
        # still flow through it into the disentangler.
        self.invariant_probe = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, probe_hidden),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(probe_hidden, num_domains),
        )

    def orthogonal_basis(self):
        with torch.cuda.amp.autocast(enabled=False):
            return torch.linalg.qr(
                self.basis_raw.float(), mode='reduced'
            ).Q

    def set_probe_trainable(self, enabled):
        self.invariant_probe.train(enabled)
        for parameter in self.invariant_probe.parameters():
            parameter.requires_grad_(enabled)

    def probe_logits(self, identity_features):
        with torch.cuda.amp.autocast(enabled=False):
            return self.invariant_probe(identity_features.float())

    def forward(self, features):
        input_dtype = features.dtype
        with torch.cuda.amp.autocast(enabled=False):
            features_fp32 = features.float()
            centered = features_fp32 - self.feature_mean.float().view(1, -1)
            basis = self.orthogonal_basis()
            raw_domain_code = self.coefficient_net(centered)

            # With an orthonormal basis, ||code @ U'|| == ||code||.  Enforce a
            # per-sample hard trust region relative to the original feature.
            # At the boundary gradients can still rotate the residual, but can
            # no longer increase its destructive magnitude.
            raw_code_norm = raw_domain_code.norm(dim=1, keepdim=True)
            feature_norm = features_fp32.norm(dim=1, keepdim=True).clamp_min(1e-12)
            maximum_norm = self.max_residual_ratio * feature_norm
            residual_scale = torch.minimum(
                torch.ones_like(raw_code_norm),
                maximum_norm / raw_code_norm.clamp_min(1e-12)
            )
            domain_code = raw_domain_code * residual_scale
            domain_component = domain_code @ basis.t()
            identity_features = features_fp32 - domain_component
            # Capture supervision sees only the effective bounded code, so it
            # cannot succeed by making an unused latent arbitrarily large.
            domain_logits = self.domain_capture(domain_code)
            invariant_logits = self.invariant_probe(identity_features)
            identity_sketch = identity_features @ self.covariance_sketch.float()
            teacher_sketch = features_fp32.detach() @ self.covariance_sketch.float()

            residual_ratio = (
                domain_component.norm(dim=1).mean()
                / features_fp32.norm(dim=1).mean().clamp_min(1e-12)
            )
            cap_active_ratio = (residual_scale < 1.0).float().mean()

        return {
            'identity_features': identity_features.to(input_dtype),
            'domain_component': domain_component.to(input_dtype),
            'domain_code': domain_code,
            'domain_logits': domain_logits,
            'invariant_domain_logits': invariant_logits,
            'teacher_features': features.detach(),
            'identity_sketch': identity_sketch,
            'teacher_sketch': teacher_sketch,
            'residual_ratio': residual_ratio,
            'cap_active_ratio': cap_active_ratio,
        }


def uniform_domain_confusion_loss(logits):
    """KL(uniform || prediction), minimized only by uniform predictions."""
    log_probabilities = F.log_softmax(logits.float(), dim=1)
    return -log_probabilities.mean(dim=1).mean() - torch.log(
        logits.new_tensor(float(logits.size(1)))
    )


def domain_coral_loss(features, domain_labels):
    """Align per-domain covariance of a fixed low-dimensional feature sketch."""
    features = F.normalize(features.float(), dim=1)
    covariances = []
    for domain_id in domain_labels.unique(sorted=True):
        domain_features = features[domain_labels == domain_id]
        if domain_features.size(0) < 2:
            continue
        domain_features = domain_features - domain_features.mean(0, keepdim=True)
        covariances.append(
            domain_features.t() @ domain_features / (domain_features.size(0) - 1)
        )
    if len(covariances) < 2:
        return features.new_zeros(())
    mean_covariance = torch.stack(covariances).mean(0)
    return torch.stack([
        (covariance - mean_covariance).pow(2).mean()
        for covariance in covariances
    ]).mean()
