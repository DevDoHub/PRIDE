"""Source-only orthogonal domain-subspace disentanglement.

The ReID head receives only the orthogonal complement of the estimated domain
subspace.  Unlike a scalar channel gate, the removed component cannot be
re-opened by the downstream ReID head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrthogonalDomainDisentangler(nn.Module):
    """Split an embedding into orthogonal identity and domain components."""

    def __init__(self, feature_dim, rank, num_domains, initial_basis,
                 feature_mean, anchor_rank=None):
        super().__init__()
        if initial_basis.shape != (feature_dim, rank):
            raise ValueError(
                f"initial_basis must be {(feature_dim, rank)}, got "
                f"{tuple(initial_basis.shape)}"
            )
        if feature_mean.shape != (feature_dim,):
            raise ValueError(
                f"feature_mean must be {(feature_dim,)}, got "
                f"{tuple(feature_mean.shape)}"
            )

        initial_basis = torch.linalg.qr(
            initial_basis.float(), mode='reduced'
        ).Q
        self.feature_dim = feature_dim
        self.rank = rank
        self.num_domains = num_domains
        self.anchor_rank = (
            min(rank, num_domains - 1) if anchor_rank is None else anchor_rank
        )
        if not 1 <= self.anchor_rank <= rank:
            raise ValueError('anchor_rank must be in [1, rank]')
        self.basis_raw = nn.Parameter(initial_basis.clone())
        # Only source-domain mean directions are anchored.  Exploratory
        # directions (rank > domains-1) remain free to discover higher-order
        # domain variation.
        self.register_buffer(
            'basis_anchor', initial_basis[:, :self.anchor_rank].clone()
        )
        self.register_buffer('basis_initial', initial_basis.clone())
        self.register_buffer('feature_mean', feature_mean.float().clone())

        hidden_dim = max(16, 4 * rank)
        self.domain_classifier = nn.Sequential(
            nn.LayerNorm(rank),
            nn.Linear(rank, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_domains),
        )

    def orthogonal_basis(self):
        # QR is deliberately part of the graph: the learned subspace remains
        # orthogonal at every iteration, not merely through a soft penalty.
        # PyTorch 1.13 CUDA QR/SVD kernels do not support Half.  Explicitly
        # disable AMP for all subspace linear algebra.
        with torch.cuda.amp.autocast(enabled=False):
            return torch.linalg.qr(
                self.basis_raw.float(), mode='reduced'
            ).Q

    def forward(self, features):
        input_dtype = features.dtype
        with torch.cuda.amp.autocast(enabled=False):
            features_fp32 = features.float()
            basis = self.orthogonal_basis()
            centered = features_fp32 - self.feature_mean.float().view(1, -1)

            domain_code = centered @ basis
            domain_component = domain_code @ basis.t()
            identity_features = features_fp32 - domain_component
            domain_logits = self.domain_classifier(domain_code)

        return {
            'identity_features': identity_features.to(input_dtype),
            'domain_component': domain_component.to(input_dtype),
            'domain_code': domain_code,
            'domain_logits': domain_logits,
            'teacher_features': features.detach(),
            'anchor_loss': self.anchor_loss(),
            'subspace_shift': self.initial_subspace_distance(),
            'max_principal_angle': self.max_principal_angle_degrees(),
        }

    def anchor_loss(self):
        """Distance between projection matrices without forming C x C maps."""
        with torch.cuda.amp.autocast(enabled=False):
            basis = self.orthogonal_basis()
            overlap_sq = (
                basis.t() @ self.basis_anchor.float()
            ).pow(2).sum()
        # Zero whenever the learned rank-r space still contains all trusted
        # source-mean directions; the other r-anchor_rank directions are free.
        return (1.0 - overlap_sq / self.anchor_rank).clamp_min(0.0)

    @torch.no_grad()
    def initial_subspace_distance(self):
        """Normalized distance from the complete rank-r initialization."""
        with torch.cuda.amp.autocast(enabled=False):
            basis = self.orthogonal_basis()
            overlap_sq = (
                basis.t() @ self.basis_initial.float()
            ).pow(2).sum()
        return ((2.0 * self.rank - 2.0 * overlap_sq) / self.rank).clamp_min(0.0)

    @torch.no_grad()
    def max_principal_angle_degrees(self):
        with torch.cuda.amp.autocast(enabled=False):
            basis = self.orthogonal_basis()
            overlap = basis.t() @ self.basis_initial.float()
            cosines = torch.linalg.svdvals(overlap.float())
            min_cosine = cosines.clamp(0.0, 1.0).min()
            return torch.rad2deg(torch.acos(min_cosine))


def domain_covariance_loss(features, domain_labels, num_domains):
    """Classifier-free linear dependence between features and domain labels."""
    features = F.normalize(features.float(), dim=1)
    domains = F.one_hot(
        domain_labels, num_classes=num_domains
    ).float()
    features = features - features.mean(dim=0, keepdim=True)
    domains = domains - domains.mean(dim=0, keepdim=True)
    covariance = features.t() @ domains / max(features.size(0) - 1, 1)
    return covariance.pow(2).sum()


def relational_identity_loss(identity_features, teacher_features):
    """Preserve the baseline model's pairwise retrieval geometry."""
    identity_features = F.normalize(identity_features.float(), dim=1)
    teacher_features = F.normalize(teacher_features.detach().float(), dim=1)
    student_sim = identity_features @ identity_features.t()
    teacher_sim = teacher_features @ teacher_features.t()

    batch_size = identity_features.size(0)
    if batch_size < 2:
        return student_sim.new_zeros(())
    mask = ~torch.eye(batch_size, dtype=torch.bool, device=student_sim.device)
    return F.smooth_l1_loss(student_sim[mask], teacher_sim[mask])
