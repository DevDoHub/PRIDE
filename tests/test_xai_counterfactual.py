import torch
import torch.nn.functional as F

from modeling.baseline_v2_dch import MixStyle
from modeling.xai_counterfactual import (
    CounterfactualStyleDisentangler,
    soft_style_cross_entropy,
)


def make_module(dim=32, rank=8, domains=3):
    torch.manual_seed(20)
    return CounterfactualStyleDisentangler(
        feature_dim=dim,
        rank=rank,
        num_domains=domains,
        initial_basis=torch.randn(dim, rank),
        feature_mean=torch.randn(dim),
        hidden_dim=16,
        max_residual_ratio=0.20,
        style_strength=0.80,
    )


def test_cross_domain_mixstyle_never_uses_same_domain_donor():
    torch.manual_seed(21)
    mixstyle = MixStyle()
    features = torch.randn(12, 16, 8, 4)
    domains = torch.tensor([0] * 4 + [1] * 4 + [2] * 4)
    counterfactual, donor_domains, donor_indices = mixstyle.cross_domain(
        features, domains, strength=0.8
    )
    assert counterfactual.shape == features.shape
    assert torch.all(donor_domains != domains)
    assert torch.equal(donor_domains, domains[donor_indices])

    original_mu = features.mean(dim=[2, 3])
    donor_mu = original_mu[donor_indices]
    expected_mu = 0.2 * original_mu + 0.8 * donor_mu
    actual_mu = counterfactual.mean(dim=[2, 3])
    assert torch.allclose(actual_mu, expected_mu, atol=1e-5)

    second_level = torch.randn_like(features)
    second_mixed = mixstyle.apply_donor(
        second_level, features, donor_indices, strength=0.8
    )
    second_expected_mu = (
        0.2 * second_level.mean(dim=[2, 3]) + 0.8 * donor_mu
    )
    assert torch.allclose(
        second_mixed.mean(dim=[2, 3]), second_expected_mu, atol=1e-5
    )


def test_counterfactual_disentangler_reconstructs_and_obeys_cap():
    module = make_module()
    with torch.no_grad():
        module.coefficient_net[-1].weight.fill_(3.0)
        module.coefficient_net[-1].bias.fill_(3.0)
    features = torch.randn(12, 32)
    output = module(features)
    reconstructed = (
        output['identity_features'].float()
        + output['domain_component'].float()
    )
    assert torch.allclose(reconstructed, features, atol=1e-5)
    assert torch.all(
        output['domain_component'].float().norm(dim=1)
        <= 0.20 * features.norm(dim=1) + 1e-5
    )


def test_paired_objectives_reach_generator_parameters():
    module = make_module()
    original_features = torch.randn(12, 32)
    counterfactual_features = original_features + 0.2 * torch.randn(12, 32)
    original = module(original_features)
    counterfactual = module(counterfactual_features)
    domains = torch.tensor([0, 1, 2] * 4)
    donors = torch.tensor([1, 2, 0] * 4)

    identity_consistency = 1.0 - F.cosine_similarity(
        original['identity_features'].float(),
        counterfactual['identity_features'].float(), dim=1
    ).mean()
    style_loss = (
        F.cross_entropy(original['domain_logits'], domains)
        + soft_style_cross_entropy(
            counterfactual['domain_logits'], domains, donors, 0.8
        )
    )
    delta_loss = F.smooth_l1_loss(
        counterfactual['domain_component'] - original['domain_component'],
        counterfactual_features - original_features,
    )
    loss = identity_consistency + style_loss + delta_loss
    loss.backward()

    assert module.basis_raw.grad is not None
    assert torch.isfinite(module.basis_raw.grad).all()
    assert any(p.grad is not None for p in module.coefficient_net.parameters())
