import torch
import torch.nn.functional as F

from modeling.xai_conditional import (
    ConditionalDomainResidual,
    domain_coral_loss,
    uniform_domain_confusion_loss,
)


def make_module(dim=32, rank=8, domains=3):
    torch.manual_seed(10)
    return ConditionalDomainResidual(
        feature_dim=dim,
        rank=rank,
        num_domains=domains,
        initial_basis=torch.randn(dim, rank),
        feature_mean=torch.randn(dim),
        hidden_dim=16,
        probe_hidden=16,
    )


def test_conditional_residual_reconstructs_input():
    module = make_module()
    features = torch.randn(12, 32)
    output = module(features)
    reconstructed = (
        output['identity_features'].float()
        + output['domain_component'].float()
    )
    assert torch.allclose(reconstructed, features, atol=1e-5)
    assert output['domain_code'].shape == (12, 8)
    assert output['identity_sketch'].shape == (12, module.sketch_dim)


def test_probe_step_is_isolated_from_generator():
    module = make_module()
    features = torch.randn(12, 32)
    domains = torch.tensor([0, 1, 2] * 4)
    output = module(features)

    module.zero_grad()
    probe_loss = F.cross_entropy(
        module.probe_logits(output['identity_features'].detach()), domains
    )
    probe_loss.backward()
    assert any(p.grad is not None for p in module.invariant_probe.parameters())
    assert all(p.grad is None for p in module.coefficient_net.parameters())
    assert module.basis_raw.grad is None


def test_generator_confuses_frozen_probe_and_keeps_probe_grad_free():
    module = make_module()
    features = torch.randn(12, 32)
    domains = torch.tensor([0, 1, 2] * 4)
    output = module(features)

    module.zero_grad()
    module.set_probe_trainable(False)
    invariant_logits = module.probe_logits(output['identity_features'])
    loss = (
        uniform_domain_confusion_loss(invariant_logits)
        + F.cross_entropy(output['domain_logits'], domains)
        + domain_coral_loss(output['identity_sketch'], domains)
    )
    loss.backward()

    assert any(p.grad is not None for p in module.coefficient_net.parameters())
    assert all(p.grad is None for p in module.invariant_probe.parameters())
    assert torch.isfinite(loss)


def test_residual_hard_cap_cannot_be_exceeded():
    module = make_module()
    with torch.no_grad():
        module.coefficient_net[-1].weight.fill_(5.0)
        module.coefficient_net[-1].bias.fill_(5.0)
    features = torch.randn(12, 32)
    output = module(features)
    residual_norm = output['domain_component'].float().norm(dim=1)
    feature_norm = features.norm(dim=1)
    assert torch.all(
        residual_norm <= module.max_residual_ratio * feature_norm + 1e-5
    )
    assert output['cap_active_ratio'].item() > 0.99
