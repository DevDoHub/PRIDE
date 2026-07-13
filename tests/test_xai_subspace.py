import torch

from modeling.xai_subspace import (
    OrthogonalDomainDisentangler,
    domain_covariance_loss,
    relational_identity_loss,
)


def make_module(dim=16, rank=2, domains=3):
    basis = torch.randn(dim, rank)
    mean = torch.randn(dim)
    return OrthogonalDomainDisentangler(
        dim, rank, domains, basis, mean
    )


def test_subspace_decomposition_is_exact_and_orthogonal():
    torch.manual_seed(1)
    module = make_module()
    features = torch.randn(8, 16)
    output = module(features)
    identity = output['identity_features'].float()
    domain = output['domain_component'].float()
    basis = module.orthogonal_basis()

    assert torch.allclose(identity + domain, features, atol=1e-5)
    assert torch.allclose(
        (identity - module.feature_mean) @ basis,
        torch.zeros(8, 2), atol=1e-5
    )
    assert torch.allclose(
        basis.t() @ basis, torch.eye(2), atol=1e-5
    )


def test_losses_and_basis_receive_finite_gradients():
    torch.manual_seed(2)
    module = make_module()
    features = torch.randn(12, 16)
    domains = torch.tensor([0, 1, 2] * 4)
    output = module(features)

    loss = (
        torch.nn.functional.cross_entropy(output['domain_logits'], domains)
        + domain_covariance_loss(output['identity_features'], domains, 3)
        + relational_identity_loss(
            output['identity_features'], output['teacher_features']
        )
        + output['anchor_loss']
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert module.basis_raw.grad is not None
    assert torch.isfinite(module.basis_raw.grad).all()


def test_rank_eight_anchors_only_trusted_source_mean_directions():
    torch.manual_seed(3)
    module = make_module(dim=32, rank=8, domains=3)
    assert module.basis_anchor.shape == (32, 2)
    assert module.basis_initial.shape == (32, 8)
    assert module.anchor_loss().item() < 1e-5
    assert module.initial_subspace_distance().item() < 1e-5
    assert module.max_principal_angle_degrees().item() < 0.1


def test_diagnostics_keep_fp32_for_half_input():
    torch.manual_seed(4)
    module = make_module(dim=32, rank=8, domains=3)
    output = module(torch.randn(6, 32).half())
    assert output['identity_features'].dtype == torch.float16
    assert output['domain_code'].dtype == torch.float32
    assert output['subspace_shift'].dtype == torch.float32
    assert output['max_principal_angle'].dtype == torch.float32
