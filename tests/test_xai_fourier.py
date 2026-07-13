import torch

from modeling.xai_fourier import FourierCounterfactualDisentangler


def make_module(dim=32, rank=8):
    torch.manual_seed(30)
    return FourierCounterfactualDisentangler(
        feature_dim=dim,
        rank=rank,
        num_domains=3,
        initial_basis=torch.randn(dim, rank),
        feature_mean=torch.zeros(dim),
        hidden_dim=16,
        max_residual_ratio=0.2,
        style_strength=0.8,
        style_levels=1,
        frequency_beta=0.08,
    )


def shifted_amplitude(images):
    return torch.fft.fftshift(
        torch.abs(torch.fft.fft2(images, dim=(-2, -1))), dim=(-2, -1)
    )


def test_fourier_counterfactual_uses_other_domain_and_moves_low_frequency():
    module = make_module()
    torch.manual_seed(31)
    pixels = 0.2 + 0.6 * torch.rand(12, 3, 64, 32)
    domains = torch.tensor([0] * 4 + [1] * 4 + [2] * 4)
    normalized = (pixels - module.pixel_mean) / module.pixel_std
    output, donor_domains, donor_indices = module.make_counterfactual_images(
        normalized, domains
    )
    repeated, repeated_domains, repeated_indices = \
        module.make_counterfactual_images(
            normalized, domains, permutation=donor_indices
        )
    output_pixels = (output.float() * module.pixel_std + module.pixel_mean).clamp(0, 1)

    assert output.shape == normalized.shape
    assert torch.isfinite(output).all()
    assert torch.all(donor_domains != domains)
    assert torch.equal(donor_domains, domains[donor_indices])
    assert torch.equal(repeated_indices, donor_indices)
    assert torch.equal(repeated_domains, donor_domains)
    assert torch.allclose(repeated, output)

    source_amp = shifted_amplitude(pixels)
    donor_amp = source_amp[donor_indices]
    output_amp = shifted_amplitude(output_pixels)
    radius = max(1, int(min(pixels.shape[-2:]) * module.frequency_beta))
    h, w = pixels.shape[-2:]
    region = (..., slice(h // 2 - radius, h // 2 + radius + 1),
              slice(w // 2 - radius, w // 2 + radius + 1))
    source_distance = (source_amp[region] - donor_amp[region]).abs().mean()
    output_distance = (output_amp[region] - donor_amp[region]).abs().mean()
    assert output_distance < source_distance


def test_fourier_disentangler_still_obeys_embedding_residual_cap():
    module = make_module()
    with torch.no_grad():
        module.coefficient_net[-1].weight.fill_(4.0)
        module.coefficient_net[-1].bias.fill_(4.0)
    features = torch.randn(12, 32)
    output = module(features)
    assert torch.all(
        output['domain_component'].float().norm(dim=1)
        <= 0.2 * features.norm(dim=1) + 1e-5
    )
