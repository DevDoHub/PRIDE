"""Image-level Fourier counterfactuals for source-only DG-ReID."""

import torch

from .xai_counterfactual import CounterfactualStyleDisentangler


class FourierCounterfactualDisentangler(CounterfactualStyleDisentangler):
    """Bounded disentangler paired with cross-domain low-frequency transfer."""

    counterfactual_mode = 'fourier'

    def __init__(self, *args, frequency_beta=0.08, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 < frequency_beta < 0.5:
            raise ValueError('frequency_beta must be in (0, 0.5)')
        self.frequency_beta = float(frequency_beta)
        # Fourier amplitude is mixed once, independent of the legacy
        # feature-MixStyle level count inherited by the base class.
        self.effective_style_strength = self.style_strength
        self.register_buffer(
            'pixel_mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'pixel_std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    @staticmethod
    def _cross_domain_permutation(domain_labels):
        indices = []
        for index in range(domain_labels.numel()):
            candidates = torch.nonzero(
                domain_labels != domain_labels[index], as_tuple=False
            ).flatten()
            if candidates.numel() == 0:
                raise ValueError('Fourier counterfactuals require at least two domains')
            choice = torch.randint(
                candidates.numel(), (1,), device=domain_labels.device
            )
            indices.append(candidates[choice])
        return torch.cat(indices)

    @torch.no_grad()
    def make_counterfactual_images(self, normalized_images, domain_labels,
                                   permutation=None):
        """Keep source phase/high frequencies; mix donor low-frequency amplitude."""
        input_dtype = normalized_images.dtype
        with torch.cuda.amp.autocast(enabled=False):
            images = (
                normalized_images.float() * self.pixel_std.float()
                + self.pixel_mean.float()
            ).clamp(0.0, 1.0)
            if permutation is None:
                permutation = self._cross_domain_permutation(domain_labels)
            else:
                permutation = permutation.to(domain_labels.device)
                if permutation.shape != domain_labels.shape:
                    raise ValueError('permutation shape must match domain_labels')
                if not torch.all(
                        domain_labels[permutation] != domain_labels):
                    raise ValueError('calibration permutation must be cross-domain')

            source_fft = torch.fft.fft2(images, dim=(-2, -1))
            source_amplitude = torch.abs(source_fft)
            source_phase = source_fft / source_amplitude.clamp_min(1e-12)

            shifted_source = torch.fft.fftshift(
                source_amplitude, dim=(-2, -1)
            )
            shifted_donor = shifted_source[permutation]
            height, width = images.shape[-2:]
            radius = max(1, int(min(height, width) * self.frequency_beta))
            center_h, center_w = height // 2, width // 2
            mask = torch.zeros_like(shifted_source)
            mask[..., center_h - radius:center_h + radius + 1,
                 center_w - radius:center_w + radius + 1] = 1.0

            mixed_low_frequency = (
                (1.0 - self.style_strength) * shifted_source
                + self.style_strength * shifted_donor
            )
            shifted_mixed = (
                shifted_source * (1.0 - mask)
                + mixed_low_frequency * mask
            )
            mixed_amplitude = torch.fft.ifftshift(
                shifted_mixed, dim=(-2, -1)
            )
            counterfactual = torch.fft.ifft2(
                mixed_amplitude * source_phase, dim=(-2, -1)
            ).real.clamp(0.0, 1.0)
            normalized_counterfactual = (
                counterfactual - self.pixel_mean.float()
            ) / self.pixel_std.float()

        return (
            normalized_counterfactual.to(input_dtype),
            domain_labels[permutation],
            permutation,
        )
