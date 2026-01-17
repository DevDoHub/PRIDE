#!/usr/bin/env python3
"""Demo script showing how to use modeling/cdvm.py components.

This script does not train a full ReID model. It demonstrates the
forward pass, loss computation for disentanglement terms and a simple
feature-level augmentation.
"""
import argparse
import torch
import torch.nn as nn
from modeling.cdvm import (
    GlobalLocalModule, DomainClassifier, CrossDomainSampler,
    compute_disentanglement_losses
)


def demo_run(batch_size=8, in_c=2048, H=1, W=1, num_domains=2, mid=256):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # simulate intermediate feature map: (N, C, H, W)
    F = torch.randn(batch_size, in_c, H, W).to(device)
    domain_ids = torch.randint(0, num_domains, (batch_size,), dtype=torch.long).to(device)

    gl = GlobalLocalModule(in_channels=in_c, mid_channels=mid, num_domains=num_domains).to(device)
    dcls = DomainClassifier(in_channels=mid, num_domains=num_domains).to(device)
    sampler = CrossDomainSampler(in_channels=mid, out_channels=mid).to(device)

    F_inv, F_spe = gl(F, domain_ids)
    L_ws, L_inv, L_spe = compute_disentanglement_losses(gl.global_branch, list(gl.local_branches), dcls, F_inv, F_spe, domain_ids, grl_lambda=1.0)

    # produce augmented features: use style sampled from other-domain samples in batch
    # simple strategy: for each sample pick a random style from batch (could be same domain)
    perm = torch.randperm(batch_size)
    style = F_spe[perm]
    aug = sampler(F_inv, style, alpha=0.8)

    print('Shapes: F_inv', F_inv.shape, 'F_spe', F_spe.shape, 'aug', aug.shape)
    print(f'L_ws={L_ws.item():.6f}, L_inv={L_inv.item():.6f}, L_spe={L_spe.item():.6f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--domains', type=int, default=2)
    args = parser.parse_args()
    demo_run(batch_size=args.batch, num_domains=args.domains)


if __name__ == '__main__':
    main()
