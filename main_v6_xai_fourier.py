"""Fine-tune DCH with cross-domain Fourier amplitude counterfactuals."""

import os
import sys
from datetime import datetime, timedelta, timezone

import torch
from torch.backends import cudnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_v2
from layers import make_loss_with_center_v2_xai_counterfactual
from main_v3_xai_subspace import (
    BASIS_ESTIMATION_BATCHES,
    PRETRAINED_DCH,
    estimate_source_domain_basis,
    load_dch_checkpoint,
)
from modeling import build_model
from modeling.xai_fourier import FourierCounterfactualDisentangler
from solver import WarmupCosineAnnealingLR
from utils.env import seed_all_rng
from utils.logger import setup_logger


CONFIG_FILE = 'configs/multi_domain_dch_finetune_xai_fourier.yml'
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime('%Y%m%d-%H%M')
OUTPUT_DIR = f'./logs/v6_xai_fourier-{current_time}'


@torch.no_grad()
def calibrate_fourier_intervention(model, module, train_loader, device, logger):
    """Choose beta/strength by frozen-DCH embedding shift, source-only."""
    model.eval()
    images, _, _, domains = next(iter(train_loader))
    desired_count = min(
        cfg.MODEL.FOURIER_CALIBRATION_SAMPLES, images.size(0)
    )
    per_domain = max(desired_count // int(domains.unique().numel()), 1)
    selected_indices = torch.cat([
        torch.nonzero(domains == domain_id, as_tuple=False).flatten()[:per_domain]
        for domain_id in domains.unique(sorted=True)
    ])
    images = images[selected_indices].to(device)
    domains = domains[selected_indices].to(device)
    sample_count = images.size(0)
    permutation = module._cross_domain_permutation(domains)

    original = model.gap(model.backbone(images)).flatten(1).float()
    original_norm = original.norm(dim=1).mean().clamp_min(1e-12)
    candidates = []
    beta_values = (0.01, 0.02, 0.03, 0.04, 0.06, 0.08)
    strength_values = (0.2, 0.4, 0.6, 0.8)

    original_beta = module.frequency_beta
    original_strength = module.style_strength
    for beta in beta_values:
        for strength in strength_values:
            module.frequency_beta = beta
            module.style_strength = strength
            counterfactual_images, _, _ = module.make_counterfactual_images(
                images, domains, permutation=permutation
            )
            counterfactual = model.gap(
                model.backbone(counterfactual_images)
            ).flatten(1).float()
            raw_shift = (
                (counterfactual - original).norm(dim=1).mean()
                / original_norm
            ).item()
            candidates.append((abs(
                raw_shift - cfg.MODEL.FOURIER_TARGET_RAW_SHIFT
            ), raw_shift, beta, strength))

    candidates.sort(key=lambda item: item[0])
    _, selected_shift, selected_beta, selected_strength = candidates[0]
    module.frequency_beta = selected_beta
    module.style_strength = selected_strength
    module.effective_style_strength = selected_strength
    logger.info(
        'Fourier calibration target=%.3f selected: beta=%.3f strength=%.2f '
        'raw_shift=%.3f (samples=%d)',
        cfg.MODEL.FOURIER_TARGET_RAW_SHIFT, selected_beta,
        selected_strength, selected_shift, sample_count
    )
    logger.info(
        'Fourier calibration nearest candidates: %s',
        [
            {'shift': round(shift, 3), 'beta': beta, 'strength': strength}
            for _, shift, beta, strength in candidates[:5]
        ]
    )
    if not 0.08 <= selected_shift <= 0.25:
        module.frequency_beta = original_beta
        module.style_strength = original_strength
        module.effective_style_strength = original_strength
        raise RuntimeError(
            f'Unable to calibrate a safe Fourier shift: nearest={selected_shift:.3f}'
        )
    return selected_beta, selected_strength, selected_shift


def configure_optimizer(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator_parameters = []
    for name, parameter in model.named_parameters():
        if name.startswith((
                'embedding_disentangler.basis_raw',
                'embedding_disentangler.coefficient_net',
                'embedding_disentangler.style_classifier')):
            parameter.requires_grad_(True)
            generator_parameters.append(parameter)
    model.freeze_backbone_stats(True)
    model.freeze_reid_head_stats(True)
    return torch.optim.AdamW(
        generator_parameters,
        lr=cfg.SOLVER.CF_GENERATOR_LR,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
    )


def main():
    cfg.merge_from_file(CONFIG_FILE)
    cfg.merge_from_list([
        'OUTPUT_DIR', OUTPUT_DIR,
        'MODEL.DEVICE_ID', "('0')",
    ])
    cfg.freeze()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger('reid_baseline', OUTPUT_DIR, 0)
    seed_all_rng(cfg.SEED)
    cudnn.benchmark = cfg.CUDNN_BENCHMARK

    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    model = build_model(
        cfg, num_classes, num_domains=num_domains,
        domain_num_classes=domain_num_classes
    )
    loaded, missing, unexpected = load_dch_checkpoint(model, PRETRAINED_DCH)
    logger.info(
        'Loaded DCH: %d tensors, missing=%d, unexpected=%d',
        loaded, len(missing), len(unexpected)
    )

    device = torch.device(cfg.MODEL.DEVICE)
    model.to(device)
    rank = cfg.MODEL.CONDITIONAL_SUBSPACE_RANK
    basis, feature_mean = estimate_source_domain_basis(
        model, train_loader, num_domains, rank,
        BASIS_ESTIMATION_BATCHES, device, logger
    )
    model.set_embedding_disentangler(FourierCounterfactualDisentangler(
        feature_dim=2048,
        rank=rank,
        num_domains=num_domains,
        initial_basis=basis,
        feature_mean=feature_mean,
        hidden_dim=cfg.MODEL.CONDITIONAL_HIDDEN_DIM,
        max_residual_ratio=cfg.MODEL.CONDITIONAL_MAX_RESIDUAL_RATIO,
        style_strength=cfg.MODEL.COUNTERFACTUAL_STYLE_STRENGTH,
        style_levels=1,
        frequency_beta=cfg.MODEL.FOURIER_BETA,
    ))
    model.to(device)
    selected_beta, selected_strength, selected_shift = \
        calibrate_fourier_intervention(
            model, model.embedding_disentangler,
            train_loader, device, logger
        )
    optimizer = configure_optimizer(model)

    loss_func, center_criterion = make_loss_with_center_v2_xai_counterfactual(
        cfg, num_classes, domain_num_classes
    )
    optimizer_center = torch.optim.SGD(
        center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR
    )
    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_iters=cfg.SOLVER.MAX_EPOCHS * len(train_loader),
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
    )
    logger.info(
        'Starting Fourier XAI: beta=%.3f strength=%.2f rank=%d',
        selected_beta, selected_strength, rank
    )
    do_train_v2(
        cfg, model, center_criterion,
        train_loader, val_loader,
        optimizer, optimizer_center,
        scheduler, loss_func,
        num_query, start_epoch=0,
    )


if __name__ == '__main__':
    main()
