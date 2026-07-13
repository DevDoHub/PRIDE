"""Fine-tune DCH with conditional domain residual and alternating probe."""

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
from layers import make_loss_with_center_v2_xai_conditional
from main_v3_xai_subspace import (
    BASIS_ESTIMATION_BATCHES,
    PRETRAINED_DCH,
    estimate_source_domain_basis,
    load_dch_checkpoint,
)
from modeling import build_model
from modeling.xai_conditional import ConditionalDomainResidual
from solver import WarmupCosineAnnealingLR
from utils.env import seed_all_rng
from utils.logger import setup_logger


CONFIG_FILE = 'configs/multi_domain_dch_finetune_xai_conditional.yml'
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime('%Y%m%d-%H%M')
OUTPUT_DIR = f'./logs/v4_xai_conditional-{current_time}'


def configure_optimizers(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    generator_parameters = []
    probe_parameters = []
    for name, parameter in model.named_parameters():
        if name.startswith('embedding_disentangler.invariant_probe'):
            parameter.requires_grad_(True)
            probe_parameters.append(parameter)
        elif name.startswith((
                'embedding_disentangler.basis_raw',
                'embedding_disentangler.coefficient_net',
                'embedding_disentangler.domain_capture')):
            parameter.requires_grad_(True)
            generator_parameters.append(parameter)

    model.freeze_backbone_stats(True)
    model.freeze_reid_head_stats(True)
    generator_optimizer = torch.optim.AdamW(
        generator_parameters,
        lr=cfg.SOLVER.CONDITIONAL_GENERATOR_LR,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
    )
    probe_optimizer = torch.optim.AdamW(
        probe_parameters,
        lr=cfg.SOLVER.CONDITIONAL_PROBE_LR,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
    )
    return generator_optimizer, probe_optimizer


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
    if num_domains != 3:
        raise RuntimeError(f'Expected three source domains, got {num_domains}')

    model = build_model(
        cfg, num_classes, num_domains=num_domains,
        domain_num_classes=domain_num_classes
    )
    loaded, missing, unexpected = load_dch_checkpoint(model, PRETRAINED_DCH)
    logger.info(
        'Loaded pure DCH checkpoint: %d tensors, missing=%d, unexpected=%d',
        loaded, len(missing), len(unexpected)
    )

    device = torch.device(cfg.MODEL.DEVICE)
    model.to(device)
    rank = cfg.MODEL.CONDITIONAL_SUBSPACE_RANK
    basis, feature_mean = estimate_source_domain_basis(
        model, train_loader, num_domains, rank,
        BASIS_ESTIMATION_BATCHES, device, logger
    )
    model.set_embedding_disentangler(ConditionalDomainResidual(
        feature_dim=2048,
        rank=rank,
        num_domains=num_domains,
        initial_basis=basis,
        feature_mean=feature_mean,
        hidden_dim=cfg.MODEL.CONDITIONAL_HIDDEN_DIM,
        max_residual_ratio=cfg.MODEL.CONDITIONAL_MAX_RESIDUAL_RATIO,
    ))
    model.to(device)

    optimizer, probe_optimizer = configure_optimizers(model)
    trainable_generator = sum(
        p.numel() for group in optimizer.param_groups for p in group['params']
    )
    trainable_probe = sum(
        p.numel() for group in probe_optimizer.param_groups for p in group['params']
    )
    logger.info(
        'Trainable: generator=%.3fM, invariant_probe=%.3fM',
        trainable_generator / 1e6, trainable_probe / 1e6
    )

    loss_func, center_criterion = make_loss_with_center_v2_xai_conditional(
        cfg, num_classes, domain_num_classes
    )
    optimizer_center = torch.optim.SGD(
        center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR
    )
    max_iters = cfg.SOLVER.MAX_EPOCHS * len(train_loader)
    scheduler = WarmupCosineAnnealingLR(
        optimizer, max_iters=max_iters,
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
    )

    logger.info(
        'Starting conditional XAI: rank=%d, probe_steps=%d, epochs=%d',
        rank, cfg.SOLVER.CONDITIONAL_PROBE_STEPS, cfg.SOLVER.MAX_EPOCHS
    )
    do_train_v2(
        cfg, model, center_criterion,
        train_loader, val_loader,
        optimizer, optimizer_center,
        scheduler, loss_func,
        num_query, start_epoch=0,
        probe_optimizer=probe_optimizer,
        probe_steps=cfg.SOLVER.CONDITIONAL_PROBE_STEPS,
    )


if __name__ == '__main__':
    main()
