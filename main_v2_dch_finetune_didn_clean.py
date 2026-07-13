"""Strict source-only DCH -> DIDN-only fine-tuning.

Differences from the exploratory entry point:
  * no ETA gate and no offline target-derived statistics;
  * frozen stem/layer1-3 parameters and BN running buffers;
  * trainable layer4 DIDN + original BNNecks;
  * Market evaluation only at the final epoch.
"""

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
from layers import make_loss_with_center_v2_dch
from main_v2_dch_finetune_didn import (
    PRETRAINED_DCH,
    freeze_except_layer4,
    load_dch_weights_into_didn_model,
)
from modeling import build_model
from modeling.didn import BottleneckDIDN
from solver import make_optimizer_with_center, WarmupCosineAnnealingLR
from utils.env import seed_all_rng
from utils.logger import setup_logger


CONFIG_FILE = 'configs/multi_domain_dch_finetune_didn_clean.yml'
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime('%Y%m%d-%H%M')
OUTPUT_DIR = f'./logs/v2_dch_finetune_didn_clean-{current_time}'


def assert_clean_didn(model):
    blocks = [
        module for module in model.backbone.layer4.modules()
        if isinstance(module, BottleneckDIDN)
    ]
    if len(blocks) != 3:
        raise RuntimeError(f'Expected 3 DIDN blocks, found {len(blocks)}')
    if any(block.eta_gate is not None for block in blocks):
        raise RuntimeError('Clean DIDN must not contain ETA gates')
    eta_parameters = [
        name for name, _ in model.named_parameters() if 'eta_gate' in name
    ]
    if eta_parameters:
        raise RuntimeError(f'Unexpected ETA parameters: {eta_parameters[:3]}')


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
    assert_clean_didn(model)
    load_dch_weights_into_didn_model(model, PRETRAINED_DCH)
    freeze_except_layer4(model)
    model.freeze_early_backbone_stats(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        'Clean DIDN-only: ETA disabled, early BN frozen, trainable=%.3fM',
        trainable / 1e6
    )
    logger.info(
        'Strict DG evaluation: Market only at epoch %d', cfg.SOLVER.MAX_EPOCHS
    )

    loss_func, center_criterion = make_loss_with_center_v2_dch(
        cfg, num_classes, domain_num_classes
    )
    optimizer, optimizer_center = make_optimizer_with_center(
        cfg, model, center_criterion
    )
    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_iters=cfg.SOLVER.MAX_EPOCHS * len(train_loader),
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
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

