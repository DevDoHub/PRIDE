"""Source-only Clean-DIDN + ETA fine-tuning, evaluated every epoch.

This keeps the successful Clean-DIDN protocol (frozen stem/layer1-3
parameters and BN buffers), adds ETA gates initialized only from source-domain
statistics, and evaluates Market after every epoch for exploratory comparison.
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone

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


CONFIG_FILE = 'configs/multi_domain_dch_finetune_didn_clean_eta.yml'
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime('%Y%m%d-%H%M')
OUTPUT_DIR = f'./logs/v2_dch_finetune_didn_clean_eta-{current_time}'


def validate_source_only_eta_stats(stats_dir):
    """Reject missing/incomplete ETA stats and any stats containing Market."""
    metadata_path = os.path.join(stats_dir, 'metadata.json')
    if not os.path.isfile(metadata_path):
        raise RuntimeError(
            'Missing source-only ETA metadata: {}\n'
            'Generate it first with:\n'
            '  python analysis_scripts/norm_disc_all_block.py '
            '--source-only --layer4-only '
            '--image-height 256 --image-width 128 '
            '--weight-path {} --out-dir {}'.format(
                metadata_path, PRETRAINED_DCH, stats_dir
            )
        )

    with open(metadata_path) as f:
        metadata = json.load(f)
    if not metadata.get('source_only', False):
        raise RuntimeError(
            'ETA statistics are not source-only; refusing target leakage: {}'.format(
                metadata_path
            )
        )
    if int(metadata.get('num_domains', -1)) != 3:
        raise RuntimeError(
            'Expected three source domains in ETA metadata, got {}'.format(
                metadata.get('num_domains')
            )
        )
    if metadata.get('split_protocol') != 'source_train_only':
        raise RuntimeError(
            'ETA statistics must use source training splits, got {}'.format(
                metadata.get('split_protocol')
            )
        )
    expected_weight = os.path.abspath(PRETRAINED_DCH)
    actual_weight = os.path.abspath(metadata.get('weight_path', ''))
    if actual_weight != expected_weight:
        raise RuntimeError(
            'ETA statistics were computed from {}, expected {}'.format(
                actual_weight, expected_weight
            )
        )
    if metadata.get('image_size') != [256, 128]:
        raise RuntimeError(
            'ETA statistics image_size must be [256, 128], got {}'.format(
                metadata.get('image_size')
            )
        )

    required = [
        os.path.join(stats_dir, 'block_layer4_{}_channels.csv'.format(i))
        for i in range(1, 4)
    ]
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise RuntimeError('Missing layer4 ETA statistics: {}'.format(missing))
    return metadata


def assert_clean_eta(model):
    blocks = [
        module for module in model.backbone.layer4.modules()
        if isinstance(module, BottleneckDIDN)
    ]
    if len(blocks) != 3:
        raise RuntimeError('Expected 3 DIDN blocks, found {}'.format(len(blocks)))
    if any(block.eta_gate is None for block in blocks):
        raise RuntimeError('Clean-DIDN+ETA requires one ETA gate per layer4 block')
    eta_parameters = [
        name for name, _ in model.named_parameters() if 'eta_gate' in name
    ]
    if not eta_parameters:
        raise RuntimeError('ETA is enabled but no ETA parameters were constructed')


def main():
    cfg.merge_from_file(CONFIG_FILE)
    cfg.merge_from_list([
        'OUTPUT_DIR', OUTPUT_DIR,
        'MODEL.DEVICE_ID', "('0')",
    ])
    cfg.freeze()

    eta_metadata = validate_source_only_eta_stats(cfg.MODEL.ETA2_STATS_DIR)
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
    assert_clean_eta(model)
    load_dch_weights_into_didn_model(model, PRETRAINED_DCH)
    freeze_except_layer4(model)
    model.freeze_early_backbone_stats(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        'Clean-DIDN+ETA: ETA enabled, source-only stats, early BN frozen, '
        'trainable=%.3fM', trainable / 1e6
    )
    logger.info('ETA domains: %s', eta_metadata['domain_names'])
    logger.info('Exploratory evaluation: Market after every epoch')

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
