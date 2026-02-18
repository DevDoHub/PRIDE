# encoding: utf-8
"""
Conflict Dynamics Measurement Script
=====================================
目的：在完整的baseline（META multi-expert）训练过程中，实时记录各域梯度
的inter-domain cosine相似度曲线，揭示"冲突解消动力学"机制。

运行命令：
  conda activate rsb
  cd /root/reid-strong-baseline
  python tools/measure_conflict_dynamics.py \
      --config_file configs/measure_conflict_dynamics.yml \
      MODEL.DEVICE_ID "('0')" \
      OUTPUT_DIR "./logs/conflict_dynamics-$(date +%Y%m%d-%H%M)"

输出：
  logs/conflict_dynamics-YYYYMMDD-HHMM/
    ├── log.txt
    ├── conflict_dynamics.json    ← 主要数据：epoch × conflict曲线
    └── checkpoint_*.pth
"""

import argparse
import os
import sys
import torch
import random
import numpy as np

from torch.backends import cudnn

sys.path.append('.')

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_with_center
from modeling import build_model
from layers import make_loss_with_center
from solver import make_optimizer_with_center, WarmupMultiStepLR, WarmupCosineAnnealingLR
from utils.logger import setup_logger
from utils.conflict_logger import ConflictLogger


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Seed] Fixed to {seed}")


def make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch=0):
    max_iters = cfg.SOLVER.MAX_EPOCHS * num_iters_per_epoch
    scheduler_type = getattr(cfg.SOLVER, 'LR_SCHEDULER', 'WarmupMultiStepLR')

    if scheduler_type == 'CosineAnnealingLR':
        eta_min = getattr(cfg.SOLVER, 'ETA_MIN_LR', 0.00004)
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            max_iters=max_iters,
            eta_min=eta_min,
            warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
            warmup_iters=cfg.SOLVER.WARMUP_ITERS,
            warmup_method=cfg.SOLVER.WARMUP_METHOD,
            last_epoch=start_epoch * num_iters_per_epoch - 1 if start_epoch > 0 else -1
        )
        print(f"[Scheduler] CosineAnnealingLR (max_iters={max_iters}, eta_min={eta_min})")
    else:
        scheduler = WarmupMultiStepLR(
            optimizer,
            cfg.SOLVER.STEPS,
            cfg.SOLVER.GAMMA,
            cfg.SOLVER.WARMUP_FACTOR,
            cfg.SOLVER.WARMUP_ITERS,
            cfg.SOLVER.WARMUP_METHOD,
            last_epoch=start_epoch * num_iters_per_epoch - 1 if start_epoch > 0 else -1
        )
        print(f"[Scheduler] WarmupMultiStepLR (steps={cfg.SOLVER.STEPS})")

    return scheduler


def train(cfg):
    # ── 数据 ──────────────────────────────────────────────────────────────
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)
    print(f"[Data] num_classes={num_classes}, num_domains={num_domains}, "
          f"iters_per_epoch={num_iters_per_epoch}")

    # ── 模型 ──────────────────────────────────────────────────────────────
    model = build_model(cfg, num_classes, num_domains=num_domains,
                        domain_num_classes=domain_num_classes)

    if cfg.MODEL.IF_WITH_CENTER != 'yes':
        raise ValueError("measure_conflict_dynamics.py 仅支持 IF_WITH_CENTER='yes' 配置")

    # ── 损失 & 优化器 ─────────────────────────────────────────────────────
    loss_func, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    optimizer, optimizer_center = make_optimizer_with_center(cfg, model, center_criterion)

    # ── 预训练 / 断点续训 ──────────────────────────────────────────────────
    if cfg.MODEL.PRETRAIN_CHOICE == 'self':
        start_epoch = eval(cfg.MODEL.PRETRAIN_PATH.split('/')[-1].split('.')[0].split('_')[-1])
        print(f"[Resume] start_epoch={start_epoch}")
        model.load_state_dict(torch.load(cfg.MODEL.PRETRAIN_PATH))
        optimizer.load_state_dict(
            torch.load(cfg.MODEL.PRETRAIN_PATH.replace('model', 'optimizer')))
        center_criterion.load_state_dict(
            torch.load(cfg.MODEL.PRETRAIN_PATH.replace('model', 'center_param')))
        optimizer_center.load_state_dict(
            torch.load(cfg.MODEL.PRETRAIN_PATH.replace('model', 'optimizer_center')))
        scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch)
    else:
        start_epoch = 0
        scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)

    # ── ConflictLogger ────────────────────────────────────────────────────
    # log_every_n_cycles=20 → 每域完整经历20轮(≈每轮3域=60 batch)记录一次
    # 255 batches/epoch ÷ 3 domains = 85 cycles/epoch → 每epoch约4次快照
    conflict_logger = ConflictLogger(
        model=model,
        num_domains=num_domains,
        log_every_n_cycles=20,                  # 约每4-5 epoch记录一次per-epoch summary
        backbone_keywords=['base.', 'base_agg.']
    )
    print(f"[ConflictLogger] Initialized: num_domains={num_domains}, "
          f"log_every_n_cycles=20, "
          f"backbone_keywords=['base.', 'base_agg.']")

    # ── 开始训练（注入 conflict_logger）──────────────────────────────────
    do_train_with_center(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,
        loss_func,
        num_query,
        start_epoch,
        conflict_logger=conflict_logger,  # ← 注入，测量冲突动力学
    )


def main():
    parser = argparse.ArgumentParser(description="Conflict Dynamics Measurement")
    parser.add_argument("--config_file", default="configs/measure_conflict_dynamics.yml",
                        type=str, help="Path to config file")
    parser.add_argument("opts", help="Override config options via CLI",
                        default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    num_gpus = int(os.environ.get("WORLD_SIZE", 1))

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("reid_baseline", output_dir, 0)
    logger.info(f"Using {num_gpus} GPU(s)")
    logger.info(args)
    if args.config_file:
        logger.info(f"Loaded config: {args.config_file}")
        with open(args.config_file, 'r') as cf:
            logger.info("\n" + cf.read())
    logger.info(f"Full config:\n{cfg}")

    if cfg.MODEL.DEVICE == "cuda":
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    set_seed(seed=3407)
    train(cfg)


if __name__ == '__main__':
    main()
