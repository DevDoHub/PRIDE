# encoding: utf-8
"""
Expert BN Diversity Training Script
====================================
目的：
  验证 Expert BN Diversity Loss (L_div) 是否能防止 Expert collapse，
  进而提升域泛化 mAP。

快速验证（20 epoch）运行命令：
  conda activate rsb
  cd /root/reid-strong-baseline
  python tools/train_expert_div.py \
      --config_file configs/expert_div_quick.yml \
      MODEL.DEVICE_ID "('0')" \
      OUTPUT_DIR "./logs/expert_div_quick-$(date +%Y%m%d-%H%M)"

Full run（120 epoch，在快速验证后确认有效时运行）：
  python tools/train_expert_div.py \
      --config_file configs/expert_div_full.yml \
      MODEL.DEVICE_ID "('0')" \
      OUTPUT_DIR "./logs/expert_div_full-$(date +%Y%m%d-%H%M)"

关键观察指标：
  1. [ExpertDiv] Epoch N BN cosine: avg=X.XXXX  ← 越小=collapse越少
     对照 baseline（无 L_div）：avg ≈ 0.93（Oracle A2 实测）
     目标：加 L_div 后降至 0.80 以下
  2. mAP：目标从 68.4% 提升到 70%+

输出：
  logs/expert_div_quick-YYYYMMDD-HHMM/
    ├── log.txt   ← 主日志，包含 BN similarity + mAP
    └── checkpoint_*.pth
"""

import argparse
import os
import sys
import torch
import random
import numpy as np

sys.path.append('.')

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_with_center
from modeling import build_model
from layers import make_loss_with_center
from layers.expert_diversity_loss import ExpertDiversityLoss
from utils.cka_logger import CKALogger
from solver import make_optimizer_with_center, WarmupMultiStepLR, WarmupCosineAnnealingLR
from utils.logger import setup_logger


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

    return scheduler


def train(cfg):
    # ── 数据 ──────────────────────────────────────────────────────────────
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)
    print(f"[Data] num_classes={num_classes}, num_domains={num_domains}, "
          f"iters/epoch={num_iters_per_epoch}")

    # ── 模型 ──────────────────────────────────────────────────────────────
    model = build_model(cfg, num_classes, num_domains=num_domains,
                        domain_num_classes=domain_num_classes)

    if cfg.MODEL.IF_WITH_CENTER != 'yes':
        raise ValueError("train_expert_div.py 仅支持 IF_WITH_CENTER='yes'")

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

    # ── Expert BN Diversity Loss ──────────────────────────────────────────
    expert_div_weight = getattr(cfg.SOLVER, 'EXPERT_DIV_LOSS_WEIGHT', 0.01)

    if expert_div_weight > 0:
        expert_div_loss_fn = ExpertDiversityLoss(
            model=model,
            num_experts=num_domains,
            loss_weight=expert_div_weight,
        )
        print(f"[ExpertDiv] L_div ENABLED: num_experts={num_domains}, "
              f"loss_weight={expert_div_weight}")
        init_avg, init_sim = expert_div_loss_fn.log_similarity(epoch=0)
        print(f"[ExpertDiv] Initial BN cosine avg={init_avg:.4f} "
              f"(baseline before training; Oracle A2 measured ~0.93 at final epoch)")
    else:
        expert_div_loss_fn = None
        print("[ExpertDiv] L_div DISABLED (EXPERT_DIV_LOSS_WEIGHT=0)")

    # ── Feature CKA Logger ──────────────────────────────────────────────
    # n_probe_batches=20: val_loader batch_size=128, 20批→2560张 > 2048特征维度
    # 这确保 linear CKA 不会因 p>>n 而膨胀失效
    cka_logger = CKALogger(
        model=model,
        val_loader=val_loader,
        num_experts=num_domains,
        device='cuda' if cfg.MODEL.DEVICE == 'cuda' else 'cpu',
        n_probe_batches=20,
    )
    print(f"[CKALogger] Initialized: will compute Feature CKA every {cfg.SOLVER.EVAL_PERIOD} epochs")

    # ── 开始训练（注入 expert_div_loss_fn + cka_logger）───────────────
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
        conflict_logger=None,
        expert_div_loss_fn=expert_div_loss_fn,
        cka_logger=cka_logger,
    )


def main():
    parser = argparse.ArgumentParser(description="Expert BN Diversity Training")
    parser.add_argument("--config_file", default="configs/expert_div_quick.yml",
                        type=str)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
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
