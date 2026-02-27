# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import argparse
import os
import sys
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from torch.backends import cudnn

sys.path.append('.')
from config import cfg
from data import make_data_loader
from engine.trainer import do_train, do_train_with_center
from modeling import build_model
from layers import make_loss, make_loss_with_center
from solver import make_optimizer, make_optimizer_with_center, WarmupMultiStepLR, WarmupCosineAnnealingLR

from utils.logger import setup_logger
from utils.env import seed_all_rng


def make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch=0):
    """Create learning rate scheduler based on config
    
    Args:
        cfg: config
        optimizer: optimizer
        num_iters_per_epoch: number of iterations per epoch
        start_epoch: starting epoch for resuming training
    
    Returns:
        scheduler
    """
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
        print(f"✅ Using CosineAnnealingLR scheduler (max_iters={max_iters}, eta_min={eta_min})")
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
        print(f"✅ Using WarmupMultiStepLR scheduler (steps={cfg.SOLVER.STEPS})")
    
    return scheduler


def train(cfg, use_ddp=False, rank=0, local_rank=0, world_size=1, seed=42):
    # prepare dataset (DDP 时传入 world_size/rank 给采样器)
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes, train_sampler = \
        make_data_loader(cfg, num_replicas=world_size, rank=rank, seed=seed)
    num_iters_per_epoch = len(train_loader)

    # Log dataset statistics (确保写入日志文件)
    import logging
    _logger = logging.getLogger("reid_baseline")
    _logger.info(f"Dataset: {num_classes} classes, {num_domains} domains")
    _logger.info(f"Train loader: {len(train_loader.dataset)} samples, {num_iters_per_epoch} iters/epoch")
    _logger.info(f"Val loader: {len(val_loader.dataset)} samples (query: {num_query})")
    if domain_num_classes:
        _logger.info(f"Domain class counts: {domain_num_classes}")

    # prepare model
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    
    # DDP: 将模型移到对应 GPU 并用 DDP 包装
    if use_ddp:
        device = torch.device('cuda', local_rank)
        model.to(device)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True)  # META 训练中非当前 Expert 的分类器不参与前向

    if cfg.MODEL.IF_WITH_CENTER == 'no':
        print('Train without center loss, the loss type is', cfg.MODEL.METRIC_LOSS_TYPE)
        optimizer = make_optimizer(cfg, model)
        loss_func = make_loss(cfg, num_classes)

        # Add for using self trained model
        if cfg.MODEL.PRETRAIN_CHOICE == 'self':
            start_epoch = eval(cfg.MODEL.PRETRAIN_PATH.split('/')[-1].split('.')[0].split('_')[-1])
            print('Start epoch:', start_epoch)
            path_to_optimizer = cfg.MODEL.PRETRAIN_PATH.replace('model', 'optimizer')
            print('Path to the checkpoint of optimizer:', path_to_optimizer)
            model.load_state_dict(torch.load(cfg.MODEL.PRETRAIN_PATH))
            optimizer.load_state_dict(torch.load(path_to_optimizer))
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch)
        elif cfg.MODEL.PRETRAIN_CHOICE == 'imagenet':
            start_epoch = 0
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)
        else:
            print('Only support pretrain_choice for imagenet and self, but got {}'.format(cfg.MODEL.PRETRAIN_CHOICE))

        do_train(
            cfg,
            model,
            train_loader,
            val_loader,
            optimizer,
            scheduler,
            loss_func,
            num_query,
            start_epoch
        )
    elif cfg.MODEL.IF_WITH_CENTER == 'yes':
        print('Train with center loss, the loss type is', cfg.MODEL.METRIC_LOSS_TYPE)
        # ⭐ 传递domain_num_classes用于创建域特定的CrossEntropyLabelSmooth
        loss_func, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
        optimizer, optimizer_center = make_optimizer_with_center(cfg, model, center_criterion)

        # Add for using self trained model
        if cfg.MODEL.PRETRAIN_CHOICE == 'self':
            start_epoch = eval(cfg.MODEL.PRETRAIN_PATH.split('/')[-1].split('.')[0].split('_')[-1])
            print('Start epoch:', start_epoch)
            path_to_optimizer = cfg.MODEL.PRETRAIN_PATH.replace('model', 'optimizer')
            print('Path to the checkpoint of optimizer:', path_to_optimizer)
            path_to_center_param = cfg.MODEL.PRETRAIN_PATH.replace('model', 'center_param')
            print('Path to the checkpoint of center_param:', path_to_center_param)
            path_to_optimizer_center = cfg.MODEL.PRETRAIN_PATH.replace('model', 'optimizer_center')
            print('Path to the checkpoint of optimizer_center:', path_to_optimizer_center)
            model.load_state_dict(torch.load(cfg.MODEL.PRETRAIN_PATH))
            optimizer.load_state_dict(torch.load(path_to_optimizer))
            center_criterion.load_state_dict(torch.load(path_to_center_param))
            optimizer_center.load_state_dict(torch.load(path_to_optimizer_center))
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch)
        elif cfg.MODEL.PRETRAIN_CHOICE == 'imagenet':
            start_epoch = 0
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)
        elif cfg.MODEL.PRETRAIN_CHOICE == 'resnet50-19c8e357':
            start_epoch = 0
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)
        else:
            print('Only support pretrain_choice for imagenet and self, but got {}'.format(cfg.MODEL.PRETRAIN_CHOICE))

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
            rank=rank,
            train_sampler=train_sampler
        )
    else:
        print("Unsupported value for cfg.MODEL.IF_WITH_CENTER {}, only support yes or no!\n".format(cfg.MODEL.IF_WITH_CENTER))


def main():
    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    # ---- DDP 检测 ----
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_ddp = world_size > 1

    if use_ddp:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if rank == 0 and output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("reid_baseline", output_dir if rank == 0 else None, 0)
    if rank == 0:
        logger.info("Using {} GPUS (DDP={})".format(world_size, use_ddp))
        logger.info(args)

        if args.config_file != "":
            logger.info("Loaded configuration file {}".format(args.config_file))
            with open(args.config_file, 'r') as cf:
                config_str = "\n" + cf.read()
                logger.info(config_str)
        logger.info("Running with config:\n{}".format(cfg))

    # DDP 模式下不需要手动设 CUDA_VISIBLE_DEVICES (torchrun 会处理)
    if not use_ddp and cfg.MODEL.DEVICE == "cuda":
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    
    # Set random seed (like META)
    actual_seed = seed_all_rng(cfg.SEED)
    if rank == 0:
        if cfg.SEED is None:
            logger.info(f"🎲 Using generated random seed {actual_seed} (non-reproducible)")
        else:
            logger.info(f"🔒 Using fixed seed {actual_seed} for full reproducibility")
    
    cudnn.benchmark = cfg.CUDNN_BENCHMARK
    if not cfg.CUDNN_BENCHMARK:
        cudnn.deterministic = True
    
    train(cfg, use_ddp=use_ddp, rank=rank, local_rank=local_rank,
          world_size=world_size, seed=actual_seed)
    
    if use_ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
