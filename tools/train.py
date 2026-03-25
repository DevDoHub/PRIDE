# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import argparse
import os
import sys
import torch

from torch.backends import cudnn

sys.path.append('.')
from config import cfg
from data import make_data_loader
from engine.trainer import do_train, do_train_with_center, do_train_v2
from modeling import build_model
from layers import make_loss, make_loss_with_center, make_loss_with_center_v2, make_loss_with_center_v3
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


def train(cfg):
    # prepare dataset
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)

    # prepare model
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)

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
        architecture = getattr(cfg.MODEL, 'ARCHITECTURE', 'v1')

        if architecture == 'v2':
            # V2: Domain-Specific Heads architecture (DRD)
            loss_func, center_criterion = make_loss_with_center_v2(cfg, num_classes, domain_num_classes)
        elif architecture == 'v2_dch':
            # V2_DCH: Domain-Conditioned Head architecture (simplified, single-forward)
            from layers import make_loss_with_center_v2_dch
            loss_func, center_criterion = make_loss_with_center_v2_dch(cfg, num_classes, domain_num_classes)
        elif architecture == 'v2_didn':
            # V2_DIDN: DIDN (Domain-Identity Disentangled Normalization) in layer4
            from layers import make_loss_with_center_v2_dch
            loss_func, center_criterion = make_loss_with_center_v2_dch(cfg, num_classes, domain_num_classes)
        elif architecture == 'v2_dch_plus':
            # V2_DCH+: Circle Loss + Metric Dropout + Cross-domain Mining
            from layers import make_loss_with_center_v2_dch_plus
            loss_func, center_criterion = make_loss_with_center_v2_dch_plus(cfg, num_classes, domain_num_classes)
        elif architecture == 'v3':
            from layers import make_loss_with_center_v3
            loss_func, center_criterion = make_loss_with_center_v3(cfg, num_classes, domain_num_classes)
        else:
            # V1: META multi-expert architecture
            loss_func, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)

        # ⭐ 传递domain_num_classes用于创建域特定的CrossEntropyLabelSmooth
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
            # ModelCheckpoint saves full objects (not state_dicts), handle both cases
            ckpt_model = torch.load(cfg.MODEL.PRETRAIN_PATH)
            if hasattr(ckpt_model, 'state_dict'):
                model.load_state_dict(ckpt_model.state_dict())
            else:
                model.load_state_dict(ckpt_model)
            ckpt_opt = torch.load(path_to_optimizer)
            if hasattr(ckpt_opt, 'state_dict'):
                optimizer.load_state_dict(ckpt_opt.state_dict())
            else:
                optimizer.load_state_dict(ckpt_opt)
            ckpt_center = torch.load(path_to_center_param)
            if hasattr(ckpt_center, 'state_dict'):
                center_criterion.load_state_dict(ckpt_center.state_dict())
            else:
                center_criterion.load_state_dict(ckpt_center)
            ckpt_opt_center = torch.load(path_to_optimizer_center)
            if hasattr(ckpt_opt_center, 'state_dict'):
                optimizer_center.load_state_dict(ckpt_opt_center.state_dict())
            else:
                optimizer_center.load_state_dict(ckpt_opt_center)

            # Move optimizer states to the target device (momentum buffers loaded on CPU)
            device = torch.device(cfg.MODEL.DEVICE)
            for opt in [optimizer, optimizer_center]:
                for state in opt.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)

            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch, start_epoch)
        elif cfg.MODEL.PRETRAIN_CHOICE == 'imagenet':
            start_epoch = 0
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)
        elif cfg.MODEL.PRETRAIN_CHOICE == 'resnet50-19c8e357':
            start_epoch = 0
            scheduler = make_scheduler(cfg, optimizer, num_iters_per_epoch)
        else:
            print('Only support pretrain_choice for imagenet and self, but got {}'.format(cfg.MODEL.PRETRAIN_CHOICE))

        if architecture in ('v2', 'v2_dch', 'v2_dch_plus', 'v2_didn', 'v3'):
            # Both V2 (DRD) and V2_DCH use the same training loop (single forward pass)
            do_train_v2(
                cfg, model, center_criterion, train_loader, val_loader,
                optimizer, optimizer_center, scheduler, loss_func, num_query, start_epoch
            )
        else:
            # V1 META uses different training loop (multiple forward passes)
            do_train_with_center(
                cfg, model, center_criterion, train_loader, val_loader,
                optimizer, optimizer_center, scheduler, loss_func, num_query, start_epoch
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

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("reid_baseline", output_dir, 0)
    logger.info("Using {} GPUS".format(num_gpus))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DEVICE == "cuda":
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID    # new add by gu
    
    # Set random seed (like META)
    # cfg.SEED=None: generate random seed (fast, non-reproducible) 
    # cfg.SEED=1234: fixed seed (slightly slower, fully reproducible)
    actual_seed = seed_all_rng(cfg.SEED)
    if cfg.SEED is None:
        logger.info(f"🎲 Using generated random seed {actual_seed} (non-reproducible)")
    else:
        logger.info(f"🔒 Using fixed seed {actual_seed} for full reproducibility")
    
    # Configure cudnn benchmark (like META)
    # True: faster but non-deterministic
    # False: slower but deterministic (for full reproducibility, set both SEED and CUDNN_BENCHMARK=False)
    cudnn.benchmark = cfg.CUDNN_BENCHMARK
    if cfg.CUDNN_BENCHMARK:
        logger.info("⚡ cudnn.benchmark=True (faster training, non-deterministic)")
    else:
        logger.info("🐢 cudnn.benchmark=False (deterministic, slower training)")
        cudnn.deterministic = True
    
    train(cfg)


if __name__ == '__main__':
    main()
