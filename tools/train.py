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
from engine.trainer import do_train, do_train_with_center
from modeling import build_model
from layers import make_loss, make_loss_with_center
from solver import make_optimizer, make_optimizer_with_center, WarmupMultiStepLR, WarmupCosineAnnealingLR

from utils.logger import setup_logger


def move_optimizer_to_device(optimizer, device):
    """Move optimizer state to specified device
    
    When loading optimizer from checkpoint, its state (momentum buffers, etc.)
    might be on CPU. This function moves them to the target device.
    
    Args:
        optimizer: PyTorch optimizer
        device: target device (e.g., 'cuda:0')
    """
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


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
            
            # Load model checkpoint (handle both full model and state_dict)
            model_checkpoint = torch.load(cfg.MODEL.PRETRAIN_PATH)
            if isinstance(model_checkpoint, dict):
                model.load_state_dict(model_checkpoint)
            else:
                # Loaded a full model object, extract state_dict
                model.load_state_dict(model_checkpoint.state_dict())
            
            # Load optimizer checkpoint
            optimizer_checkpoint = torch.load(path_to_optimizer)
            if isinstance(optimizer_checkpoint, dict):
                optimizer.load_state_dict(optimizer_checkpoint)
            else:
                optimizer.load_state_dict(optimizer_checkpoint.state_dict())
            
            # Load center_param checkpoint
            center_checkpoint = torch.load(path_to_center_param)
            if isinstance(center_checkpoint, dict):
                center_criterion.load_state_dict(center_checkpoint)
            else:
                center_criterion.load_state_dict(center_checkpoint.state_dict())
            
            # Load optimizer_center checkpoint
            optimizer_center_checkpoint = torch.load(path_to_optimizer_center)
            if isinstance(optimizer_center_checkpoint, dict):
                optimizer_center.load_state_dict(optimizer_center_checkpoint)
            else:
                optimizer_center.load_state_dict(optimizer_center_checkpoint.state_dict())
            
            # Move optimizer states to GPU (fix device mismatch error)
            device = cfg.MODEL.DEVICE
            if device == 'cuda':
                print('Moving optimizer states to GPU...')
                move_optimizer_to_device(optimizer, device)
                move_optimizer_to_device(optimizer_center, device)
                # Also move center_criterion to GPU
                center_criterion.to(device)
            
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
            start_epoch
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
    cudnn.benchmark = True
    train(cfg)


if __name__ == '__main__':
    main()
