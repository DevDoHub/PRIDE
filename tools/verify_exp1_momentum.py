"""
验证实验1: Momentum Reset 因果验证
=================================

目的: 区分 "清除momentum的收益来自域切换时机" vs "通用的restart效果"

实验组:
  (a) domain_switch: 在域切换点清除momentum (当前做法, baseline ~68.4%)  [已有结果]
  (b) never:         从不清除momentum (原始META, ~67.5%)                [已有结果]
  (c) random:        以相同频率在随机时间点清除                          [本实验核心]
  (d) every_iter:    每步都清除 (上限参照)                               [额外对照]

判读:
  - 若 (c) ≈ (a) → reset 有效但跟域切换时机无关, 只是通用 restart trick
  - 若 (c) < (a) → 域切换边界是关键时机, 支持 "domain-stateless optimization" 假设
  - 若 (d) > (a) → 更频繁的清除更好, 说明 momentum 对多域训练始终有害
"""

import os
import sys
import random
import subprocess
from datetime import datetime, timezone, timedelta

# ============ 配置 ============
# 要运行的实验模式: 'random', 'every_iter', 'never', 'domain_switch'
# 通过命令行参数传入, 例如: python verify_exp1_momentum.py random
RESET_MODE = sys.argv[1] if len(sys.argv) > 1 else 'random'
assert RESET_MODE in ['random', 'every_iter', 'never', 'domain_switch'], \
    f"Invalid mode: {RESET_MODE}. Choose from: random, every_iter, never, domain_switch"

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print(f"=" * 70)
print(f"验证实验1: Momentum Reset Mode = '{RESET_MODE}'")
print(f"时间: {current_time}")
print(f"=" * 70)

# ============ Step 1: Monkey-patch trainer ============
# 我们通过修改 engine/trainer.py 中的 _clear_momentum_for_frozen_params 行为来实现不同模式
# 但为了不污染主代码, 我们在这里 import 后 monkey-patch

sys.path.insert(0, '/root/reid-strong-baseline')

import torch
import numpy as np
from config import cfg
from data import make_data_loader
from modeling import build_model
from layers import make_loss_with_center
from solver import make_optimizer_with_center, WarmupCosineAnnealingLR
from utils.logger import setup_logger
from tools.train import set_seed

import engine.trainer as trainer_module

# ============ 关键: 根据模式替换 momentum 清除逻辑 ============

# 保存原始函数
_original_clear_momentum = trainer_module._clear_momentum_for_frozen_params

# 域切换频率: 每个batch是一个域, round-robin, 所以每3个batch切换一次
# 即域切换发生在 iter % 3 == 0 的位置 (batch 0=dom0, 1=dom1, 2=dom2, 3=dom0, ...)
# 一个epoch大约有 ~428 个batch (55k images / 128 batch_size)
# 域切换次数 ≈ 428 / 3 ≈ 143次/epoch

# 全局计数器
_iter_counter = [0]
# 预生成随机清除时间点 (与域切换同等频率)
_random_clear_iters = set()


def _init_random_schedule(total_iters_per_epoch, num_epochs):
    """预生成整个训练过程中的随机清除时间点
    
    保证频率与域切换完全一致: 每3个iter清除一次, 但位置随机
    """
    total_iters = total_iters_per_epoch * num_epochs
    # 域切换频率: 每3个iter一次
    num_clears = total_iters // 3
    # 在total_iters中随机选择num_clears个位置
    _random_clear_iters.update(
        random.sample(range(total_iters), min(num_clears, total_iters))
    )
    print(f"  Random momentum clear: {len(_random_clear_iters)} times in {total_iters} iters "
          f"(≈ every {total_iters / len(_random_clear_iters):.1f} iters)")


def _clear_momentum_random(optimizer, model):
    """随机时间点清除 momentum"""
    _iter_counter[0] += 1
    if _iter_counter[0] in _random_clear_iters:
        _do_clear_all_frozen(optimizer, model)


def _clear_momentum_every_iter(optimizer, model):
    """每步都清除 momentum"""
    _do_clear_all_frozen(optimizer, model)


def _clear_momentum_never(optimizer, model):
    """从不清除 momentum"""
    pass  # no-op


def _do_clear_all_frozen(optimizer, model):
    """实际执行: 清除所有被冻结参数的 momentum buffer (与原始逻辑相同)"""
    if not hasattr(optimizer, 'state'):
        return
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param in optimizer.state:
                state = optimizer.state[param]
                if 'momentum_buffer' in state:
                    del state['momentum_buffer']


# 根据模式选择函数
if RESET_MODE == 'random':
    trainer_module._clear_momentum_for_frozen_params = _clear_momentum_random
    print("  Mode: RANDOM - clearing at random time points (same frequency as domain switch)")
elif RESET_MODE == 'every_iter':
    trainer_module._clear_momentum_for_frozen_params = _clear_momentum_every_iter
    print("  Mode: EVERY_ITER - clearing every iteration")
elif RESET_MODE == 'never':
    trainer_module._clear_momentum_for_frozen_params = _clear_momentum_never
    print("  Mode: NEVER - no momentum clearing")
elif RESET_MODE == 'domain_switch':
    # 保持原始行为
    print("  Mode: DOMAIN_SWITCH - clearing at domain switch points (baseline)")

# ============ Step 2: 标准训练流程 ============
from engine.trainer import do_train_with_center

def main():
    set_seed(3407)
    
    config_file = '/root/reid-strong-baseline/configs/verify_momentum_random_reset.yml'
    cfg.merge_from_file(config_file)
    
    output_dir = f"/root/reid-strong-baseline/logs/verify_momentum_{RESET_MODE}-{current_time}"
    cfg.merge_from_list([
        "OUTPUT_DIR", output_dir,
    ])
    cfg.freeze()
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    logger = setup_logger("reid_baseline", output_dir, 0)
    logger.info(f"Momentum Reset Verification Experiment: mode={RESET_MODE}")
    logger.info(f"Output: {output_dir}")
    
    # Data
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)
    logger.info(f"Iters per epoch: {num_iters_per_epoch}")
    
    # 初始化随机清除 schedule (如果是 random 模式)
    if RESET_MODE == 'random':
        _init_random_schedule(num_iters_per_epoch, cfg.SOLVER.MAX_EPOCHS)
    
    # Model
    model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
    
    # Loss & Optimizer
    loss_func, center_criterion = make_loss_with_center(cfg, num_classes, domain_num_classes)
    optimizer, optimizer_center = make_optimizer_with_center(cfg, model, center_criterion)
    
    # Scheduler
    max_iters = cfg.SOLVER.MAX_EPOCHS * num_iters_per_epoch
    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_iters=max_iters,
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
    )
    
    # Train
    do_train_with_center(
        cfg, model, center_criterion,
        train_loader, val_loader,
        optimizer, optimizer_center,
        scheduler, loss_func,
        num_query, start_epoch=0
    )

if __name__ == '__main__':
    main()
