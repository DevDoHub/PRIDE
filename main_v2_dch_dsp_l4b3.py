"""
main_v2_dch_dsp_l4b3.py
========================
DomainSubspaceProjector (DSP) 注入 layer4[2].bn1 内部 fine-tune 脚本

背景 (诊断结论, 见 analysis_data/norm_disc_cin_l4b3/):
  ChannelIN 失败根因: IN 是 within-sample 操作, 够不到 between-sample 域子空间.
  诊断证明:
    - 域 = 低秩 (≤4维) between-sample 子空间 (域均值差方向)
    - ID = 高秩, 与域子空间几乎正交 → 可外科切除
    - bn1 处域占 29% 方差, 是域最浓点
    - post-hoc 投影伤 mAP (-2.8), 因为下游依赖 bn1 的域相关方差
    → 方法必须可训练 + between-sample + 子空间瞄准

本脚本:
  在 BottleneckDIDN (layer4[2]) 的 bn1→relu1 之间注入 DomainSubspaceProjector
  - 对 bn1 输出做 GAP → (B,C)
  - 用可训练基矩阵 Q (C, rank) 参数化域子空间
  - 正交补投影: f_clean = f - f@Q@Q^T
  - gate 混合: out = (1-g)*x + g*(x + delta)  [初始 g≈0.047]
  - 端到端用 ID loss 训练, 让下游适应"域被删"的输入

  backbone 大部分冻结, 只训 DSP 参数 + 解冻 layer4[2] 下游 (让下游适应)

用法:
    cd /root/reid-strong-baseline
    python3 main_v2_dch_dsp_l4b3.py
"""

import os
import sys
import torch
import torch.nn as nn

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, '.')

from datetime import datetime, timezone, timedelta
china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_v2
from modeling import build_model
from modeling.adbs import DomainSubspaceProjector, inject_dsp_to_block
from layers import make_loss_with_center_v2_dch
from solver import make_optimizer_with_center, WarmupCosineAnnealingLR
from utils.logger import setup_logger
from utils.env import seed_all_rng

from torch.backends import cudnn

# ── 配置 ─────────────────────────────────────────────────────────────────────
CONFIG_FILE   = "configs/multi_domain_dch.yml"
CKPT_PATH     = "./weight/market/resnet50_model_120.pth"   # 64.7% 纯 DCH 基线
OUTPUT_DIR    = f"./logs/v2_dch_dsp_l4b3-{current_time}"

# DomainSubspaceProjector 配置
DSP_RANK      = 4        # 域子空间维度 (4域 → rank-3, 取4留余量)
DSP_GATE_INIT = -3.0     # sigmoid(-3) ≈ 0.047, 初始几乎不投影
DSP_TOP_K     = 0        # 0=全部通道 (bn1 只有512ch, 全做投影)
DSP_LR_MULT   = 10.0     # DSP 参数的 LR 倍率

# 训练配置
# 关键: 部分解冻 layer4[2] 的下游 (conv2/bn2/conv3/bn3), 让它们适应"域被删"的输入
# 这就是 post-hoc 失败 (-2.8 mAP) 而训练能成功的核心原因
UNFREEZE_LAYER4B3_DOWNSTREAM = True


# ── 辅助函数 ──────────────────────────────────────────────────────────────────

def make_scheduler_cosine(optimizer, max_iters, eta_min=0.0004,
                          warmup_factor=0.5, warmup_iters=100):
    return WarmupCosineAnnealingLR(
        optimizer,
        max_iters=max_iters,
        eta_min=eta_min,
        warmup_factor=warmup_factor,
        warmup_iters=warmup_iters,
        warmup_method='linear',
    )


def print_dsp_summary(model):
    print("\n=== DSP 注入摘要 ===")
    blk = model.backbone.layer4[2]
    dsp = getattr(blk, 'dsp_bn1', None)
    if dsp is not None:
        gate_val = torch.sigmoid(dsp.gate_logit).item()
        Q_norm = dsp.Q.norm().item()
        print(f"  DSP @ layer4[2].bn1: C={dsp.C}, rank={dsp.rank}, "
              f"gate={gate_val:.4f}, Q_norm={Q_norm:.4f}")
    print()


def setup_dsp_training(model):
    """
    设置参数冻结策略:
    1. 冻结整个 backbone
    2. 解冻 DSP 参数 (Q, gate_logit)
    3. 可选: 解冻 layer4[2] 的下游层 (conv2/bn2/conv3/bn3), 让它们适应域被删的输入
    4. 解冻 BNNeck + classifier (head)
    """
    # Step 1: 冻结所有参数
    for param in model.parameters():
        param.requires_grad_(False)

    # Step 2: 解冻 DSP 参数
    dsp_param_names = set()
    dsp_params = []
    for name, param in model.named_parameters():
        if 'dsp_' in name:
            param.requires_grad_(True)
            dsp_param_names.add(name)
            dsp_params.append(param)

    # Step 3: 解冻 layer4[2] 下游 (conv2/bn2/conv3/bn3)
    downstream_params = []
    if UNFREEZE_LAYER4B3_DOWNSTREAM:
        layer4b2_prefix = "backbone.layer4.2"
        downstream_keywords = ['conv2', 'bn2', 'conv3', 'bn3']
        for name, param in model.named_parameters():
            if name.startswith(layer4b2_prefix):
                for kw in downstream_keywords:
                    if kw in name:
                        param.requires_grad_(True)
                        downstream_params.append(param)
                        break

    # Step 4: 解冻 head (BNNeck + classifier)
    head_params = []
    for name, param in model.named_parameters():
        if 'bottleneck_agg' in name or 'classifier_agg' in name:
            param.requires_grad_(True)
            head_params.append(param)
        elif 'expert_bnnecks' in name or 'expert_classifiers' in name:
            param.requires_grad_(True)
            head_params.append(param)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n=== 参数冻结策略 ===")
    print(f"  总参数:   {total/1e6:.1f}M")
    print(f"  可训练:   {trainable/1e3:.1f}K ({trainable/total*100:.2f}%)")
    print(f"    DSP:    {sum(p.numel() for p in dsp_params)/1e3:.1f}K")
    print(f"    下游:   {sum(p.numel() for p in downstream_params)/1e3:.1f}K")
    print(f"    Head:   {sum(p.numel() for p in head_params)/1e3:.1f}K")

    return {
        'dsp': dsp_params,
        'downstream': downstream_params,
        'head': head_params,
    }


def main():
    # ── 1. 配置 ──────────────────────────────────────────────────────────────
    cfg.merge_from_file(CONFIG_FILE)
    cfg.merge_from_list([
        "OUTPUT_DIR", OUTPUT_DIR,
        "MODEL.PRETRAIN_CHOICE", "none",
        "MODEL.ARCHITECTURE", "v2_dch",       # 纯 DCH backbone
        "MODEL.IN_LAYER4_MODE", "didn",       # layer4 用 DIDN (BottleneckDIDN)
        "SOLVER.MAX_EPOCHS", 10,
        "SOLVER.BASE_LR", 0.001,              # 微调用小 LR
        "SOLVER.IMS_PER_BATCH", 64,
        "SOLVER.ETA_MIN_LR", 0.00005,
        "SOLVER.WARMUP_ITERS", 50,
        "SOLVER.WARMUP_FACTOR", 0.5,
        "SOLVER.CENTER_LR", 0.05,
        "SOLVER.FP16_ENABLED", False,       # 关闭 FP16: DSP 的 QR 分解在 FP16 下梯度不稳定
        "SOLVER.FREEZE_BACKBONE_ITERS", 0,    # 我们手动控制冻结, 不用引擎的
        "SOLVER.EVAL_PERIOD", 1,
        "SOLVER.CHECKPOINT_PERIOD", 1,
        "SOLVER.LOG_PERIOD", 50,
    ])
    cfg.freeze()

    # ── 2. 日志 ──────────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger("reid_baseline", OUTPUT_DIR, 0)
    logger.info("=" * 60)
    logger.info("DSP@layer4[2].bn1: Domain Subspace Projector")
    logger.info(f"  rank={DSP_RANK}, gate_init={DSP_GATE_INIT} (≈{torch.sigmoid(torch.tensor(float(DSP_GATE_INIT))):.3f})")
    logger.info(f"  Pre-trained: {CKPT_PATH}")
    logger.info("=" * 60)
    seed_all_rng(42)
    cudnn.benchmark = True

    # ── 3. 数据 ───────────────────────────────────────────────────────────────
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)
    logger.info(f"Data: train={len(train_loader.dataset)}, "
                f"val_query={num_query}, iters/epoch={num_iters_per_epoch}")

    # ── 4. 模型 ───────────────────────────────────────────────────────────────
    model = build_model(cfg, num_classes, num_domains=num_domains,
                        domain_num_classes=domain_num_classes)

    # ── 5. 加载基线权重 ───────────────────────────────────────────────────────
    logger.info(f"Loading checkpoint: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
    ckpt_sd = ckpt.state_dict() if hasattr(ckpt, 'state_dict') else ckpt
    ckpt_sd = {(k[7:] if k.startswith('module.') else k): v
               for k, v in ckpt_sd.items()}
    model_sd = model.state_dict()
    filtered = {k: v for k, v in ckpt_sd.items()
                if k in model_sd and model_sd[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)
    logger.info(f"Loaded {len(filtered)}/{len(model_sd)} keys.")

    # ── 6. 注入 DomainSubspaceProjector @ layer4[2].bn1 ────────────────────────
    logger.info("Injecting DomainSubspaceProjector @ layer4[2].bn1 ...")

    # layer4[2] 是 BottleneckDIDN, bn1 输出 512 通道
    block = model.backbone.layer4[2]
    num_features = block.bn1.num_features   # 512
    logger.info(f"  bn1 num_features = {num_features}")

    dsp = inject_dsp_to_block(
        block=block,
        num_features=num_features,
        rank=DSP_RANK,
        gate_init=DSP_GATE_INIT,
        top_k=DSP_TOP_K,
        insert_point='bn1',
    )
    logger.info(f"  DSP injected: rank={dsp.rank}, "
                f"Q shape={tuple(dsp.Q.shape)}, "
                f"gate={torch.sigmoid(dsp.gate_logit).item():.4f}")

    print_dsp_summary(model)

    # ── 7. 参数冻结策略 ───────────────────────────────────────────────────────
    param_groups = setup_dsp_training(model)

    # ── 8. Loss / Optimizer / Scheduler ──────────────────────────────────────
    loss_func, center_criterion = make_loss_with_center_v2_dch(
        cfg, num_classes, domain_num_classes)

    # 自定义优化器: DSP 用高 LR, 下游用中 LR, head 用标准 LR
    dsp_params = param_groups['dsp']
    downstream_params = param_groups['downstream']
    head_params = param_groups['head']
    base_lr = cfg.SOLVER.BASE_LR

    param_list = []
    if dsp_params:
        param_list.append({'params': dsp_params, 'lr': base_lr * DSP_LR_MULT})
    if downstream_params:
        param_list.append({'params': downstream_params, 'lr': base_lr})
    if head_params:
        param_list.append({'params': head_params, 'lr': base_lr})

    optimizer = torch.optim.SGD(
        param_list,
        momentum=cfg.SOLVER.MOMENTUM,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        nesterov=cfg.SOLVER.NESTEROV,
    )
    optimizer_center = torch.optim.SGD(
        center_criterion.parameters(),
        lr=cfg.SOLVER.CENTER_LR,
        momentum=cfg.SOLVER.MOMENTUM,
    )

    max_iters = cfg.SOLVER.MAX_EPOCHS * num_iters_per_epoch
    scheduler = make_scheduler_cosine(
        optimizer, max_iters=max_iters,
        eta_min=getattr(cfg.SOLVER, 'ETA_MIN_LR', 0.0004),
        warmup_factor=getattr(cfg.SOLVER, 'WARMUP_FACTOR', 0.5),
        warmup_iters=getattr(cfg.SOLVER, 'WARMUP_ITERS', 100),
    )

    # ── 9. 设备 ───────────────────────────────────────────────────────────────
    device = cfg.MODEL.DEVICE
    model.to(device)
    center_criterion.to(device)

    # ── 10. 摘要 ──────────────────────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f"训练配置:")
    logger.info(f"  DSP LR:   {base_lr * DSP_LR_MULT:.6f} (×{DSP_LR_MULT})")
    logger.info(f"  下游 LR:  {base_lr:.6f}")
    logger.info(f"  Head LR:  {base_lr:.6f}")
    logger.info(f"  Epochs:   {cfg.SOLVER.MAX_EPOCHS}")
    logger.info(f"  Batch:    {cfg.SOLVER.IMS_PER_BATCH}")
    logger.info(f"  Output:   {OUTPUT_DIR}")
    logger.info(f"{'='*60}\n")

    # ── 11. 训练 ──────────────────────────────────────────────────────────────
    do_train_v2(
        cfg=cfg,
        model=model,
        center_criterion=center_criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        optimizer_center=optimizer_center,
        scheduler=scheduler,
        loss_fn=loss_func,
        num_query=num_query,
        start_epoch=0,
    )

    logger.info(f"\n✅ DSP@layer4[2].bn1 fine-tune 完成. Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
