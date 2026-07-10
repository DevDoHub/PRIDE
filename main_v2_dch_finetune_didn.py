"""
微调脚本: DCH → DIDN 迁移

将预训练好的 DCH 模型 (resnet50_model_120.pth, BN layer4) 迁移为 DIDN 模型:
  - layer4 中所有 BN 替换为 DIDN (Domain-Identity Disentangled Normalization)
  - 冻结 layer4 以外的所有参数
  - 仅训练 layer4 (conv 权重继承, DIDN gate_net/domain_clf 随机初始化)
  - 训练 10 轮, 观察 DIDN 对抗域损失的效果

权重加载策略:
  conv 权重 (layer4.X.conv1/2/3): shape 匹配 → 直接复制  ✓
  DIDN.weight / DIDN.bias:        跳过预训练 BN，独立正态初始化并参与训练
  DIDN.gate_net / domain_clf:     checkpoint 中无对应键 → 保持随机初始化 (新增参数)
  BN.running_mean / running_var:  DIDN 无此成员 → 跳过

运行方式:
    python main_v2_dch_finetune_didn.py
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from datetime import datetime, timezone, timedelta
from torch.backends import cudnn

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_v2
from modeling import build_model
from modeling.didn import DIDN
from layers import make_loss_with_center_v2_dch
from solver import make_optimizer_with_center, WarmupCosineAnnealingLR
from utils.logger import setup_logger
from utils.env import seed_all_rng

# ============================================================
# 配置
# ============================================================
PRETRAINED_DCH = "/root/reid-strong-baseline/resnet50_model_120.pth"
CONFIG_FILE = "configs/multi_domain_dch_finetune_didn.yml"

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")
OUTPUT_DIR = f"./logs/v2_dch_finetune_didn-{current_time}/"


# ============================================================
# 辅助函数
# ============================================================

def load_dch_weights_into_didn_model(model, ckpt_path):
    """将预训练 DCH (BN) 权重部分加载到 DIDN 模型中 (按 shape 匹配复制)

    - conv 等非 DIDN 参数: shape 相同 → 复制
    - DIDN.weight / DIDN.bias: 跳过预训练 BN，加载后独立正态初始化
    - DIDN 独有参数 (gate_net, domain_clf): checkpoint 中不存在 → 跳过 (保持初始化)
    - BN running_mean / running_var: DIDN 中无此键 → 跳过
    - classifier 权重: 由于 num_classes 可能变化, 也允许跳过
    """
    print(f"📂 加载预训练 DCH 权重: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # 处理不同 checkpoint 格式
    if isinstance(checkpoint, dict):
        param_dict = checkpoint.get('state_dict', checkpoint)
    elif hasattr(checkpoint, 'state_dict'):
        # ignite 保存的模型对象
        param_dict = checkpoint.state_dict()
    else:
        raise ValueError(f"未知的 checkpoint 格式: {type(checkpoint)}")

    # 去除 DataParallel 前缀 'module.'
    clean_dict = {(k[7:] if k.startswith('module.') else k): v
                  for k, v in param_dict.items()}

    own_state = model.state_dict()
    didn_affine_keys = {
        f'{name + "." if name else ""}{param_name}'
        for name, module in model.named_modules()
        if isinstance(module, DIDN)
        for param_name in ('weight', 'bias')
    }
    loaded, skipped_shape, skipped_missing, skipped_didn_affine = 0, 0, 0, 0

    for k, v in clean_dict.items():
        if k in didn_affine_keys:
            skipped_didn_affine += 1
            continue
        if k not in own_state:
            skipped_missing += 1
            continue
        if own_state[k].shape != v.shape:
            skipped_shape += 1
            continue
        own_state[k].copy_(v)
        loaded += 1

    # 构建阶段可能已经加载 ImageNet BN affine；再次重置以确保完全不继承。
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, DIDN):
                module.reset_affine_parameters(std=0.02)

    print(f"  ✅ 已复制: {loaded} 项")
    print(f"  ⏭  跳过预训练 DIDN affine: {skipped_didn_affine} 项")
    print(f"  ⏭  跳过(shape不匹配): {skipped_shape} 项")
    print(f"  ⏭  跳过(键不存在于新模型): {skipped_missing} 项  ← DIDN gate_net/domain_clf 在此")


def freeze_except_layer4(model):
    """只训练 DIDN 新增参数，冻结所有 conv/BNNeck 权重：
      - backbone.layer4.*.norm*.gate_net.*    : DIDN 门控网络 (随机初始化的新增参数)
      - backbone.layer4.*.norm*.domain_clf.*  : DIDN 域分类器 (随机初始化的新增参数)

    Conv 权重 (layer4.X.conv*/downsample) 保持 DCH 预训练值不变，
    避免破坏已收敛的 120 epoch 特征表示。
    BNNeck 也保持冻结，让 DIDN 先学会域解耦再考虑联合微调。
    """
    DIDN_KEYWORDS = ('gate_net', 'domain_clf', 'eta_gate',
                      'bottleneck_agg', 'expert_bnnecks')
    didn_affine_param_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, DIDN)
        for param in (module.weight, module.bias)
    }

    for name, param in model.named_parameters():
        if id(param) in didn_affine_param_ids or any(kw in name for kw in DIDN_KEYWORDS):
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  🔒 冻结完毕: {trainable/1e6:.2f}M 可训练 / {total/1e6:.2f}M 总计")
    print(f"     可训练范围: DIDN.gate_net + DIDN.domain_clf + eta_gate + bottleneck_agg + expert_bnnecks")


# ============================================================
# 主训练流程
# ============================================================

def main():
    # ---------- 配置 ----------
    cfg.merge_from_file(CONFIG_FILE)
    cfg.merge_from_list([
        "OUTPUT_DIR", OUTPUT_DIR,
        "MODEL.DEVICE_ID", "('0')",
        "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    ])
    cfg.freeze()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger("reid_baseline", OUTPUT_DIR, 0)
    logger.info(f"[FINETUNE] DCH → DIDN: 仅训练 layer4, {cfg.SOLVER.MAX_EPOCHS} 轮")
    logger.info(f"  预训练权重 : {PRETRAINED_DCH}")
    logger.info(f"  输出目录   : {OUTPUT_DIR}")
    logger.info(f"  配置文件   : {CONFIG_FILE}")

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID.strip("()'")
    seed_all_rng(cfg.SEED)
    cudnn.benchmark = cfg.CUDNN_BENCHMARK

    # ---------- 数据 ----------
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    num_iters_per_epoch = len(train_loader)
    logger.info(f"  num_classes={num_classes}, num_domains={num_domains}, "
                f"iters/epoch={num_iters_per_epoch}")

    # ---------- 构建 DIDN 模型 ----------
    # PRETRAIN_CHOICE='imagenet' 会加载 ImageNet ResNet-50 到 backbone (不含 layer4 BN 统计量)
    # 随后我们再用 load_dch_weights_into_didn_model 覆盖为 DCH 训练后的权重
    model = build_model(cfg, num_classes, num_domains=num_domains,
                        domain_num_classes=domain_num_classes)

    # ---------- 部分加载 DCH 预训练权重 ----------
    load_dch_weights_into_didn_model(model, PRETRAINED_DCH)

    # ---------- 冻结 layer4 以外的所有参数 ----------
    freeze_except_layer4(model)

    # ---------- 损失函数 ----------
    loss_func, center_criterion = make_loss_with_center_v2_dch(
        cfg, num_classes, domain_num_classes)

    # ---------- 优化器 (只含 requires_grad=True 的参数) ----------
    # make_optimizer_with_center 会跳过 requires_grad=False 的参数
    optimizer, optimizer_center = make_optimizer_with_center(
        cfg, model, center_criterion)

    # ---------- 学习率调度 ----------
    max_iters = cfg.SOLVER.MAX_EPOCHS * num_iters_per_epoch
    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_iters=max_iters,
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
    )

    # ---------- 训练 ----------
    # FREEZE_BACKBONE_ITERS=0 → trainer 内置的 backbone freeze 逻辑被禁用,
    # 我们手动冻结的 requires_grad=False 在整个训练过程中保持生效
    do_train_v2(
        cfg, model, center_criterion,
        train_loader, val_loader,
        optimizer, optimizer_center,
        scheduler, loss_func,
        num_query, start_epoch=0,
    )


if __name__ == '__main__':
    main()
