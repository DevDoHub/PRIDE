# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import torch


def make_optimizer(cfg, model):
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        nesterov = getattr(cfg.SOLVER, 'NESTEROV', False)
        optimizer = torch.optim.SGD(params, momentum=cfg.SOLVER.MOMENTUM, nesterov=nesterov)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    return optimizer


def make_optimizer_with_center(cfg, model, center_criterion):
    """Create optimizer for META multi-expert training
    
    ⭐⭐⭐ 与META原始代码一致的参数分组策略 ⭐⭐⭐
    
    关键改进:
    1. 按模块类型分组参数
    2. classifier/head 使用不同的学习率 (HEADS_LR_FACTOR)
    3. BN层参数单独分组，便于动态冻结
    4. bias 使用不同的 weight_decay
    
    META原始代码参考: META/fastreid/solver/build.py
    """
    # 获取配置
    base_lr = cfg.SOLVER.BASE_LR
    weight_decay = cfg.SOLVER.WEIGHT_DECAY
    weight_decay_bias = cfg.SOLVER.WEIGHT_DECAY_BIAS
    bias_lr_factor = cfg.SOLVER.BIAS_LR_FACTOR
    heads_lr_factor = getattr(cfg.SOLVER, 'HEADS_LR_FACTOR', 1.0)
    # DIDN gate_net/domain_clf/eta_gate 独立学习率倍率 (从随机初始化, 需要大lr)
    didn_lr_factor = getattr(cfg.SOLVER, 'DIDN_LR_FACTOR', 10.0)
    # layer4 conv 权重独立学习率倍率 (已预训练, 需要极小lr避免漂移)
    conv_lr_factor = getattr(cfg.SOLVER, 'CONV_LR_FACTOR', 1.0)

    # 分组参数
    params = []
    didn_param_count = 0
    conv_param_count = 0

    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue

        lr = base_lr
        wd = weight_decay

        if "classifier" in key or "bottleneck" in key:
            lr = base_lr * heads_lr_factor

        if "affine" in key:
            lr = base_lr * heads_lr_factor

        # ⭐ DIDN gate_net/domain_clf/eta_gate: 高lr (从随机初始化)
        if any(kw in key for kw in ('gate_net', 'domain_clf', 'eta_gate')):
            lr = base_lr * didn_lr_factor
            didn_param_count += 1
        # ⭐ layer4 conv 权重: 低lr (已预训练好, 只需微调)
        # 匹配: backbone.layer4.X.convY.weight 和 backbone.layer4.X.downsample.0.weight
        elif ('backbone.layer4' in key and
              ('conv' in key or '.downsample.0.' in key) and
              '.weight' in key):
            lr = base_lr * conv_lr_factor
            conv_param_count += 1

        if "bias" in key:
            lr = lr * bias_lr_factor
            wd = weight_decay_bias

        params += [{
            "name": key,
            "params": [value],
            "lr": lr,
            "weight_decay": wd
        }]

    if didn_param_count > 0:
        print(f"✅ DIDN params with {didn_lr_factor}x lr: {didn_param_count} param groups")
    if conv_param_count > 0:
        print(f"✅ Conv params with {conv_lr_factor}x lr ({base_lr * conv_lr_factor:.2e}): {conv_param_count} param groups")
    
    # 创建优化器
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        nesterov = getattr(cfg.SOLVER, 'NESTEROV', False)
        optimizer = torch.optim.SGD(
            params, 
            momentum=cfg.SOLVER.MOMENTUM, 
            nesterov=nesterov
        )
        print(f"✅ Created SGD optimizer with lr={base_lr}, momentum={cfg.SOLVER.MOMENTUM}, nesterov={nesterov}")
    elif cfg.SOLVER.OPTIMIZER_NAME == 'Adam':
        optimizer = torch.optim.Adam(params, betas=(0.9, 0.999))
        print(f"✅ Created Adam optimizer with lr={base_lr}")
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, betas=(0.9, 0.999))
        print(f"✅ Created AdamW optimizer with lr={base_lr}")
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
        print(f"✅ Created {cfg.SOLVER.OPTIMIZER_NAME} optimizer with lr={base_lr}")
    
    # Center loss 优化器
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)
    print(f"✅ Created center loss optimizer with lr={cfg.SOLVER.CENTER_LR}")
    
    return optimizer, optimizer_center
