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
    # 添加HEADS_LR_FACTOR支持，默认为1.0
    heads_lr_factor = getattr(cfg.SOLVER, 'HEADS_LR_FACTOR', 1.0)
    # DIDN gate_net + domain_clf 独立学习率倍率
    didn_lr_factor = getattr(cfg.SOLVER, 'DIDN_LR_FACTOR', 10.0)
    
    # 分组参数
    params = []
    didn_param_count = 0
    
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        
        lr = base_lr
        wd = weight_decay
        
        # ⭐ 关键：classifier/head 使用不同学习率
        # 与META原始代码一致：classifier 可能需要更大/更小的学习率
        if "classifier" in key or "bottleneck" in key:
            lr = base_lr * heads_lr_factor
        
        # ⭐ 关键：affine网络（EMD权重预测）使用不同学习率
        # 这些网络负责动态权重预测，可能需要更稳定的训练
        if "affine" in key:
            lr = base_lr * heads_lr_factor
        
        # ⭐ DIDN gate_net/domain_clf: 独立学习率 (默认10x)
        # 这些小网络处于BN替换位置，主任务梯度弱，需要更大lr
        if "gate_net" in key or "domain_clf" in key:
            lr = base_lr * didn_lr_factor
            didn_param_count += 1
        
        # bias 使用不同的 weight decay
        if "bias" in key:
            lr = lr * bias_lr_factor
            wd = weight_decay_bias
        
        params += [{
            "name": key,  # 添加name便于调试
            "params": [value], 
            "lr": lr, 
            "weight_decay": wd
        }]
    
    if didn_param_count > 0:
        print(f"✅ DIDN params with {didn_lr_factor}x lr: {didn_param_count} param groups")
    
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
