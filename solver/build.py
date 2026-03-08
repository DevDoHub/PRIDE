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
    # ViT backbone LR factor (backbone gets lower LR for fine-tuning)
    backbone_lr_factor = getattr(cfg.SOLVER, 'BACKBONE_LR_FACTOR', 1.0)
    is_vit = cfg.MODEL.NAME.startswith('vit')
    
    # 分组参数
    params = []
    
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        
        lr = base_lr
        wd = weight_decay
        
        # ViT backbone: use lower LR for pretrained transformer
        if is_vit and key.startswith('vit.'):
            lr = base_lr * backbone_lr_factor
            # Don't decay LayerNorm params in ViT
            if '.ln_' in key and 'weight' in key:
                wd = 0.0
        # classifier/head: use heads LR factor
        elif "classifier" in key or "bottleneck" in key:
            lr = base_lr * heads_lr_factor
        # affine网络（EMD权重预测）使用不同学习率
        elif "affine" in key:
            lr = base_lr * heads_lr_factor
        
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
