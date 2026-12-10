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
    backbone_lr_factor = getattr(cfg.SOLVER, 'BACKBONE_LR_FACTOR', 1.0)
    architecture = getattr(cfg.MODEL, 'ARCHITECTURE', 'v1')
    is_vit = cfg.MODEL.NAME.startswith('vit') or architecture in ('v2_vit_didn', 'vit_baseline')
    
    # 分组参数
    params = []
    
    vit_pretrained_cnt, head_new_cnt = 0, 0
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue

        lr = base_lr
        wd = weight_decay

        if is_vit and key.startswith("backbone.") and ("token_didns" not in key):
            # Pretrained CLIP ViT parameters: small fine-tuning LR & no weight decay on 1D/embeddings/LN
            lr = base_lr * backbone_lr_factor
            if (
                key.endswith(".bias")
                or ".ln_" in key
                or "positional_embedding" in key
                or "class_embedding" in key
            ):
                wd = 0.0
            vit_pretrained_cnt += 1
        elif is_vit and "token_didns" in key:
            # Token-DIDN sits inside ViT blocks 9..11: use 2x backbone LR (3.0e-5) for smooth AdamW adaptation
            lr = base_lr * min(heads_lr_factor, backbone_lr_factor * 2.0)
            if "bias" in key or value.ndim <= 1 or "mix_logit" in key:
                wd = 0.0
            head_new_cnt += 1
        else:
            if "classifier" in key or "bottleneck" in key or "affine" in key:
                lr = base_lr * heads_lr_factor
            if "bias" in key:
                lr = lr * bias_lr_factor
                wd = weight_decay_bias
            elif is_vit and (value.ndim <= 1 or "mix_logit" in key):
                wd = 0.0
            head_new_cnt += 1
        
        params += [{
            "name": key,  # 添加name便于调试
            "params": [value], 
            "lr": lr, 
            "weight_decay": wd
        }]
    
    if is_vit:
        print(f'[ViT Optimizer Groups] Pretrained ViT tensors: {vit_pretrained_cnt} (lr={base_lr*backbone_lr_factor:.2e}) | New PRIDE/Head tensors: {head_new_cnt} (lr={base_lr*heads_lr_factor:.2e})')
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
