# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from ignite.engine import Engine, Events
from ignite.handlers import ModelCheckpoint, Timer
from ignite.metrics import RunningAverage

from utils.reid_metric import R1_mAP


def strong_style_batch(imgs, prob=0.5,
                       pixel_mean=(0.485, 0.456, 0.406),
                       pixel_std=(0.229, 0.224, 0.225),
                       brightness=(0.5, 2.0),
                       contrast=(0.5, 2.0),
                       saturation=(0.5, 2.0),
                       hue=(-0.1, 0.1),
                       erasing_prob=None,
                       erasing_sl=0.02,
                       erasing_sh=0.4,
                       erasing_r1=0.3):
    """强增强视图：ColorJitter + RandomErasing（对齐 transforms_s 思路）。

    输入是已经 Normalize 过的 tensor，因此先反归一化到 [0,1] 做颜色扰动，
    再归一化回模型输入空间，最后执行随机擦除。
    """
    B, C, H, W = imgs.shape
    if B == 0:
        return imgs

    if erasing_prob is None:
        erasing_prob = prob

    mean = imgs.new_tensor(pixel_mean).view(1, C, 1, 1)
    std = imgs.new_tensor(pixel_std).view(1, C, 1, 1)

    # 反归一化到图像空间做 ColorJitter
    imgs_aug = (imgs * std + mean).clamp(0.0, 1.0)

    for i in range(B):
        if torch.rand(1, device=imgs.device).item() >= prob:
            continue

        x = imgs_aug[i]
        b = torch.empty(1, device=imgs.device).uniform_(brightness[0], brightness[1]).item()
        c = torch.empty(1, device=imgs.device).uniform_(contrast[0], contrast[1]).item()
        x = TF.adjust_brightness(x, b)
        x = TF.adjust_contrast(x, c)

        if C == 3:
            s = torch.empty(1, device=imgs.device).uniform_(saturation[0], saturation[1]).item()
            h = torch.empty(1, device=imgs.device).uniform_(hue[0], hue[1]).item()
            x = TF.adjust_saturation(x, s)
            x = TF.adjust_hue(x, h)

        imgs_aug[i] = x.clamp(0.0, 1.0)

    # 回到 normalized 空间
    imgs_aug = (imgs_aug - mean) / std

    # RandomErasing（在 normalized 空间执行）
    erase_fill = imgs.new_tensor(pixel_mean).view(C, 1, 1)
    for i in range(B):
        if torch.rand(1, device=imgs.device).item() >= erasing_prob:
            continue

        area = H * W
        for _ in range(100):
            target_area = torch.empty(1, device=imgs.device).uniform_(erasing_sl, erasing_sh).item() * area
            aspect_ratio = torch.empty(1, device=imgs.device).uniform_(erasing_r1, 1.0 / erasing_r1).item()

            h_erase = int(round((target_area * aspect_ratio) ** 0.5))
            w_erase = int(round((target_area / aspect_ratio) ** 0.5))

            if h_erase < H and w_erase < W:
                x1 = torch.randint(0, H - h_erase + 1, (1,), device=imgs.device).item()
                y1 = torch.randint(0, W - w_erase + 1, (1,), device=imgs.device).item()
                imgs_aug[i, :, x1:x1 + h_erase, y1:y1 + w_erase] = erase_fill
                break

    return imgs_aug


def color_normalize_batch(imgs):
    """颜色统一化增强（旧版，备用）：将每张图的通道统计量归一化到 batch 均值/方差

    所有图都往同一个 batch 统计量靠拢，效果偏单调但更稳定。
    若 strong_style_batch 效果不稳定，可换回此函数。

    Args:
        imgs: (B, C, H, W) float tensor
    Returns:
        imgs_norm: (B, C, H, W)
    """
    batch_mean = imgs.mean(dim=[0, 2, 3], keepdim=True)
    batch_std  = imgs.std(dim=[0, 2, 3], keepdim=True).clamp(min=1e-5)
    img_mean   = imgs.mean(dim=[2, 3], keepdim=True)
    img_std    = imgs.std(dim=[2, 3], keepdim=True).clamp(min=1e-5)
    return (imgs - img_mean) / img_std * batch_std + batch_mean


def js_consistency_loss(logits_orig, logits_aug):
    """Jensen-Shannon 一致性损失（两路版本，数据增强→同一图像color统一化版本）
    
    p_orig = softmax(logits_orig),  p_aug = softmax(logits_aug)
    M = (p_orig + p_aug) / 2
    L_con = 0.5 * (KL[p_orig||M] + KL[p_aug||M])
    
    上界 = log(2) ≈ 0.693，训练稳定
    """
    p_orig = F.softmax(logits_orig, dim=1)
    p_aug  = F.softmax(logits_aug,  dim=1)
    M = (p_orig + p_aug) / 2.0 + 1e-8

    kl_orig = (p_orig * (torch.log(p_orig + 1e-8) - torch.log(M))).sum(dim=1).mean()
    kl_aug  = (p_aug  * (torch.log(p_aug  + 1e-8) - torch.log(M))).sum(dim=1).mean()
    return 0.5 * (kl_orig + kl_aug)

global ITER
ITER = 0


def _clear_momentum_for_frozen_params(optimizer, model):
    """清除被冻结参数的SGD momentum buffer
    
    ⭐⭐⭐ 关键优化：解决META多专家训练中的momentum累积问题 ⭐⭐⭐
    
    问题背景：
    - META训练时，每个batch只训练一个Expert的BN层
    - 其他Expert的BN层被设为eval mode + requires_grad=False
    - 但SGD的momentum buffer会保留之前的梯度信息
    - 当Expert切换回来时，旧的momentum可能与当前梯度方向不一致
    - 这会导致参数更新方向错误，影响训练效果
    
    解决方案：
    - 在forward后（BN模式切换后），清除所有被冻结参数的momentum buffer
    - 这样每个Expert重新激活时都从"干净"的状态开始
    
    Args:
        optimizer: SGD优化器
        model: 模型
    """
    # 只对SGD优化器有效（有momentum buffer）
    if not hasattr(optimizer, 'state'):
        return
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            # 参数被冻结，清除其momentum buffer
            if param in optimizer.state:
                state = optimizer.state[param]
                if 'momentum_buffer' in state:
                    del state['momentum_buffer']

def create_supervised_trainer(model, optimizer, loss_fn,
                              device=None):
    """
    Factory function for creating a trainer for supervised models

    Args:
        model (`torch.nn.Module`): the model to train
        optimizer (`torch.optim.Optimizer`): the optimizer to use
        loss_fn (torch.nn loss function): the loss function to use
        device (str, optional): device type specification (default: None).
            Applies to both model and batches.

    Returns:
        Engine: a trainer engine with supervised update function
    """
    if device:
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model.to(device)

    def _update(engine, batch):
        model.train()
        optimizer.zero_grad()
        # 支持带domain_label的batch (img, target, domain_label)
        if len(batch) == 3:
            img, target, domain_label = batch
        else:
            img, target = batch
            domain_label = None
        img = img.to(device) if torch.cuda.device_count() >= 1 else img
        target = target.to(device) if torch.cuda.device_count() >= 1 else target
        if domain_label is not None:
            domain_label = domain_label.to(device) if torch.cuda.device_count() >= 1 else domain_label
        score, Finv_domain_score,Fspe_domain_score, feat, ws_4  = model(img, domain_label)
        loss = loss_fn(score, Finv_domain_score,Fspe_domain_score, ws_4, feat, target, domain_label)
        loss.backward()
        
        # 🔧 更严格的梯度裁剪：防止梯度爆炸导致nan
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        
        optimizer.step()
        # compute acc
        acc = (score.max(1)[1] == target).float().mean()
        return loss.item(), acc.item()

    return Engine(_update)


def create_supervised_trainer_with_center(model, center_criterion, optimizer, optimizer_center, loss_fn, cetner_loss_weight,
                              device=None, use_fp16=False, freeze_backbone_iters=500):
    """
    Factory function for creating a trainer for supervised models

    Args:
        model (`torch.nn.Module`): the model to train
        optimizer (`torch.optim.Optimizer`): the optimizer to use
        loss_fn (torch.nn loss function): the loss function to use
        device (str, optional): device type specification (default: None).
            Applies to both model and batches.
        use_fp16 (bool): whether to use mixed precision training with PyTorch AMP
        freeze_backbone_iters (int): number of iterations to freeze backbone (META default: 500)

    Returns:
        Engine: a trainer engine with supervised update function
    """
    logger = logging.getLogger("reid_baseline.train")
    
    if device:
        model.to(device)
    
    # DataParallel (if multi-GPU)
    if device and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    # Create GradScaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    if use_fp16:
        logger.info("✅ Using PyTorch native AMP for mixed precision training")
    
    # ⭐⭐⭐ META关键: Backbone Freeze Warmup ⭐⭐⭐
    # 在前freeze_backbone_iters个iteration冻结backbone
    # 这防止了早期训练时backbone被大梯度破坏，让head先学习
    if freeze_backbone_iters > 0:
        logger.info(f"✅ Backbone will be frozen for first {freeze_backbone_iters} iterations (META warmup)")
    iteration_counter = [0]  # 使用list来在闭包中修改
    backbone_frozen = [False]
    backbone_unfrozen = [False]
    
    def _freeze_backbone(actual_model):
        """冻结backbone (base和base_agg)，并设置BN为eval模式"""
        for name, module in actual_model.named_children():
            if 'base' in name:  # base 和 base_agg
                module.eval()  # BN层设为eval模式（使用running stats）
                for param in module.parameters():
                    param.requires_grad = False
    
    def _unfreeze_backbone(actual_model):
        """解冻backbone"""
        for name, module in actual_model.named_children():
            if 'base' in name:
                module.train()  # BN层恢复train模式
                for param in module.parameters():
                    param.requires_grad = True

    def _update(engine, batch):
        # ⭐⭐⭐ META关键: Backbone Freeze Warmup ⭐⭐⭐
        iteration_counter[0] += 1
        current_iter = iteration_counter[0]
        
        # 获取实际的model（处理DataParallel的情况）
        actual_model = model.module if hasattr(model, 'module') else model
        
        # Freeze backbone in early iterations
        if freeze_backbone_iters > 0:
            if current_iter <= freeze_backbone_iters:
                if not backbone_frozen[0]:
                    _freeze_backbone(actual_model)
                    backbone_frozen[0] = True
                    logger.info(f"🔒 Backbone FROZEN for warmup (iter 1-{freeze_backbone_iters})")
            elif not backbone_unfrozen[0]:
                _unfreeze_backbone(actual_model)
                backbone_unfrozen[0] = True
                logger.info(f"🔓 Backbone UNFROZEN at iter {current_iter})")
        
        model.train()
        # 如果backbone被冻结，需要重新设置其BN为eval模式（因为model.train()会覆盖）
        if freeze_backbone_iters > 0 and current_iter <= freeze_backbone_iters:
            for name, module in actual_model.named_children():
                if 'base' in name:
                    module.eval()
        optimizer.zero_grad(set_to_none=True)
        optimizer_center.zero_grad(set_to_none=True)
        img, target, target_agg, domain_label = batch
        img = img.to(device) if torch.cuda.device_count() >= 1 else img
        target = target.to(device) if torch.cuda.device_count() >= 1 else target
        target_agg = target_agg.to(device) if torch.cuda.device_count() >= 1 else target_agg
        domain_label = domain_label.to(device) if torch.cuda.device_count() >= 1 else domain_label
        
        # Forward pass (这会触发BN模式切换)
        output_dict = model(img, domain_label)
        
        # ⭐⭐⭐ 关键修复：清除被冻结参数的momentum buffer ⭐⭐⭐
        # 当Expert切换时，被冻结的BN层的旧momentum会干扰下次训练
        # META原始代码没有处理这个问题，这是一个潜在的优化点
        _clear_momentum_for_frozen_params(optimizer, model)
        
        # Extract outputs
        score_expert = output_dict['score_expert']
        score_final = output_dict['score_final']
        score_agg = output_dict['score_agg']
        feat_expert = output_dict['feat_expert']
        feat_final = output_dict['feat_final']
        feat_agg = output_dict['feat_agg']
        # ⭐⭐⭐ 关键修复：提取BN前的特征用于triplet loss和metric loss ⭐⭐⭐
        # META原始配置: NECK_FEAT: before
        # triplet loss必须使用BN前的特征，否则会因为特征被归一化而导致loss接近0
        feat_expert_before_bn = output_dict.get('feat_expert_before_bn', feat_expert)
        feat_final_before_bn = output_dict.get('feat_final_before_bn', feat_final)
        feat_agg_before_bn = output_dict.get('feat_agg_before_bn', feat_agg)
        
        # Calculate loss
        # ⭐ 传入before_bn特征用于triplet loss和metric loss
        loss = loss_fn(score_expert, score_final, score_agg, 
                      feat_expert, feat_final, feat_agg,
                      target, target_agg, domain_label,
                      feat_expert_before_bn, feat_final_before_bn, feat_agg_before_bn)
        
        # Backward pass with PyTorch native AMP
        if use_fp16 and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            # Center optimizer 不受 GradScaler 保护:
            # 当 scaler 检测到 inf 并跳过 optimizer.step() 时 (scale 下降),
            # 必须同步跳过 center 更新, 否则 NaN 梯度写入 center embeddings → 永久崩溃
            if scaler.get_scale() < prev_scale:
                optimizer_center.zero_grad()
            else:
                for param in center_criterion.parameters():
                    if param.grad is not None:
                        param.grad.data = param.grad.data / prev_scale * (1. / cetner_loss_weight)
                        torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
                optimizer_center.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            
            # Center loss gradient scaling and optimization (non-AMP)
            for param in center_criterion.parameters():
                if param.grad is not None:
                    param.grad.data *= (1. / cetner_loss_weight)
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()

        # compute acc
        acc = (score_agg.max(1)[1] == target_agg).float().mean()
        return loss.item(), acc.item()

    return Engine(_update)


def create_supervised_evaluator(model, metrics,
                                device=None):
    """
    Factory function for creating an evaluator for supervised models

    Args:
        model (`torch.nn.Module`): the model to train
        metrics (dict of str - :class:`ignite.metrics.Metric`): a map of metric names to Metrics
        device (str, optional): device type specification (default: None).
            Applies to both model and batches.
    Returns:
        Engine: an evaluator engine with supervised inference function
    """
    if device:
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model.to(device)

    def _inference(engine, batch):
        model.eval()
        with torch.no_grad():
            data, pids, camids = batch
            data = data.to(device) if torch.cuda.device_count() >= 1 else data
            B = data.size(0)
            domain = torch.zeros(B, dtype=torch.long, device=data.device)
            feat = model(data, domain, is_train = False)
             # dummy domain
            return feat, pids, camids

    engine = Engine(_inference)

    for name, metric in metrics.items():
        metric.attach(engine, name)

    return engine


def do_train(
        cfg,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        loss_fn,
        num_query,
        start_epoch
):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD
    output_dir = cfg.OUTPUT_DIR
    device = cfg.MODEL.DEVICE
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("reid_baseline.train")
    logger.info("Start training")
    trainer = create_supervised_trainer(model, optimizer, loss_fn, device=device)
    evaluator = create_supervised_evaluator(model, metrics={'r1_mAP': R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)}, device=device)
    checkpointer = ModelCheckpoint(output_dir, cfg.MODEL.NAME, checkpoint_period, n_saved=10, require_empty=False)
    timer = Timer(average=True)

    trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpointer, {'model': model,
                                                                     'optimizer': optimizer})
    timer.attach(trainer, start=Events.EPOCH_STARTED, resume=Events.ITERATION_STARTED,
                 pause=Events.ITERATION_COMPLETED, step=Events.ITERATION_COMPLETED)

    # average metric to attach on trainer
    RunningAverage(output_transform=lambda x: x[0]).attach(trainer, 'avg_loss')
    RunningAverage(output_transform=lambda x: x[1]).attach(trainer, 'avg_acc')

    @trainer.on(Events.STARTED)
    def start_training(engine):
        engine.state.epoch = start_epoch

    @trainer.on(Events.ITERATION_COMPLETED)
    def log_training_loss(engine):
        global ITER
        ITER += 1
        
        # ⭐⭐⭐ 关键修复：LR scheduler per-iteration step ⭐⭐⭐
        # 与META原始代码一致：在每个iteration之后调用scheduler.step()
        scheduler.step()

        if ITER % log_period == 0:
            logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                        .format(engine.state.epoch, ITER, len(train_loader),
                                engine.state.metrics['avg_loss'], engine.state.metrics['avg_acc'],
                                scheduler.get_lr()[0]))
        if len(train_loader) == ITER:
            ITER = 0

    # adding handlers using `trainer.on` decorator API
    @trainer.on(Events.EPOCH_COMPLETED)
    def print_times(engine):
        logger.info('Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]'
                    .format(engine.state.epoch, timer.value() * timer.step_count,
                            train_loader.batch_size / timer.value()))
        logger.info('-' * 10)
        timer.reset()

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(engine):
        if engine.state.epoch % eval_period == 0:
            evaluator.run(val_loader)
            cmc, mAP = evaluator.state.metrics['r1_mAP']
            logger.info("Validation Results - Epoch: {}".format(engine.state.epoch))
            logger.info("mAP: {:.1%}".format(mAP))
            for r in [1, 5, 10]:
                logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

    trainer.run(train_loader, max_epochs=epochs)


def do_train_with_center(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,
        loss_fn,
        num_query,
        start_epoch
):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD
    output_dir = cfg.OUTPUT_DIR
    device = cfg.MODEL.DEVICE
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("reid_baseline.train")
    logger.info("Start training")
    
    # Enable mixed precision training with Apex if specified in config
    use_fp16 = cfg.SOLVER.FP16_ENABLED if hasattr(cfg.SOLVER, 'FP16_ENABLED') else False
    # ⭐ META关键: Backbone Freeze Warmup
    freeze_backbone_iters = cfg.SOLVER.FREEZE_BACKBONE_ITERS if hasattr(cfg.SOLVER, 'FREEZE_BACKBONE_ITERS') else 500
    trainer = create_supervised_trainer_with_center(model, center_criterion, optimizer, optimizer_center, loss_fn, 
                                                     cfg.SOLVER.CENTER_LOSS_WEIGHT, device=device, use_fp16=use_fp16,
                                                     freeze_backbone_iters=freeze_backbone_iters)
    evaluator = create_supervised_evaluator(model, metrics={'r1_mAP': R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)}, device=device)
    checkpointer = ModelCheckpoint(output_dir, cfg.MODEL.NAME, checkpoint_period, n_saved=10, require_empty=False)
    timer = Timer(average=True)

    trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpointer, {'model': model,
                                                                     'optimizer': optimizer,
                                                                     'center_param': center_criterion,
                                                                     'optimizer_center': optimizer_center})

    timer.attach(trainer, start=Events.EPOCH_STARTED, resume=Events.ITERATION_STARTED,
                 pause=Events.ITERATION_COMPLETED, step=Events.ITERATION_COMPLETED)

    # average metric to attach on trainer
    RunningAverage(output_transform=lambda x: x[0]).attach(trainer, 'avg_loss')
    RunningAverage(output_transform=lambda x: x[1]).attach(trainer, 'avg_acc')

    @trainer.on(Events.STARTED)
    def start_training(engine):
        engine.state.epoch = start_epoch

    @trainer.on(Events.ITERATION_COMPLETED)
    def log_training_loss(engine):
        global ITER
        ITER += 1
        
        # ⭐⭐⭐ 关键修复：LR scheduler per-iteration step ⭐⭐⭐
        # 与META原始代码一致：在每个iteration之后调用scheduler.step()
        scheduler.step()

        if ITER % log_period == 0:
            logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                        .format(engine.state.epoch, ITER, len(train_loader),
                                engine.state.metrics['avg_loss'], engine.state.metrics['avg_acc'],
                                scheduler.get_lr()[0]))
        if len(train_loader) == ITER:
            ITER = 0

    # adding handlers using `trainer.on` decorator API
    @trainer.on(Events.EPOCH_COMPLETED)
    def print_times(engine):
        logger.info('Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]'
                    .format(engine.state.epoch, timer.value() * timer.step_count,
                            train_loader.batch_size / timer.value()))
        logger.info('-' * 10)
        timer.reset()

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(engine):
        if engine.state.epoch % eval_period == 0:
            evaluator.run(val_loader)
            cmc, mAP = evaluator.state.metrics['r1_mAP']
            logger.info("Validation Results - Epoch: {}".format(engine.state.epoch))
            logger.info("mAP: {:.1%}".format(mAP))
            for r in [1, 5, 10]:
                logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

    trainer.run(train_loader, max_epochs=epochs)


# ============================================================================
# V2: Domain-Specific Heads trainer
# ============================================================================

def create_supervised_trainer_v2(model, center_criterion, optimizer, optimizer_center,
                                  loss_fn, center_loss_weight,
                                  device=None, use_fp16=False, freeze_backbone_iters=500,
                                  js_loss_weight=0.0,
                                  strong_aug_prob=0.5,
                                  pixel_mean=(0.485, 0.456, 0.406),
                                  pixel_std=(0.229, 0.224, 0.225),
                                  total_iters=0):
    """Trainer for BaselineV2 (EGDIL: single forward pass, mixed-domain batches)"""
    v2_logger = logging.getLogger("reid_baseline.train")

    if device:
        model.to(device)
    if device and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    if use_fp16:
        v2_logger.info("V2: Using PyTorch AMP")

    if freeze_backbone_iters > 0:
        v2_logger.info(f"V2: Backbone frozen for first {freeze_backbone_iters} iterations")
    v2_iter_counter = [0]
    v2_backbone_frozen = [False]
    v2_backbone_unfrozen = [False]

    # DIDN GRL alpha schedule: total iters for DANN warmup
    v2_total_iters = [int(total_iters) if total_iters else 0]
    _BACKBONE_NAMES = ('backbone', 'base', 'base_agg')

    def _freeze_backbone_v2(actual_model):
        """冻结backbone (单主干 backbone 或多专家 base + base_agg)，但豁免 DIDN 模块。"""
        from modeling.didn import DIDN
        for name, module in actual_model.named_children():
            if name in _BACKBONE_NAMES:
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
                if not getattr(actual_model, 'freeze_didn_during_warmup', False):
                    for m in module.modules():
                        if isinstance(m, DIDN):
                            m.train()
                            for param in m.parameters():
                                param.requires_grad = True

    def _unfreeze_backbone_v2(actual_model):
        for name, module in actual_model.named_children():
            if name in _BACKBONE_NAMES:
                module.train()
                for param in module.parameters():
                    param.requires_grad = True
        if hasattr(actual_model, 'keep_unused_bn_frozen'):
            actual_model.keep_unused_bn_frozen()

    # 预分离 DIDN 参数和其他参数，用于独立 gradient clipping
    from modeling.didn import DIDN
    _actual = model.module if hasattr(model, 'module') else model
    didn_params = []
    other_params = []
    didn_param_ids = set()
    for m in _actual.modules():
        if isinstance(m, DIDN):
            for p in m.parameters():
                didn_param_ids.add(id(p))
                didn_params.append(p)
    for p in _actual.parameters():
        if id(p) not in didn_param_ids:
            other_params.append(p)
    v2_logger.info(f"V2: Gradient clipping groups: {len(didn_params)} DIDN params, {len(other_params)} other params")

    def _update_v2(engine, batch):
        v2_iter_counter[0] += 1
        current_iter = v2_iter_counter[0]
        actual_model = model.module if hasattr(model, 'module') else model

        if freeze_backbone_iters > 0:
            if current_iter <= freeze_backbone_iters:
                if not v2_backbone_frozen[0]:
                    _freeze_backbone_v2(actual_model)
                    v2_backbone_frozen[0] = True
                    v2_logger.info(f"V2: Backbone FROZEN (iter 1-{freeze_backbone_iters})")
            elif not v2_backbone_unfrozen[0]:
                _unfreeze_backbone_v2(actual_model)
                v2_backbone_unfrozen[0] = True
                v2_logger.info(f"V2: Backbone UNFROZEN at iter {current_iter}")

        model.train()
        if freeze_backbone_iters > 0 and current_iter <= freeze_backbone_iters:
            from modeling.didn import DIDN
            for bname in _BACKBONE_NAMES:
                bmod = getattr(actual_model, bname, None)
                if bmod is not None:
                    bmod.eval()
                    if not getattr(actual_model, 'freeze_didn_during_warmup', False):
                        for m in bmod.modules():
                            if isinstance(m, DIDN):
                                m.train()

        # DIDN: update GRL alpha with DANN schedule
        if hasattr(actual_model, 'update_grl_alpha'):
            if v2_total_iters[0] == 0:
                # Estimate total iters from engine state (epochs × iters_per_epoch)
                # Fallback: use a large number so alpha ramps slowly
                try:
                    n_epochs = engine.state.max_epochs
                    iters_per_epoch = engine.state.epoch_length
                    v2_total_iters[0] = n_epochs * iters_per_epoch
                except:
                    v2_total_iters[0] = 120 * 1116  # fallback
            if getattr(actual_model, 'freeze_didn_during_warmup', False):
                actual_model.update_grl_alpha(current_iter, v2_total_iters[0], freeze_backbone_iters)
            else:
                actual_model.update_grl_alpha(current_iter, v2_total_iters[0])

        optimizer.zero_grad(set_to_none=True)
        optimizer_center.zero_grad(set_to_none=True)

        img, target, target_agg, domain_label = batch
        img = img.to(device)
        target = target.to(device)
        target_agg = target_agg.to(device)
        domain_label = domain_label.to(device)

        # ====== Strong augmentation + JS consistency ======
        # img_aug: 强增强视图（ColorJitter + RandomErasing）
        # cat → 一次 forward → 切片，额外开销 ≈ 0（batch 翻倍但推理次数不变）
        use_js = js_loss_weight > 0
        if use_js:
            img_aug = strong_style_batch(
                img,
                prob=strong_aug_prob,
                pixel_mean=pixel_mean,
                pixel_std=pixel_std,
                erasing_prob=strong_aug_prob,
            )
            img_combined    = torch.cat([img, img_aug], dim=0)           # (2B, C, H, W)
            domain_combined = torch.cat([domain_label, domain_label], dim=0)  # (2B,)
        else:
            img_combined    = img
            domain_combined = domain_label

        if use_fp16 and scaler is not None:
            with torch.cuda.amp.autocast():
                output_combined = model(img_combined, domain_combined)

                if use_js:
                    B = img.size(0)
                    output_dict = _build_orig_output(output_combined, B, domain_label)
                    logits_aug = output_combined['score_agg'][B:]
                    loss_js    = js_consistency_loss(output_dict['score_agg'], logits_aug)
                else:
                    output_dict = output_combined
                    loss_js = torch.tensor(0.0, device=device)

                loss = loss_fn(output_dict, target, target_agg)
                if use_js:
                    # 增强图同样需要 CE + Triplet 监督，否则模型对增强图无分类约束
                    output_dict_aug = _build_aug_output(output_combined, B, domain_label)
                    loss_aug = loss_fn(output_dict_aug, target, target_agg)
                    loss = loss + loss_aug + js_loss_weight * loss_js

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(other_params, max_norm=5.0)
            if didn_params:
                torch.nn.utils.clip_grad_norm_(didn_params, max_norm=5.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            # Center optimizer 不受 GradScaler 保护:
            # 当 scaler 检测到 inf 并跳过 optimizer.step() 时 (scale 下降),
            # 必须同步跳过 center 更新, 否则 NaN 梯度写入 center embeddings → 永久崩溃
            if scaler.get_scale() < prev_scale:
                optimizer_center.zero_grad()
            else:
                for param in center_criterion.parameters():
                    if param.grad is not None:
                        param.grad.data = param.grad.data / prev_scale * (1. / center_loss_weight)
                        torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
                optimizer_center.step()
        else:
            output_combined = model(img_combined, domain_combined)

            if use_js:
                B = img.size(0)
                output_dict = _build_orig_output(output_combined, B, domain_label)
                logits_aug = output_combined['score_agg'][B:]
                loss_js    = js_consistency_loss(output_dict['score_agg'], logits_aug)
            else:
                output_dict = output_combined
                loss_js = torch.tensor(0.0, device=device)

            loss = loss_fn(output_dict, target, target_agg)
            if use_js:
                # 增强图同样需要 CE + Triplet 监督，否则模型对增强图无分类约束
                output_dict_aug = _build_aug_output(output_combined, B, domain_label)
                loss_aug = loss_fn(output_dict_aug, target, target_agg)
                loss = loss + loss_aug + js_loss_weight * loss_js

            loss.backward()

            torch.nn.utils.clip_grad_norm_(other_params, max_norm=5.0)
            if didn_params:
                torch.nn.utils.clip_grad_norm_(didn_params, max_norm=5.0)
            optimizer.step()

            for param in center_criterion.parameters():
                if param.grad is not None:
                    param.grad.data *= (1. / center_loss_weight)
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()

        acc = (output_dict['score_agg'].max(1)[1] == target_agg).float().mean()

        # JS loss 周期性日志（与 loss_fn 内部日志频率一致）
        if use_js:
            js_counter = getattr(_update_v2, '_js_counter', 0) + 1
            _update_v2._js_counter = js_counter
            if js_counter % 100 == 0:
                v2_logger.info(f"  [JS] loss_js={loss_js.item():.4f} (w={js_loss_weight})")

        return loss.item(), acc.item()

    def _split_expert_outputs(expert_outputs_combined, B):
        """从 combined expert_outputs (2B 样本) 中切出前 B 个样本的部分。
        
        expert_outputs 的 mask 是基于 domain_combined 的索引（长度 2B），
        我们只保留前 B 个样本对应的 mask 和特征切片。
        """
        result = []
        for dout in expert_outputs_combined:
            mask_2b = dout['mask']          # (2B,) bool
            mask_orig = mask_2b[:B]         # (B,) bool 仅原始样本
            if mask_orig.sum() < 1:
                continue
            # 在 combined 的连续存储里，前 n_d_orig 个是原始样本
            n_d_orig = mask_orig.sum().item()
            result.append({
                'domain_id':     dout['domain_id'],
                'mask':          mask_orig,
                'score':         dout['score'][:n_d_orig],
                'feat_bn':       dout['feat_bn'][:n_d_orig],
                'feat_before_bn': dout['feat_before_bn'][:n_d_orig],
            })
        return result

    def _split_aug_expert_outputs(expert_outputs_combined, B):
        """从 combined expert_outputs (2B 样本) 中切出后 B 个（增强）样本的部分。
        
        domain_combined = [d_orig, d_orig]，所以增强样本的 mask 与原始相同，
        但特征在 expert 内部的存储是 [orig_samples | aug_samples]，
        取 [n_d_orig : 2*n_d_orig] 即可。
        """
        result = []
        for dout in expert_outputs_combined:
            mask_2b = dout['mask']
            mask_orig = mask_2b[:B]        # orig mask，与 aug mask 相同（domain 相同）
            if mask_orig.sum() < 1:
                continue
            n_d_orig = mask_orig.sum().item()
            result.append({
                'domain_id':      dout['domain_id'],
                'mask':           mask_orig,
                'score':          dout['score'][n_d_orig:2 * n_d_orig],
                'feat_bn':        dout['feat_bn'][n_d_orig:2 * n_d_orig],
                'feat_before_bn': dout['feat_before_bn'][n_d_orig:2 * n_d_orig],
            })
        return result

    def _build_orig_output(output_combined, B, domain_label_orig):
        """从 combined output_dict 中构造仅含原始 B 个样本的 output_dict。"""
        didn_outs = output_combined.get('didn_outputs', [])
        didn_orig = []
        for aux in didn_outs:
            didn_orig.append({k: v[:B] if isinstance(v, torch.Tensor) else v
                              for k, v in aux.items()})
        out = {
            'score_agg':      output_combined['score_agg'][:B],
            'feat_agg_bn':    output_combined['feat_agg_bn'][:B],
            'feat_before_bn': output_combined['feat_before_bn'][:B],
            'expert_outputs': _split_expert_outputs(output_combined['expert_outputs'], B),
            'didn_outputs':   didn_orig,
            'domain_labels':  domain_label_orig,
        }
        if 'feat_final_before_bn' in output_combined:
            out['feat_final_before_bn'] = output_combined['feat_final_before_bn'][:B]
        if 'feat_final_bn' in output_combined:
            out['feat_final_bn'] = output_combined['feat_final_bn'][:B]
        if 'score_final' in output_combined:
            out['score_final'] = output_combined['score_final'][:B]
        return out

    def _build_aug_output(output_combined, B, domain_label_orig):
        """从 combined output_dict 中构造仅含增强 B 个样本的 output_dict。"""
        didn_outs = output_combined.get('didn_outputs', [])
        didn_aug = []
        for aux in didn_outs:
            didn_aug.append({k: v[B:] if isinstance(v, torch.Tensor) else v
                             for k, v in aux.items()})
        out = {
            'score_agg':      output_combined['score_agg'][B:],
            'feat_agg_bn':    output_combined['feat_agg_bn'][B:],
            'feat_before_bn': output_combined['feat_before_bn'][B:],
            'expert_outputs': _split_aug_expert_outputs(output_combined['expert_outputs'], B),
            'didn_outputs':   didn_aug,
            'domain_labels':  domain_label_orig,
        }
        if 'feat_final_before_bn' in output_combined:
            out['feat_final_before_bn'] = output_combined['feat_final_before_bn'][B:]
        if 'feat_final_bn' in output_combined:
            out['feat_final_bn'] = output_combined['feat_final_bn'][B:]
        if 'score_final' in output_combined:
            out['score_final'] = output_combined['score_final'][B:]
        return out

    return Engine(_update_v2)


def create_supervised_evaluator_v2(model, metrics, device=None):
    """Evaluator for BaselineV2"""
    if device:
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model.to(device)

    def _inference_v2(engine, batch):
        model.eval()
        with torch.no_grad():
            data, pids, camids = batch
            data = data.to(device)
            feat = model(data, domain_labels=None)
            return feat, pids, camids

    engine = Engine(_inference_v2)
    for name, metric in metrics.items():
        metric.attach(engine, name)
    return engine


def do_train_v2(cfg, model, center_criterion, train_loader, val_loader,
                optimizer, optimizer_center, scheduler, loss_fn, num_query, start_epoch):
    """Training loop for BaselineV2"""
    v2_log_period = cfg.SOLVER.LOG_PERIOD
    v2_checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    v2_eval_period = cfg.SOLVER.EVAL_PERIOD
    v2_output_dir = cfg.OUTPUT_DIR
    v2_device = cfg.MODEL.DEVICE
    v2_epochs = cfg.SOLVER.MAX_EPOCHS

    v2_logger = logging.getLogger("reid_baseline.train")
    v2_logger.info("V2: Start training (single-forward, mixed-domain)")

    v2_use_fp16 = cfg.SOLVER.FP16_ENABLED if hasattr(cfg.SOLVER, 'FP16_ENABLED') else False
    v2_freeze_iters = cfg.SOLVER.FREEZE_BACKBONE_ITERS if hasattr(cfg.SOLVER, 'FREEZE_BACKBONE_ITERS') else 500
    v2_js_weight = getattr(cfg.SOLVER, 'JS_LOSS_WEIGHT', 0.0)
    v2_strong_aug_prob = getattr(cfg.INPUT, 'PROB', 0.5)
    v2_pixel_mean = tuple(cfg.INPUT.PIXEL_MEAN)
    v2_pixel_std = tuple(cfg.INPUT.PIXEL_STD)

    v2_total_iters = v2_epochs * len(train_loader)
    v2_trainer = create_supervised_trainer_v2(
        model, center_criterion, optimizer, optimizer_center, loss_fn,
        cfg.SOLVER.CENTER_LOSS_WEIGHT, device=v2_device, use_fp16=v2_use_fp16,
        freeze_backbone_iters=v2_freeze_iters, js_loss_weight=v2_js_weight,
        strong_aug_prob=v2_strong_aug_prob,
        pixel_mean=v2_pixel_mean,
        pixel_std=v2_pixel_std,
        total_iters=v2_total_iters)

    v2_evaluator = create_supervised_evaluator_v2(
        model,
        metrics={'r1_mAP': R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)},
        device=v2_device)

    try:
        # newer ignite: no save_interval param
        v2_checkpointer = ModelCheckpoint(v2_output_dir, cfg.MODEL.NAME,
                                       n_saved=10, require_empty=False)
        v2_trainer.add_event_handler(Events.EPOCH_COMPLETED(every=v2_checkpoint_period), v2_checkpointer,
                                  {'model': model, 'optimizer': optimizer,
                                   'center_param': center_criterion,
                                   'optimizer_center': optimizer_center})
    except (ValueError, TypeError):
        # older ignite: requires save_interval
        v2_checkpointer = ModelCheckpoint(v2_output_dir, cfg.MODEL.NAME,
                                       save_interval=v2_checkpoint_period,
                                       n_saved=10, require_empty=False)
        v2_trainer.add_event_handler(Events.EPOCH_COMPLETED, v2_checkpointer,
                                  {'model': model, 'optimizer': optimizer,
                                   'center_param': center_criterion,
                                   'optimizer_center': optimizer_center})

    v2_timer = Timer(average=True)
    v2_timer.attach(v2_trainer, start=Events.EPOCH_STARTED, resume=Events.ITERATION_STARTED,
                 pause=Events.ITERATION_COMPLETED, step=Events.ITERATION_COMPLETED)

    RunningAverage(output_transform=lambda x: x[0]).attach(v2_trainer, 'avg_loss')
    RunningAverage(output_transform=lambda x: x[1]).attach(v2_trainer, 'avg_acc')

    v2_iter_log = [0]

    @v2_trainer.on(Events.STARTED)
    def v2_start_training(engine):
        engine.state.epoch = start_epoch

    @v2_trainer.on(Events.ITERATION_COMPLETED)
    def v2_log_training_loss(engine):
        v2_iter_log[0] += 1
        scheduler.step()

        if v2_iter_log[0] % v2_log_period == 0:
            v2_logger.info("Epoch[{}] Iter[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Lr: {:.2e}"
                        .format(engine.state.epoch, v2_iter_log[0], len(train_loader),
                                engine.state.metrics['avg_loss'], engine.state.metrics['avg_acc'],
                                scheduler.get_lr()[0]))
        if len(train_loader) == v2_iter_log[0]:
            v2_iter_log[0] = 0

    @v2_trainer.on(Events.EPOCH_COMPLETED)
    def v2_print_times(engine):
        v2_logger.info('Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]'
                    .format(engine.state.epoch, v2_timer.value() * v2_timer.step_count,
                            train_loader.batch_size / v2_timer.value()))
        v2_logger.info('-' * 10)
        v2_timer.reset()

    @v2_trainer.on(Events.EPOCH_COMPLETED)
    def v2_log_validation(engine):
        if engine.state.epoch % v2_eval_period == 0:
            torch.cuda.empty_cache()
            v2_evaluator.run(val_loader)
            torch.cuda.empty_cache()
            cmc, mAP = v2_evaluator.state.metrics['r1_mAP']
            v2_logger.info("Validation Results - Epoch: {}".format(engine.state.epoch))
            v2_logger.info("mAP: {:.1%}".format(mAP))
            for r in [1, 5, 10]:
                v2_logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

    v2_trainer.run(train_loader, max_epochs=v2_epochs)
