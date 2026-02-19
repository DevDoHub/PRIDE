# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import logging

import torch
import torch.nn as nn
from ignite.engine import Engine, Events
from ignite.handlers import ModelCheckpoint, Timer
from ignite.metrics import RunningAverage

from utils.reid_metric import R1_mAP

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
                              device=None, use_fp16=False, freeze_backbone_iters=500, conflict_logger=None,
                              expert_div_loss_fn=None, domain_suppress_loss_fn=None):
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
    _current_epoch = [1]  # 供 conflict_logger 使用，由外部 epoch handler 更新
    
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
        optimizer.zero_grad()
        optimizer_center.zero_grad()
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

        # ⭐ Expert BN Diversity Loss：最大化 Expert 间 BN 参数距离，防止 Expert collapse
        if expert_div_loss_fn is not None:
            _active_domain = int(domain_label[0].item())
            div_loss = expert_div_loss_fn(_active_domain)
            loss = loss + div_loss
        
        # ⭐ Domain Drift Projection: iteration级日志（投影在model forward中已完成）
        if domain_suppress_loss_fn is not None and current_iter % 100 == 0:
            actual_model = model.module if hasattr(model, 'module') else model
            dp = getattr(actual_model, 'drift_projection', None)
            if dp is not None and dp.drift_basis_initialized:
                logger.info(f"  [DriftProjection] iter={current_iter}: "
                           f"proj_ratio={dp.last_proj_ratio:.4f}, "
                           f"proj_norm={dp.last_proj_norm:.4f}")

        # Backward pass with PyTorch native AMP
        if use_fp16 and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # ⭐ Conflict logging: unscale 后梯度已还原成真实值，此时 snapshot
            if conflict_logger is not None:
                _domain_id = int(domain_label[0].item())
                conflict_logger.after_backward(_domain_id, _current_epoch[0], current_iter)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            
            # For center loss with AMP: manually handle gradient unscaling
            # The scaler's scale factor is stored in scaler.get_scale()
            scale = scaler.get_scale()
            for param in center_criterion.parameters():
                if param.grad is not None:
                    # First unscale (divide by scale), then apply center loss weight scaling
                    param.grad.data = param.grad.data / scale * (1. / cetner_loss_weight)
                    # Clip center gradients to prevent explosion
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()
        else:
            loss.backward()
            # ⭐ Conflict logging: FP32 路径，backward 后梯度直接可用
            if conflict_logger is not None:
                _domain_id = int(domain_label[0].item())
                conflict_logger.after_backward(_domain_id, _current_epoch[0], current_iter)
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

    trainer = Engine(_update)
    trainer._conflict_current_epoch = _current_epoch  # 暴露给外部 epoch handler 更新
    return trainer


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
        start_epoch,
        conflict_logger=None,
        expert_div_loss_fn=None,
        cka_logger=None,
        domain_suppress_loss_fn=None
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
                                                     freeze_backbone_iters=freeze_backbone_iters,
                                                     conflict_logger=conflict_logger,
                                                     expert_div_loss_fn=expert_div_loss_fn,
                                                     domain_suppress_loss_fn=domain_suppress_loss_fn)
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

    @trainer.on(Events.EPOCH_STARTED)
    def update_conflict_epoch(engine):
        # 同步当前 epoch 到 conflict_logger（_update 闭包中的 _current_epoch 共享引用）
        if conflict_logger is not None:
            trainer._conflict_current_epoch[0] = engine.state.epoch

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
    def log_conflict_summary_and_validate(engine):
        # 每 epoch 结束：打印 conflict 摘要
        if conflict_logger is not None:
            conflict_logger.print_summary(engine.state.epoch)
        # ⭐ Expert BN 相似度日志（collapse 诊断，每 epoch 打印）
        if expert_div_loss_fn is not None:
            expert_div_loss_fn.log_similarity(engine.state.epoch)
        # ⭐ Domain Drift Projection 日志
        if domain_suppress_loss_fn is not None:
            actual_model = model.module if hasattr(model, 'module') else model
            dp = getattr(actual_model, 'drift_projection', None)
            if dp is not None:
                dp.log_status(engine.state.epoch)
        # 定期 validation
        if engine.state.epoch % eval_period == 0:
            evaluator.run(val_loader)
            cmc, mAP = evaluator.state.metrics['r1_mAP']
            logger.info("Validation Results - Epoch: {}".format(engine.state.epoch))
            logger.info("mAP: {:.1%}".format(mAP))
            for r in [1, 5, 10]:
                logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
            # ⭐ Feature CKA：测量 Expert 特征子空间相似度
            if cka_logger is not None:
                cka_logger.compute_and_log(engine.state.epoch, mAP=mAP)
            # ⭐ 记录 mAP 到 conflict logger
            if conflict_logger is not None:
                conflict_logger.after_eval(engine.state.epoch, mAP)

    @trainer.on(Events.COMPLETED)
    def save_conflict_data(engine):
        if conflict_logger is not None:
            conflict_logger.save(output_dir)
        if cka_logger is not None:
            cka_logger.save(output_dir)

    trainer.run(train_loader, max_epochs=epochs)
