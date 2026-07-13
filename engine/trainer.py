# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        
        # Backward pass with PyTorch native AMP
        if use_fp16 and scaler is not None:
            scaler.scale(loss).backward()
            prev_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            
            # ⭐ 关键修复: 当 scaler 检测到 inf/nan 梯度时，跳过 center optimizer
            step_skipped = (scaler.get_scale() < prev_scale)
            if not step_skipped:
                scale = prev_scale
                for param in center_criterion.parameters():
                    if param.grad is not None:
                        param.grad.data = param.grad.data / scale * (1. / cetner_loss_weight)
                        torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
                optimizer_center.step()
            else:
                optimizer_center.zero_grad()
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
                                  probe_optimizer=None, probe_steps=1,
                                  grl_total_iters=None):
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

    # Explicitly use the duration of this run. Ignite state is not guaranteed
    # to expose max_epochs/epoch_length during the first update.
    if grl_total_iters is not None:
        grl_total_iters = max(int(grl_total_iters), 1)
        v2_logger.info(f"V2: GRL alpha schedule over {grl_total_iters} iterations")

    def _freeze_backbone_v2(actual_model):
        """冻结backbone，但豁免DIDN模块（让domain_cls在freeze期间预训练）"""
        from modeling.didn import DIDN
        for name, module in actual_model.named_children():
            if name == 'backbone':
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
                # 豁免DIDN模块：恢复train模式 + requires_grad
                for m in module.modules():
                    if isinstance(m, DIDN):
                        m.train()
                        for param in m.parameters():
                            param.requires_grad = True

    def _unfreeze_backbone_v2(actual_model):
        for name, module in actual_model.named_children():
            if name == 'backbone':
                module.train()
                for param in module.parameters():
                    param.requires_grad = True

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
    if probe_optimizer is not None:
        v2_logger.info(
            f"V2: Alternating invariant-domain probe enabled ({probe_steps} probe step(s)/batch)"
        )

    def _update_invariant_probe(output_dict, domain_labels, actual_model):
        """Train probe on detached fi, then freeze it for generator gradients."""
        if probe_optimizer is None:
            return
        aux = output_dict.get('subspace_outputs')
        module = getattr(actual_model, 'embedding_disentangler', None)
        if aux is None or module is None or not hasattr(module, 'probe_logits'):
            return

        identity_detached = aux['identity_features'].detach().float()
        module.set_probe_trainable(True)
        probe_loss = None
        for _ in range(max(int(probe_steps), 1)):
            probe_optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=False):
                probe_logits = module.probe_logits(identity_detached)
                probe_loss = F.cross_entropy(probe_logits, domain_labels)
            probe_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                module.invariant_probe.parameters(), max_norm=5.0
            )
            probe_optimizer.step()
        probe_optimizer.zero_grad()

        # Freeze probe weights, recompute logits, and retain the differentiable
        # path from the fixed strong probe back to identity_features.
        module.set_probe_trainable(False)
        aux['invariant_domain_logits'] = module.probe_logits(
            aux['identity_features']
        )
        aux['probe_train_loss'] = probe_loss.detach()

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
            actual_model.backbone.eval()
            # 豁免DIDN模块：保持train模式
            from modeling.didn import DIDN
            for m in actual_model.backbone.modules():
                if isinstance(m, DIDN):
                    m.train()

        # DIDN: update GRL alpha with DANN schedule
        if hasattr(actual_model, 'update_grl_alpha'):
            if grl_total_iters is None:
                raise ValueError("grl_total_iters must be provided for DIDN GRL scheduling")
            actual_model.update_grl_alpha(current_iter, grl_total_iters)

        optimizer.zero_grad()
        optimizer_center.zero_grad()

        img, target, target_agg, domain_label = batch
        img = img.to(device)
        target = target.to(device)
        target_agg = target_agg.to(device)
        domain_label = domain_label.to(device)

        if use_fp16 and scaler is not None:
            with torch.cuda.amp.autocast():
                output_dict = model(img, domain_label)
            _update_invariant_probe(output_dict, domain_label, actual_model)
            with torch.cuda.amp.autocast():
                loss = loss_fn(output_dict, target, target_agg)

            # NaN 诊断: 检测 forward pass 和 loss 中的 NaN
            if torch.isnan(loss) or torch.isinf(loss):
                # 追踪 NaN 来源
                _diag = []
                for k, v in output_dict.items():
                    if isinstance(v, torch.Tensor):
                        _diag.append(f"{k}: nan={v.isnan().any().item()}, inf={v.isinf().any().item()}, max={v.abs().max().item():.1f}")
                    elif isinstance(v, list):
                        for i, item in enumerate(v):
                            if isinstance(item, dict):
                                for kk, vv in item.items():
                                    if isinstance(vv, torch.Tensor) and vv.numel() > 0:
                                        _diag.append(f"{k}[{i}].{kk}: nan={vv.isnan().any().item()}, inf={vv.isinf().any().item()}, max={vv.abs().max().item():.1f}")
                v2_logger.warning(f"⚠️ NaN/Inf LOSS at iter {current_iter}, loss={loss.item()}, scale={scaler.get_scale()}")
                for d in _diag:
                    v2_logger.warning(f"  {d}")
                # 检查模型权重
                _nan_params = []
                _actual_m = model.module if hasattr(model, 'module') else model
                for name, p in _actual_m.named_parameters():
                    if p.isnan().any():
                        _nan_params.append(name)
                if _nan_params:
                    v2_logger.warning(f"  MODEL HAS NaN PARAMS: {_nan_params[:10]}")
                else:
                    v2_logger.warning(f"  Model weights: ALL CLEAN (no NaN)")
                # 检查 center
                _c_nan = sum(p.isnan().any().item() for p in center_criterion.parameters())
                v2_logger.warning(f"  Center params NaN: {_c_nan > 0}")
                # 跳过这个 batch
                optimizer.zero_grad()
                optimizer_center.zero_grad()
                module = getattr(actual_model, 'embedding_disentangler', None)
                if module is not None and hasattr(module, 'set_probe_trainable'):
                    module.set_probe_trainable(True)
                acc = (output_dict['score_agg'].max(1)[1] == target_agg).float().mean()
                return loss.item(), acc.item()

            scaler.scale(loss).backward()
            prev_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            # 分离 grad clip: DIDN 参数独立裁剪，防止被主任务大梯度等比压缩
            torch.nn.utils.clip_grad_norm_(other_params, max_norm=5.0)
            if didn_params:
                torch.nn.utils.clip_grad_norm_(didn_params, max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            # 当 scaler 检测到 inf/nan 梯度时，跳过 center optimizer 并记录
            step_skipped = (scaler.get_scale() < prev_scale)
            if not step_skipped:
                scale = prev_scale  # scale didn't change, use the original
                for param in center_criterion.parameters():
                    if param.grad is not None:
                        param.grad.data = param.grad.data / scale * (1. / center_loss_weight)
                        torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
                optimizer_center.step()
            else:
                optimizer_center.zero_grad()
                v2_logger.warning(f"⚠️ Scaler detected inf grads at iter {current_iter}, "
                                  f"scale: {prev_scale} → {scaler.get_scale()}, skipping both optimizers")

            # Post-step NaN check: 检测 optimizer step 是否写入了 NaN
            _actual_m = model.module if hasattr(model, 'module') else model
            _has_nan_weight = False
            for name, p in _actual_m.named_parameters():
                if p.isnan().any():
                    v2_logger.error(f"💀 NaN in MODEL WEIGHT after step at iter {current_iter}: {name}")
                    _has_nan_weight = True
                    break
            if _has_nan_weight:
                v2_logger.error(f"  step_skipped={step_skipped}, scale={scaler.get_scale()}")
        else:
            output_dict = model(img, domain_label)
            _update_invariant_probe(output_dict, domain_label, actual_model)
            loss = loss_fn(output_dict, target, target_agg)

            loss.backward()
            # 分离 grad clip: DIDN 参数独立裁剪
            torch.nn.utils.clip_grad_norm_(other_params, max_norm=5.0)
            if didn_params:
                torch.nn.utils.clip_grad_norm_(didn_params, max_norm=5.0)
            optimizer.step()

            for param in center_criterion.parameters():
                if param.grad is not None:
                    param.grad.data *= (1. / center_loss_weight)
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()

        module = getattr(actual_model, 'embedding_disentangler', None)
        if module is not None and hasattr(module, 'set_probe_trainable'):
            module.set_probe_trainable(True)

        acc = (output_dict['score_agg'].max(1)[1] == target_agg).float().mean()
        return loss.item(), acc.item()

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
                optimizer, optimizer_center, scheduler, loss_fn, num_query, start_epoch,
                probe_optimizer=None, probe_steps=1):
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

    # Resume时跳过backbone freeze (仅冷启动需要)
    if start_epoch > 0:
        v2_logger.info(f"V2: Resuming from epoch {start_epoch}, skipping backbone freeze")
        v2_freeze_iters = 0

    v2_trainer = create_supervised_trainer_v2(
        model, center_criterion, optimizer, optimizer_center, loss_fn,
        cfg.SOLVER.CENTER_LOSS_WEIGHT, device=v2_device, use_fp16=v2_use_fp16,
        freeze_backbone_iters=v2_freeze_iters,
        probe_optimizer=probe_optimizer, probe_steps=probe_steps,
        grl_total_iters=v2_epochs * len(train_loader))

    v2_evaluator = create_supervised_evaluator_v2(
        model,
        metrics={'r1_mAP': R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)},
        device=v2_device)

    v2_checkpoint_objects = {
        'model': model,
        'optimizer': optimizer,
        'center_param': center_criterion,
        'optimizer_center': optimizer_center,
    }
    if probe_optimizer is not None:
        v2_checkpoint_objects['probe_optimizer'] = probe_optimizer

    try:
        # newer ignite: no save_interval param
        v2_checkpointer = ModelCheckpoint(v2_output_dir, cfg.MODEL.NAME,
                                       n_saved=10, require_empty=False)
        v2_trainer.add_event_handler(Events.EPOCH_COMPLETED(every=v2_checkpoint_period), v2_checkpointer,
                                  v2_checkpoint_objects)
    except (ValueError, TypeError):
        # older ignite: requires save_interval
        v2_checkpointer = ModelCheckpoint(v2_output_dir, cfg.MODEL.NAME,
                                       save_interval=v2_checkpoint_period,
                                       n_saved=10, require_empty=False)
        v2_trainer.add_event_handler(Events.EPOCH_COMPLETED, v2_checkpointer,
                                  v2_checkpoint_objects)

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
            v2_evaluator.run(val_loader)
            cmc, mAP = v2_evaluator.state.metrics['r1_mAP']
            v2_logger.info("Validation Results - Epoch: {}".format(engine.state.epoch))
            v2_logger.info("mAP: {:.1%}".format(mAP))
            for r in [1, 5, 10]:
                v2_logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))

    v2_trainer.run(train_loader, max_epochs=v2_epochs)
