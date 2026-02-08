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
                              device=None, use_fp16=False, freeze_backbone_iters=500,
                              asp_cfg=None):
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
        asp_cfg (dict or None): ASP configuration dict with keys:
            enabled, epsilon_mu, epsilon_sigma, alpha, lambda_, start_epoch

    Returns:
        Engine: a trainer engine with supervised update function
    """
    logger = logging.getLogger("reid_baseline.train")
    
    # ⭐ ASP: Adversarial Statistics Perturbation 配置 ⭐
    asp_enabled = asp_cfg.get('enabled', False) if asp_cfg else False
    asp_epsilon_mu_max = asp_cfg.get('epsilon_mu', 0.1) if asp_cfg else 0.1
    asp_epsilon_sigma_max = asp_cfg.get('epsilon_sigma', 0.1) if asp_cfg else 0.1
    asp_alpha = asp_cfg.get('alpha', 1.0) if asp_cfg else 1.0
    asp_lambda = asp_cfg.get('lambda_', 0.2) if asp_cfg else 0.2
    asp_start_epoch = asp_cfg.get('start_epoch', 10) if asp_cfg else 10
    asp_warmup_epochs = asp_cfg.get('warmup_epochs', 30) if asp_cfg else 30
    asp_max_epochs = asp_cfg.get('max_epochs', 120) if asp_cfg else 120
    if asp_enabled:
        logger.info(f"✅ ASP enabled (Progressive): ε_μ_max={asp_epsilon_mu_max}, ε_σ_max={asp_epsilon_sigma_max}, "
                     f"α={asp_alpha}, λ={asp_lambda}, start={asp_start_epoch}, warmup={asp_warmup_epochs}epochs")
        # 创建独立的triplet loss用于ASP (与正常训练相同margin)
        from layers.triplet_loss import TripletLoss, CrossEntropyLabelSmooth
        asp_triplet = TripletLoss(margin=0.3)
    asp_loss_log = [0.0, 0.0]  # [loss_value, current_epsilon] 用于日志记录
    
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
        
        # ✅ AMP关键修复: Forward + Loss 在 autocast 下运行，激活值以FP16存储
        # 之前只有scaler没有autocast，forward实际以FP32运行，浪费显存
        with torch.cuda.amp.autocast(enabled=use_fp16):
            # Forward pass (这会触发BN模式切换)
            output_dict = model(img, domain_label)
            
            # 清除被冻结参数的momentum buffer
            _clear_momentum_for_frozen_params(optimizer, model)
            
            # Extract outputs
            score_expert = output_dict['score_expert']
            score_final = output_dict['score_final']
            score_agg = output_dict['score_agg']
            feat_expert = output_dict['feat_expert']
            feat_final = output_dict['feat_final']
            feat_agg = output_dict['feat_agg']
            feat_expert_before_bn = output_dict.get('feat_expert_before_bn', feat_expert)
            feat_final_before_bn = output_dict.get('feat_final_before_bn', feat_final)
            feat_agg_before_bn = output_dict.get('feat_agg_before_bn', feat_agg)
            
            # Calculate loss
            loss = loss_fn(score_expert, score_final, score_agg, 
                          feat_expert, feat_final, feat_agg,
                          target, target_agg, domain_label,
                          feat_expert_before_bn, feat_final_before_bn, feat_agg_before_bn)
        
        # ✅ 优化显存：先backward正常loss，清空计算图
        if use_fp16 and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # 清空正常forward的激活值，为ASP腾出显存
        torch.cuda.empty_cache()
        
        # ============ ASP: Adversarial Statistics Perturbation ============
        # Min-Max优化：在BN统计量空间中找到最难的虚拟域来增强训练
        # 仅在 asp_enabled=True 且 当前epoch >= asp_start_epoch 时启用
        current_epoch = engine.state.epoch if hasattr(engine.state, 'epoch') else 0
        
        if asp_enabled and current_epoch >= asp_start_epoch:
            # ✅ 渐进式扰动：epsilon从0线性增长到max
            # epoch 10→40: 0→max, epoch 40→120: 保持max
            asp_progress = min((current_epoch - asp_start_epoch) / max(asp_warmup_epochs, 1), 1.0)
            asp_epsilon_mu = asp_epsilon_mu_max * asp_progress
            asp_epsilon_sigma = asp_epsilon_sigma_max * asp_progress
            # λ也渐进增长，避免突然引入大扰动
            asp_lambda_cur = asp_lambda * asp_progress
            
            dominant_domain = output_dict.get('dominant_domain', 0)
            expert_id = dominant_domain + 1
            
            # ✅ 修复：img已经在正常forward中被normalize过了，ASP不需要再normalize
            # 正常forward: model(img, ...) → 内部已做pixel normalize
            # ASP forward直接用原始img即可，因为asp_forward内部会自己normalize
            
            # --- Inner Max: 找到最优扰动方向 ---
            # Step 1: 创建零初始化的扰动张量 (requires_grad=True)
            perturbations = actual_model._create_asp_perturbations(expert_id, img.device)
            
            # Step 2: 用零扰动做前向 (只对perturbations保留计算图)
            with torch.cuda.amp.autocast(enabled=use_fp16), torch.set_grad_enabled(True):
                feat_asp_zero = actual_model.asp_forward(img, expert_id, perturbations)
                
                # Step 3: 计算对抗loss (用triplet loss作为度量)
                asp_loss_inner = asp_triplet(feat_asp_zero, target)[0]
                
                # Step 4: 对扰动张量求梯度 (FGSM)
                all_deltas = []
                for key in perturbations:
                    all_deltas.extend(perturbations[key])  # (delta_mu, delta_sigma) pairs
                
                grads = torch.autograd.grad(asp_loss_inner, all_deltas, 
                                             allow_unused=True, retain_graph=False)
            
            # Step 5: 单步PGD更新扰动 -> 对抗扰动
            adv_perturbations = {}
            idx = 0
            for key in perturbations:
                delta_mu, delta_sigma = perturbations[key]
                g_mu = grads[idx] if (idx < len(grads) and grads[idx] is not None) else torch.zeros_like(delta_mu)
                g_sigma = grads[idx + 1] if (idx + 1 < len(grads) and grads[idx + 1] is not None) else torch.zeros_like(delta_sigma)
                # FGSM: delta = alpha * epsilon * sign(grad), 然后clip到[-epsilon, epsilon]
                adv_mu = (asp_alpha * asp_epsilon_mu * g_mu.sign()).clamp(-asp_epsilon_mu, asp_epsilon_mu).detach()
                adv_sigma = (asp_alpha * asp_epsilon_sigma * g_sigma.sign()).clamp(-asp_epsilon_sigma, asp_epsilon_sigma).detach()
                adv_perturbations[key] = (adv_mu, adv_sigma)
                idx += 2
            
            # --- Outer Min: 用对抗扰动训练模型 ---
            with torch.cuda.amp.autocast(enabled=use_fp16):
                # Step 6: 用对抗扰动做前向 (特征需要梯度回传到模型参数)
                feat_asp_adv = actual_model.asp_forward(img, expert_id, adv_perturbations)
                
                # Step 7: 计算对抗loss (triplet + CE)
                asp_loss_triplet = asp_triplet(feat_asp_adv, target)[0]
                
                # CE loss: 需要通过bottleneck BN和classifier
                bottleneck = getattr(actual_model, f'bottleneck_expert{expert_id}')
                classifier = getattr(actual_model, f'classifier_expert{expert_id}')
                feat_asp_after_bn = bottleneck(feat_asp_adv)
                score_asp = classifier(feat_asp_after_bn)
                asp_loss_ce = torch.nn.functional.cross_entropy(score_asp, target)
                
                asp_loss = asp_lambda_cur * (asp_loss_triplet + asp_loss_ce)
                asp_loss = torch.clamp(asp_loss, max=5.0)
            
            asp_loss_log[0] = asp_loss.item()
            asp_loss_log[1] = asp_epsilon_mu  # 记录当前epsilon用于日志
            
            # ✅ 优化：ASP的backward独立进行（正常loss已经backward了）
            if use_fp16 and scaler is not None:
                scaler.scale(asp_loss).backward()
            else:
                asp_loss.backward()
        else:
            asp_loss_log[0] = 0.0
        
        # Optimizer step (合并正常loss和ASP loss的梯度)
        # ⭐ 注意：正常loss和ASP loss都已经backward，梯度已累积
        if use_fp16 and scaler is not None:
            # 梯度已经scaled，直接unscale和step
            scaler.unscale_(optimizer)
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
            # Non-AMP path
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
        
        # 返回loss用于logging (正常loss + ASP loss)
        total_loss_value = loss.item() + asp_loss_log[0]
        return total_loss_value, acc.item()

    return Engine(_update), asp_loss_log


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
    
    # ⭐ ASP: Adversarial Statistics Perturbation 配置
    asp_cfg = None
    asp_enabled = False  # 用于log handler访问
    if hasattr(cfg.SOLVER, 'ASP_ENABLED') and cfg.SOLVER.ASP_ENABLED:
        asp_cfg = {
            'enabled': True,
            'epsilon_mu': cfg.SOLVER.ASP_EPSILON_MU,
            'epsilon_sigma': cfg.SOLVER.ASP_EPSILON_SIGMA,
            'alpha': cfg.SOLVER.ASP_ALPHA,
            'lambda_': cfg.SOLVER.ASP_LAMBDA,
            'start_epoch': cfg.SOLVER.ASP_START_EPOCH,
            'warmup_epochs': getattr(cfg.SOLVER, 'ASP_WARMUP_EPOCHS', 30),
            'max_epochs': cfg.SOLVER.MAX_EPOCHS,
        }
        asp_enabled = True
    
    trainer, asp_loss_log = create_supervised_trainer_with_center(model, center_criterion, optimizer, optimizer_center, loss_fn, 
                                                     cfg.SOLVER.CENTER_LOSS_WEIGHT, device=device, use_fp16=use_fp16,
                                                     freeze_backbone_iters=freeze_backbone_iters,
                                                     asp_cfg=asp_cfg)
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
            asp_info = f", ASP: {asp_loss_log[0]:.3f}(ε={asp_loss_log[1]:.3f})" if asp_enabled and asp_loss_log[0] > 0 else (", ASP: off" if asp_enabled else "")
            logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}{}".format(
                        engine.state.epoch, ITER, len(train_loader),
                        engine.state.metrics['avg_loss'], engine.state.metrics['avg_acc'],
                        scheduler.get_lr()[0], asp_info))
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
