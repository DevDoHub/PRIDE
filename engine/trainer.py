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


class ExpertAwareMomentumDecoupler:
    """Expert-Aware Momentum Decoupling (EAMD)
    
    ⭐⭐⭐ 创新点1: 优化器层面的跨Expert梯度干扰消除 ⭐⭐⭐
    
    为每个Expert独立维护一套优化器状态(momentum buffer等),
    消除多Expert episodic training中的跨Expert梯度干扰。
    
    ═══════════════════════════════════════════════════════════
    核心改进 vs. 简单清除momentum buffer (baseline方法):
    ═══════════════════════════════════════════════════════════
    
    简单清除(baseline)的两个缺陷:
      1. Expert重新激活时momentum从零开始 → 丢失了自身历史梯度信息
      2. 共享参数(conv权重)的momentum不处理 → 跨Expert梯度干扰仍存在
      
    EAMD(ours)的两个优势:
      1. Expert重新激活时恢复自己的momentum → 保留了自身梯度动量方向  
      2. 共享参数也维护独立momentum → 彻底消除跨Expert干扰
    
    ═══════════════════════════════════════════════════════════
    数学分析:
    ═══════════════════════════════════════════════════════════
    
    标准SGD:
      v_t = μ · v_{t-1} + g_t
      其中 v_{t-1} 可能来自不同Expert的梯度累积
      
    EAMD:
      v_k^(t) = μ · v_k^(t-1) + g_k^(t)  (当Expert k活跃时)
      θ^(t+1) = θ^(t) - η · v_k^(t)
      
      v_k 只包含Expert k的梯度历史,彻底解耦
    
    可证明: 在round-robin训练下(K个Expert轮流),
      标准SGD引入 O(μ^{K-1}) 的cross-expert gradient interference,
      而EAMD将其降为0。
      
    也适用于Adam/AdamW: 同时解耦 exp_avg(一阶矩) 和 exp_avg_sq(二阶矩),
    防止不同Expert的梯度量级互相影响自适应学习率估计。
    """
    
    def __init__(self, optimizer, num_experts=3, logger=None):
        """
        Args:
            optimizer: 主优化器 (SGD/Adam/AdamW)
            num_experts: Expert数量 (默认3)
            logger: 日志记录器
        """
        self.optimizer = optimizer
        self.num_experts = num_experts
        self.logger = logger
        
        # momentum_banks[k] = {param_id: {state_key: value}}
        # 每个Expert维护独立的optimizer state bank
        self.momentum_banks = [{} for _ in range(num_experts)]
        
        # 跟踪上一个活跃的Expert
        self.last_expert_id = None
        
        # 统计信息
        self.switch_count = 0
        self.total_steps = 0
        
        if logger:
            # 统计被管理的参数数量
            num_params = sum(len(g['params']) for g in optimizer.param_groups)
            opt_type = type(optimizer).__name__
            logger.info(
                f"✅ EAMD initialized: {num_experts} experts, "
                f"{num_params} params managed, optimizer={opt_type}"
            )
    
    def step(self, current_expert_id):
        """在optimizer.step()之前调用, 检测Expert切换并执行state swap
        
        工作流程:
        1. 检测当前Expert是否与上一个不同
        2. 如果切换: 保存上一个Expert的state → 恢复当前Expert的state
        3. 如果未切换: 无操作(零开销)
        
        Args:
            current_expert_id: 当前活跃Expert (0=Expert1, 1=Expert2, 2=Expert3)
        """
        self.total_steps += 1
        
        if self.last_expert_id is not None and self.last_expert_id != current_expert_id:
            # Expert切换了，执行momentum swap
            self._save_state(self.last_expert_id)
            self._restore_state(current_expert_id)
            self.switch_count += 1
            
            # 前10次切换打印日志,之后每100次打印一次
            if self.logger and (self.switch_count <= 10 or self.switch_count % 100 == 0):
                saved_params = len(self.momentum_banks[self.last_expert_id])
                restored_params = len(self.momentum_banks[current_expert_id])
                self.logger.info(
                    f"🔄 EAMD: Expert {self.last_expert_id}→{current_expert_id} "
                    f"(swap #{self.switch_count}, iter {self.total_steps}, "
                    f"saved={saved_params}, restored={restored_params} params)"
                )
        
        self.last_expert_id = current_expert_id
    
    def _save_state(self, expert_id):
        """保存当前optimizer中所有参数的state到expert_id的bank
        
        保存所有tensor类型的state (SGD: momentum_buffer; Adam: exp_avg, exp_avg_sq)
        以及标量state (如Adam的step计数器)
        """
        bank = self.momentum_banks[expert_id]
        for group in self.optimizer.param_groups:
            for param in group['params']:
                pid = id(param)
                if param in self.optimizer.state:
                    state = self.optimizer.state[param]
                    saved = {}
                    for key, val in state.items():
                        if isinstance(val, torch.Tensor):
                            saved[key] = val.clone()
                        else:
                            # 标量状态(如Adam的step counter)也保存
                            saved[key] = val
                    if saved:
                        bank[pid] = saved
    
    def _restore_state(self, expert_id):
        """从expert_id的bank恢复optimizer state
        
        如果该Expert有保存的state → 恢复(Expert保留了自身的梯度历史)
        如果该Expert首次激活 → 清除现有state(从零开始,类似warm start)
        """
        bank = self.momentum_banks[expert_id]
        for group in self.optimizer.param_groups:
            for param in group['params']:
                pid = id(param)
                if pid in bank:
                    # 恢复Expert自身保存的state
                    if param not in self.optimizer.state:
                        self.optimizer.state[param] = {}
                    saved = bank[pid]
                    for key, val in saved.items():
                        if isinstance(val, torch.Tensor):
                            self.optimizer.state[param][key] = val.clone()
                        else:
                            self.optimizer.state[param][key] = val
                else:
                    # Expert首次激活,没有保存的state
                    # 清除现有momentum让SGD从零开始(equivalent to fresh start)
                    if param in self.optimizer.state:
                        keys_to_remove = [
                            k for k, v in self.optimizer.state[param].items()
                            if isinstance(v, torch.Tensor)
                        ]
                        for k in keys_to_remove:
                            del self.optimizer.state[param][k]
    
    def get_stats(self):
        """返回EAMD运行统计信息"""
        bank_sizes = []
        for bank in self.momentum_banks:
            total_tensors = sum(
                sum(1 for v in state.values() if isinstance(v, torch.Tensor))
                for state in bank.values()
            )
            bank_sizes.append(total_tensors)
        return {
            'total_steps': self.total_steps,
            'switch_count': self.switch_count,
            'bank_sizes': bank_sizes,
            'last_expert_id': self.last_expert_id
        }


def _clear_momentum_for_frozen_params(optimizer, model):
    """[Legacy] 清除被冻结参数的SGD momentum buffer
    
    ⚠️ 已被 ExpertAwareMomentumDecoupler (EAMD) 替代
    保留此函数用于禁用EAMD时的fallback
    """
    if not hasattr(optimizer, 'state'):
        return
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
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
                              eamd_enabled=True, num_experts=3):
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
        eamd_enabled (bool): whether to use Expert-Aware Momentum Decoupling (创新点1)
        num_experts (int): number of experts for EAMD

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
    
    # ⭐⭐⭐ 创新点1: EAMD (Expert-Aware Momentum Decoupling) ⭐⭐⭐
    if eamd_enabled:
        eamd = ExpertAwareMomentumDecoupler(optimizer, num_experts=num_experts, logger=logger)
    else:
        eamd = None
        logger.info("⚠️ EAMD disabled, using legacy momentum clearing")
    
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
        
        # ⭐⭐⭐ 创新点1: EAMD — 在forward前确定expert并执行momentum swap ⭐⭐⭐
        # 必须在forward之前swap，因为optimizer.step()需要使用正确expert的momentum
        dominant_domain = int(torch.mode(domain_label)[0].item())
        if eamd is not None:
            eamd.step(dominant_domain)
        
        # Forward pass (这会触发BN模式切换)
        output_dict = model(img, domain_label)
        
        # Legacy momentum clearing (仅在EAMD禁用时使用)
        if eamd is None:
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
    # ⭐ 创新点1: EAMD
    eamd_enabled = getattr(cfg.SOLVER, 'EAMD_ENABLED', True)
    num_experts = getattr(cfg.MODEL, 'NUM_EXPERTS', 3)
    trainer = create_supervised_trainer_with_center(model, center_criterion, optimizer, optimizer_center, loss_fn, 
                                                     cfg.SOLVER.CENTER_LOSS_WEIGHT, device=device, use_fp16=use_fp16,
                                                     freeze_backbone_iters=freeze_backbone_iters,
                                                     eamd_enabled=eamd_enabled, num_experts=num_experts)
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
