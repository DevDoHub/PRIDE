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


class ExpertAwareMomentumDecoupling:
    """
    ⭐⭐⭐ 创新点1: Expert-Aware Momentum Decoupling (EAMD) ⭐⭐⭐
    
    解决META多专家episodic training中的跨Expert梯度干扰问题。
    
    【本质问题】
    META采用round-robin方式轮流训练K个Expert，每个Expert的BN层在非活跃期被冻结。
    标准SGD的momentum buffer v_t = μ·v_{t-1} + g_t 会累积来自所有Expert的梯度信息。
    当Expert k 重新激活时，momentum中混合了Expert j 的梯度方向，导致参数更新偏移。
    
    简单清除momentum（之前的方法）虽能避免干扰，但过于激进——丢弃了Expert自身的
    有用历史梯度信息，等价于每次从零momentum重新开始。
    
    【EAMD方案】
    为每个Expert独立维护一套momentum buffer：
    
        v_k^{(t)} = μ · v_k^{(t-1)} + g_k^{(t)},  when Expert k is active
        θ^{(t+1)} = θ^{(t)} - η · v_k^{(t)}
    
    关键优势：
    1. 保留Expert自身的历史梯度方向（vs. 清除方法每次从0开始）
    2. 彻底隔离跨Expert的梯度干扰（vs. 标准SGD中 O(μ^{K-1}) 的干扰）
    3. 对共享参数（卷积权重）根据当前active expert选择对应buffer
    
    【理论支撑】
    在round-robin训练下，标准SGD的momentum引入 O(μ^{K-1}) 的cross-expert 
    gradient interference（K是Expert数），EAMD将其降为0。
    
    【解耦范围】
    只对共享backbone (self.base) 的参数做解耦：
    - 共享卷积权重：被所有Expert使用，获得不同方向的梯度 → 主要干扰来源
    - Expert BN参数：非活跃时被冻结，EAMD保留其历史momentum
    不解耦：
    - base_agg（聚合backbone）：始终训练，应保持完整梯度历史
    - 分类器、affine网络等：干扰较小，不解耦
    """
    
    def __init__(self, optimizer, num_experts=3):
        """
        Args:
            optimizer: SGD优化器（必须有momentum）
            num_experts: Expert数量（默认3，对应3个source domain）
        """
        self.optimizer = optimizer
        self.num_experts = num_experts
        self.current_expert = None
        self.switch_count = 0
        
        # 识别需要解耦的参数（共享backbone内的参数）
        # optimizer.param_groups 中每个group有 'name' 字段标识参数
        self.decoupled_group_indices = []
        self._decoupled_param_count = 0
        self._total_param_count = 0
        
        for i, group in enumerate(optimizer.param_groups):
            name = group.get('name', '')
            self._total_param_count += sum(p.numel() for p in group['params'])
            # 解耦条件：属于共享backbone (base.) 但不属于聚合backbone (base_agg.)
            if name.startswith('base.') and not name.startswith('base_agg.'):
                self.decoupled_group_indices.append(i)
                self._decoupled_param_count += sum(p.numel() for p in group['params'])
        
        # Per-expert momentum banks
        # momentum_banks[expert_id] = {param_id: momentum_buffer_tensor}
        self.momentum_banks = [{} for _ in range(num_experts)]
        
    def switch_expert(self, expert_id):
        """切换到指定Expert的momentum buffer
        
        在optimizer.step()之前调用。
        流程：保存当前Expert的momentum状态 → 加载目标Expert的momentum状态
        
        Args:
            expert_id: 0, 1, 或 2 (对应dominant_domain)
        """
        if expert_id == self.current_expert:
            return  # 同一个Expert，无需切换
        
        # Step 1: 保存当前Expert的momentum到其bank
        if self.current_expert is not None:
            self._save_momentum(self.current_expert)
        
        # Step 2: 加载目标Expert的momentum
        self._load_momentum(expert_id)
        
        self.current_expert = expert_id
        self.switch_count += 1
    
    def _save_momentum(self, expert_id):
        """保存当前optimizer中backbone参数的momentum buffer到Expert bank
        
        使用就地复制(copy_)避免重复内存分配
        """
        bank = self.momentum_banks[expert_id]
        for idx in self.decoupled_group_indices:
            for p in self.optimizer.param_groups[idx]['params']:
                pid = id(p)
                state = self.optimizer.state.get(p, {})
                buf = state.get('momentum_buffer', None)
                if buf is not None:
                    if pid in bank:
                        # 就地复制，避免重新分配GPU内存
                        bank[pid].copy_(buf)
                    else:
                        # 首次保存，需要分配内存
                        bank[pid] = buf.clone()
    
    def _load_momentum(self, expert_id):
        """从Expert bank加载momentum buffer到optimizer
        
        如果bank中没有某参数的momentum（Expert首次激活），则清除该参数的
        momentum buffer，等价于从零momentum开始。
        """
        bank = self.momentum_banks[expert_id]
        for idx in self.decoupled_group_indices:
            for p in self.optimizer.param_groups[idx]['params']:
                pid = id(p)
                if pid in bank:
                    # 加载Expert的历史momentum
                    if p not in self.optimizer.state:
                        self.optimizer.state[p] = {}
                    state = self.optimizer.state[p]
                    if 'momentum_buffer' in state:
                        state['momentum_buffer'].copy_(bank[pid])
                    else:
                        state['momentum_buffer'] = bank[pid].clone()
                else:
                    # Expert首次激活该参数，从零momentum开始
                    if p in self.optimizer.state and 'momentum_buffer' in self.optimizer.state[p]:
                        del self.optimizer.state[p]['momentum_buffer']
    
    def get_stats(self):
        """返回EAMD统计信息（用于日志）"""
        bank_sizes = []
        bank_memory_mb = []
        for bank in self.momentum_banks:
            bank_sizes.append(len(bank))
            mem = sum(t.numel() * t.element_size() for t in bank.values()) / (1024 * 1024)
            bank_memory_mb.append(f"{mem:.1f}MB")
        
        return {
            'decoupled_params': self._decoupled_param_count,
            'total_params': self._total_param_count,
            'decoupled_ratio': f"{self._decoupled_param_count / max(self._total_param_count, 1) * 100:.1f}%",
            'num_decoupled_groups': len(self.decoupled_group_indices),
            'switch_count': self.switch_count,
            'bank_sizes': bank_sizes,
            'bank_memory': bank_memory_mb,
        }


def _clear_momentum_for_frozen_params(optimizer, model):
    """清除被冻结参数的SGD momentum buffer（旧方法，用于消融实验）
    
    问题：过于激进，丢弃了Expert自身的有用历史梯度信息。
    已被EAMD替代，保留此函数用于消融实验（MOMENTUM_STRATEGY='clear'）。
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
                              device=None, use_fp16=False, freeze_backbone_iters=500, momentum_strategy='eamd'):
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
        momentum_strategy (str): 'eamd', 'clear', or 'none'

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
    
    # ⭐⭐⭐ 创新点1: EAMD初始化 ⭐⭐⭐
    eamd_manager = None
    if momentum_strategy == 'eamd':
        eamd_manager = ExpertAwareMomentumDecoupling(optimizer, num_experts=3)
        stats = eamd_manager.get_stats()
        logger.info(f"✅ EAMD initialized: "
                    f"decoupled {stats['decoupled_params']:,} / {stats['total_params']:,} params "
                    f"({stats['decoupled_ratio']}), "
                    f"{stats['num_decoupled_groups']} param groups")
    elif momentum_strategy == 'clear':
        logger.info("✅ Using momentum CLEARING strategy (baseline for ablation)")
    else:
        logger.info("✅ No momentum manipulation (standard SGD baseline)")
    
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
        
        # ⭐⭐⭐ 创新点1 EAMD: 在forward前确定Expert并切换momentum ⭐⭐⭐
        # 从domain_label中确定当前batch的dominant domain（即当前active Expert）
        # 这个计算与model.forward()内部的逻辑一致
        dominant_domain = int(torch.mode(domain_label)[0].item())
        
        if eamd_manager is not None:
            # EAMD: 保存上一个Expert的momentum → 加载当前Expert的momentum
            # 这确保了optimizer.step()使用的是当前Expert专属的momentum buffer
            eamd_manager.switch_expert(dominant_domain)
        
        # Forward pass (这会触发BN模式切换)
        output_dict = model(img, domain_label)
        
        # Momentum策略：
        # - EAMD: momentum切换已在forward前完成，无需额外操作
        # - Clear: 在forward后清除被冻结参数的momentum（旧方法）
        # - None: 不做任何momentum操作（标准SGD）
        if momentum_strategy == 'clear':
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
    # ⭐⭐⭐ 创新点1: EAMD配置
    momentum_strategy = cfg.SOLVER.MOMENTUM_STRATEGY if hasattr(cfg.SOLVER, 'MOMENTUM_STRATEGY') else 'eamd'
    trainer = create_supervised_trainer_with_center(model, center_criterion, optimizer, optimizer_center, loss_fn, 
                                                     cfg.SOLVER.CENTER_LOSS_WEIGHT, device=device, use_fp16=use_fp16,
                                                     freeze_backbone_iters=freeze_backbone_iters,
                                                     momentum_strategy=momentum_strategy)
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
