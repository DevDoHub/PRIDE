# encoding: utf-8
"""
CDN Trainer v6: Training loop for Continuous Domain Normalization.

Training procedure per batch (from domain D_k):
  1. CDN branch: forward with z_k -> CE + Triplet (domain-specific)
  2. Global branch: forward -> CE + Triplet (global)
  3. Center loss on CDN features
  4. [v6 NEW] z-alignment loss: MSE(z_pred, z_k.detach())

v6: Adds StyleEncoder + DomainPredictor for adaptive z prediction.
Training losses same as v4 + z-alignment loss.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from ignite.engine import Engine, Events
from ignite.handlers import ModelCheckpoint, Timer
from ignite.metrics import RunningAverage

from utils.reid_metric import R1_mAP

logger = logging.getLogger("reid_baseline.train")

global ITER
ITER = 0


def _get_pair_distances(feat, target):
    """Compute hardest positive and negative distances for each sample.
    Same as META's _get_pair_distances in layers/__init__.py.
    
    Args:
        feat: (N, D) feature tensor
        target: (N,) label tensor (domain-local IDs)
    Returns:
        dist_ap: (N,) hardest positive distance per sample
        dist_an: (N,) hardest negative distance per sample
        Both None if batch has < 2 classes
    """
    N = feat.size(0)
    # Pairwise L2 distances
    dist_mat = torch.cdist(feat.unsqueeze(0), feat.unsqueeze(0)).squeeze(0)  # (N, N)
    
    # Masks for positive and negative pairs
    is_pos = target.unsqueeze(0).eq(target.unsqueeze(1))   # (N, N)
    is_neg = target.unsqueeze(0).ne(target.unsqueeze(1))   # (N, N)
    
    # Remove self-pairs from positive
    is_pos = is_pos & ~torch.eye(N, dtype=torch.bool, device=feat.device)
    
    if not is_pos.any() or not is_neg.any():
        return None, None
    
    # Hardest positive: max distance among positives
    dist_ap = dist_mat.clone()
    dist_ap[~is_pos] = 0.0
    dist_ap = dist_ap.max(dim=1)[0]  # (N,)
    
    # Hardest negative: min distance among negatives
    dist_an = dist_mat.clone()
    dist_an[~is_neg] = float('inf')
    dist_an = dist_an.min(dim=1)[0]  # (N,)
    
    return dist_ap, dist_an


def create_cdn_trainer(model, center_criterion, optimizer, optimizer_center,
                       loss_fn, center_loss_weight, cfg, device=None):
    """Create CDN training engine (v6: v4 losses + z-alignment).
    
    Args:
        model: CDNBaseline instance
        center_criterion: CenterLoss
        optimizer: main optimizer
        optimizer_center: center loss optimizer
        loss_fn: tuple of (xent_expert_list, xent_global, triplet)
        center_loss_weight: weight for center loss
        cfg: config
        device: cuda device
    """
    if device:
        model.to(device)
    if device and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    xent_expert_list, xent_global, triplet = loss_fn
    
    use_fp16 = getattr(cfg.SOLVER, 'FP16_ENABLED', False)
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    
    # v6: z-prediction alignment loss weight
    z_pred_loss_weight = getattr(cfg.CDN, 'Z_PRED_LOSS_WEIGHT', 1.0)
    
    freeze_backbone_iters = getattr(cfg.SOLVER, 'FREEZE_BACKBONE_ITERS', 500)
    freeze_z_epochs = cfg.CDN.FREEZE_Z_EPOCHS
    
    iteration_counter = [0]
    backbone_frozen = [False]
    backbone_unfrozen = [False]
    
    def _freeze_backbone(actual_model):
        for name, module in actual_model.named_children():
            if name in ('base', 'base_agg'):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
    
    def _unfreeze_backbone(actual_model):
        for name, module in actual_model.named_children():
            if name in ('base', 'base_agg'):
                module.train()
                for param in module.parameters():
                    param.requires_grad = True

    def _update(engine, batch):
        iteration_counter[0] += 1
        current_iter = iteration_counter[0]
        current_epoch = engine.state.epoch
        
        actual_model = model.module if hasattr(model, 'module') else model
        
        # === Backbone freeze warmup ===
        if freeze_backbone_iters > 0:
            if current_iter <= freeze_backbone_iters:
                if not backbone_frozen[0]:
                    _freeze_backbone(actual_model)
                    backbone_frozen[0] = True
                    logger.info(f"Backbone FROZEN for warmup (iter 1-{freeze_backbone_iters})")
            elif not backbone_unfrozen[0]:
                _unfreeze_backbone(actual_model)
                backbone_unfrozen[0] = True
                logger.info(f"Backbone UNFROZEN at iter {current_iter}")
        
        model.train()
        if freeze_backbone_iters > 0 and current_iter <= freeze_backbone_iters:
            for name, module in actual_model.named_children():
                if name in ('base', 'base_agg'):
                    module.eval()
        
        # === Freeze domain embeddings for first N epochs ===
        if current_epoch <= freeze_z_epochs:
            actual_model.domain_embeddings.requires_grad_(False)
        else:
            actual_model.domain_embeddings.requires_grad_(True)
        
        optimizer.zero_grad()
        optimizer_center.zero_grad()
        
        img, target, target_agg, domain_label = batch
        img = img.to(device)
        target = target.to(device)
        target_agg = target_agg.to(device)
        domain_label = domain_label.to(device)
        
        # === Forward pass (v6: CDN + Global + z_pred) ===
        with torch.cuda.amp.autocast(enabled=use_fp16):
            output = model(img, domain_label, is_train=True)
        
        # Cast all features to float32 for loss computation (required for AMP)
        score_cdn = output['score_cdn'].float()
        score_agg = output['score_agg'].float()
        feat_cdn = output['feat_cdn'].float()
        feat_agg = output['feat_agg'].float()
        feat_cdn_before = output['feat_cdn_before_bn'].float()
        feat_agg_before = output['feat_agg_before_bn'].float()
        
        # === Loss computation (v4 losses + v6 z-alignment) ===
        # 1. CDN branch: CE (domain-specific) + Triplet (domain-local)
        dominant_domain = output['dominant_domain']
        xent_expert = xent_expert_list[dominant_domain]
        loss_cls_cdn = xent_expert(score_cdn, target)
        loss_tri_cdn = triplet(feat_cdn_before, target)[0]
        
        # 2. Global branch: CE + Triplet (global IDs)
        loss_cls_agg = xent_global(score_agg, target_agg)
        loss_tri_agg = triplet(feat_agg_before, target_agg)[0]
        
        # 3. Center loss on CDN features (global IDs, matches META)
        loss_center = center_loss_weight * center_criterion(feat_cdn, target_agg)
        
        # 4. [v6] z-alignment loss: teach predictor to map style → domain z
        z_pred = output['z_pred'].float()      # (N, domain_dim)
        z_target = output['z_target'].float()  # (domain_dim,) detached
        z_target_expanded = z_target.unsqueeze(0).expand_as(z_pred)  # (N, domain_dim)
        loss_z = F.mse_loss(z_pred, z_target_expanded)
        
        total_loss = (loss_cls_cdn + loss_tri_cdn +
                      loss_cls_agg + loss_tri_agg +
                      loss_center +
                      z_pred_loss_weight * loss_z)
        
        # === Backward (outside autocast) ===
        if use_fp16 and scaler is not None:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            scale = scaler.get_scale()
            for param in center_criterion.parameters():
                if param.grad is not None:
                    param.grad.data = param.grad.data / scale * (1.0 / center_loss_weight)
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            for param in center_criterion.parameters():
                if param.grad is not None:
                    param.grad.data *= (1.0 / center_loss_weight)
                    torch.nn.utils.clip_grad_norm_([param], max_norm=10.0)
            optimizer_center.step()
        
        # Log both CDN and Global accuracy + z loss
        acc_agg = (score_agg.max(1)[1] == target_agg).float().mean()
        acc_cdn = (score_cdn.max(1)[1] == target).float().mean()
        return total_loss.item(), acc_agg.item(), acc_cdn.item(), loss_z.item()
    
    return Engine(_update)


def create_cdn_evaluator(model, metrics, device=None):
    """Create CDN evaluation engine."""
    if device:
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model.to(device)
    
    def _inference(engine, batch):
        model.eval()
        with torch.no_grad():
            data, pids, camids = batch
            data = data.to(device)
            B = data.size(0)
            domain = torch.zeros(B, dtype=torch.long, device=data.device)
            feat = model(data, domain, is_train=False)
            return feat, pids, camids
    
    engine = Engine(_inference)
    for name, metric in metrics.items():
        metric.attach(engine, name)
    return engine


def do_train_cdn(cfg, model, center_criterion, train_loader, val_loader,
                 optimizer, optimizer_center, scheduler, loss_fn,
                 num_query, start_epoch):
    """CDN training loop."""
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD
    output_dir = cfg.OUTPUT_DIR
    device = cfg.MODEL.DEVICE
    epochs = cfg.SOLVER.MAX_EPOCHS
    
    logger.info("Start CDN training")
    
    use_fp16 = getattr(cfg.SOLVER, 'FP16_ENABLED', False)
    
    # Create loss functions
    from layers.triplet_loss import TripletLoss, CrossEntropyLabelSmooth
    
    actual_model = model.module if hasattr(model, 'module') else model
    domain_num_classes = actual_model.domain_num_classes
    num_classes_global = actual_model.num_classes
    
    # Domain-specific CE for CDN branch (like META Expert)
    xent_expert_list = [
        CrossEntropyLabelSmooth(num_classes=nc) for nc in domain_num_classes
    ]
    # Global CE for Aggregation branch
    xent_global = CrossEntropyLabelSmooth(num_classes=num_classes_global)
    triplet = TripletLoss(cfg.SOLVER.MARGIN)
    
    logger.info(f"CDN domain-specific classifiers: {domain_num_classes}")
    logger.info(f"CDN global classifier: {num_classes_global}")
    
    trainer = create_cdn_trainer(
        model, center_criterion, optimizer, optimizer_center,
        (xent_expert_list, xent_global, triplet), cfg.SOLVER.CENTER_LOSS_WEIGHT, cfg, device=device
    )
    
    evaluator = create_cdn_evaluator(
        model,
        metrics={'r1_mAP': R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)},
        device=device
    )
    
    checkpointer = ModelCheckpoint(output_dir, cfg.MODEL.NAME,
                                    checkpoint_period, n_saved=10,
                                    require_empty=False)
    timer = Timer(average=True)
    
    trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpointer,
                              {'model': model,
                               'optimizer': optimizer,
                               'center_param': center_criterion,
                               'optimizer_center': optimizer_center})
    timer.attach(trainer, start=Events.EPOCH_STARTED,
                 resume=Events.ITERATION_STARTED,
                 pause=Events.ITERATION_COMPLETED,
                 step=Events.ITERATION_COMPLETED)
    
    RunningAverage(output_transform=lambda x: x[0]).attach(trainer, 'avg_loss')
    RunningAverage(output_transform=lambda x: x[1]).attach(trainer, 'avg_acc')
    RunningAverage(output_transform=lambda x: x[2]).attach(trainer, 'avg_acc_cdn')
    RunningAverage(output_transform=lambda x: x[3]).attach(trainer, 'avg_loss_z')
    
    @trainer.on(Events.STARTED)
    def start_training(engine):
        engine.state.epoch = start_epoch
    
    @trainer.on(Events.ITERATION_COMPLETED)
    def log_training_loss(engine):
        global ITER
        ITER += 1
        scheduler.step()
        
        if ITER % log_period == 0:
            actual_model = model.module if hasattr(model, 'module') else model
            z_all = actual_model.get_all_domain_z()
            z_norms = z_all.norm(dim=-1)
            # Pairwise distances between domain embeddings
            dists = torch.cdist(z_all.unsqueeze(0), z_all.unsqueeze(0)).squeeze(0)
            mask = torch.triu(torch.ones_like(dists, dtype=torch.bool), diagonal=1)
            avg_dist = dists[mask].mean().item() if mask.any() else 0.0
            
            logger.info(
                "Epoch[{}] Iter[{}/{}] Loss: {:.3f}, Acc: {:.3f}, AccCDN: {:.3f}, LossZ: {:.4f}, Lr: {:.2e}, "
                "z_dist: {:.3f}".format(
                    engine.state.epoch, ITER, len(train_loader),
                    engine.state.metrics['avg_loss'],
                    engine.state.metrics['avg_acc'],
                    engine.state.metrics['avg_acc_cdn'],
                    engine.state.metrics['avg_loss_z'],
                    scheduler.get_lr()[0],
                    avg_dist
                ))
        if len(train_loader) == ITER:
            ITER = 0
    
    @trainer.on(Events.EPOCH_COMPLETED)
    def print_times(engine):
        logger.info('Epoch {} done. Time per batch: {:.3f}[s]'.format(
            engine.state.epoch, timer.value() * timer.step_count))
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
