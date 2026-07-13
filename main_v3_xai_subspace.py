"""Fine-tune DCH with unavoidable source-only domain-subspace removal."""

import os
import sys
from datetime import datetime, timedelta, timezone

import torch
from torch.backends import cudnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from config import cfg
from data import make_data_loader
from engine.trainer import do_train_v2
from layers import make_loss_with_center_v2_xai_subspace
from modeling import build_model
from modeling.xai_subspace import OrthogonalDomainDisentangler
from solver import WarmupCosineAnnealingLR
from utils.env import seed_all_rng
from utils.logger import setup_logger


PRETRAINED_DCH = '/root/reid-strong-baseline/resnet50_model_120.pth'
CONFIG_FILE = 'configs/multi_domain_dch_finetune_xai_subspace.yml'
# A source-only pass over 256 balanced batches (~32k images) is sufficient for
# stable three-domain mean directions while keeping startup time practical.
BASIS_ESTIMATION_BATCHES = 256

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime('%Y%m%d-%H%M')
OUTPUT_DIR = f'./logs/v3_xai_subspace-{current_time}'


def checkpoint_state_dict(path):
    checkpoint = torch.load(path, map_location='cpu')
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get('state_dict', checkpoint)
    elif hasattr(checkpoint, 'state_dict'):
        state_dict = checkpoint.state_dict()
    else:
        raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)}')
    return {
        (key[7:] if key.startswith('module.') else key): value
        for key, value in state_dict.items()
    }


def load_dch_checkpoint(model, path):
    source = checkpoint_state_dict(path)
    target = model.state_dict()
    compatible = {
        key: value for key, value in source.items()
        if key in target and target[key].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    # A pure DCH reconstruction must load every original tensor.  Failing here
    # is safer than silently starting from a partially initialized baseline.
    source_model_keys = {key for key in source if key in target}
    if len(compatible) != len(source_model_keys):
        raise RuntimeError('Some matching DCH checkpoint tensors were not loaded')
    return len(compatible), missing, unexpected


@torch.no_grad()
def estimate_source_domain_basis(model, train_loader, num_domains, rank,
                                 max_batches, device, logger):
    """Estimate U0 from source train domains only; target query is never read."""
    model.eval()
    sums = torch.zeros(num_domains, 2048, dtype=torch.float64, device=device)
    counts = torch.zeros(num_domains, dtype=torch.float64, device=device)

    for batch_index, batch in enumerate(train_loader):
        if batch_index >= max_batches:
            break
        images, _, _, domain_labels = batch
        images = images.to(device, non_blocking=True)
        domain_labels = domain_labels.to(device)
        features = model.gap(model.backbone(images)).flatten(1).double()
        for domain_id in range(num_domains):
            mask = domain_labels == domain_id
            if mask.any():
                sums[domain_id] += features[mask].sum(0)
                counts[domain_id] += mask.sum()

        if (batch_index + 1) % 64 == 0:
            logger.info(
                'Basis estimation: %d/%d batches, counts=%s',
                batch_index + 1, max_batches,
                [int(value) for value in counts.cpu().tolist()]
            )

    if (counts == 0).any():
        raise RuntimeError(f'Missing source domain during basis estimation: {counts}')
    means = sums / counts[:, None]
    total_count = counts.sum()
    global_mean = sums.sum(0) / total_count

    # Equal domain weighting prevents MSMT/CUHK-SYSU size from dominating U0.
    centered_domain_means = means - means.mean(0, keepdim=True)
    _, singular_values, vh = torch.linalg.svd(
        centered_domain_means.float(), full_matrices=False
    )
    mean_rank = min(rank, num_domains - 1)
    mean_basis = torch.linalg.qr(
        vh[:mean_rank].t().contiguous(), mode='reduced'
    ).Q

    # Dataset labels provide at most K-1 mean directions.  The remaining
    # orthogonal directions are deliberately exploratory and are learned by
    # domain capture + covariance suppression during fine-tuning.
    if rank > mean_rank:
        extra = torch.randn(
            mean_basis.size(0), rank - mean_rank,
            device=mean_basis.device, dtype=mean_basis.dtype
        )
        extra = extra - mean_basis @ (mean_basis.t() @ extra)
        extra = torch.linalg.qr(extra, mode='reduced').Q
        basis = torch.linalg.qr(
            torch.cat([mean_basis, extra], dim=1), mode='reduced'
        ).Q
    else:
        basis = mean_basis

    mean_norm = means.float().norm(dim=1)
    logger.info('Source counts: %s', [int(v) for v in counts.cpu().tolist()])
    logger.info('Source mean norms: %s', [round(v, 4) for v in mean_norm.cpu().tolist()])
    logger.info(
        'Domain-mean singular values: %s',
        [round(v, 4) for v in singular_values.cpu().tolist()]
    )
    logger.info(
        'Subspace initialization: rank=%d (%d source-mean + %d exploratory)',
        rank, mean_rank, rank - mean_rank
    )
    return basis.cpu(), global_mean.float().cpu()


def configure_trainable_parameters(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    groups = {'basis': [], 'domain_classifier': []}
    for name, parameter in model.named_parameters():
        if name == 'embedding_disentangler.basis_raw':
            parameter.requires_grad_(True)
            groups['basis'].append(parameter)
        elif name.startswith('embedding_disentangler.domain_classifier'):
            parameter.requires_grad_(True)
            groups['domain_classifier'].append(parameter)
    model.freeze_backbone_stats(True)
    model.freeze_reid_head_stats(True)
    return groups


def main():
    cfg.merge_from_file(CONFIG_FILE)
    cfg.merge_from_list([
        'OUTPUT_DIR', OUTPUT_DIR,
        'MODEL.DEVICE_ID', "('0')",
    ])
    cfg.freeze()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger('reid_baseline', OUTPUT_DIR, 0)
    seed_all_rng(cfg.SEED)
    cudnn.benchmark = cfg.CUDNN_BENCHMARK

    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = \
        make_data_loader(cfg)
    if num_domains != 3:
        raise RuntimeError(f'Expected three source domains, got {num_domains}')

    model = build_model(
        cfg, num_classes, num_domains=num_domains,
        domain_num_classes=domain_num_classes
    )
    loaded, missing, unexpected = load_dch_checkpoint(model, PRETRAINED_DCH)
    logger.info(
        'Loaded pure DCH checkpoint: %d tensors, missing=%d, unexpected=%d',
        loaded, len(missing), len(unexpected)
    )

    device = torch.device(cfg.MODEL.DEVICE)
    model.to(device)
    subspace_rank = cfg.MODEL.SUBSPACE_RANK
    basis, feature_mean = estimate_source_domain_basis(
        model, train_loader, num_domains, subspace_rank,
        BASIS_ESTIMATION_BATCHES, device, logger
    )
    disentangler = OrthogonalDomainDisentangler(
        feature_dim=2048,
        rank=subspace_rank,
        num_domains=num_domains,
        initial_basis=basis,
        feature_mean=feature_mean,
    )
    model.set_embedding_disentangler(disentangler)
    model.to(device)

    parameter_groups = configure_trainable_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('Trainable parameters: %.3fM', trainable / 1e6)

    loss_func, center_criterion = make_loss_with_center_v2_xai_subspace(
        cfg, num_classes, domain_num_classes
    )
    optimizer = torch.optim.AdamW([
        {'params': parameter_groups['basis'],
         'lr': cfg.SOLVER.SUBSPACE_BASIS_LR, 'weight_decay': 0.0},
        {'params': parameter_groups['domain_classifier'],
         'lr': cfg.SOLVER.SUBSPACE_DOMAIN_LR,
         'weight_decay': cfg.SOLVER.WEIGHT_DECAY},
    ])
    optimizer_center = torch.optim.SGD(
        center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR
    )
    max_iters = cfg.SOLVER.MAX_EPOCHS * len(train_loader)
    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_iters=max_iters,
        eta_min=cfg.SOLVER.ETA_MIN_LR,
        warmup_factor=cfg.SOLVER.WARMUP_FACTOR,
        warmup_iters=cfg.SOLVER.WARMUP_ITERS,
        warmup_method=cfg.SOLVER.WARMUP_METHOD,
    )

    logger.info(
        'Starting XAI subspace training: rank=%d, epochs=%d, iters/epoch=%d',
        subspace_rank, cfg.SOLVER.MAX_EPOCHS, len(train_loader)
    )
    do_train_v2(
        cfg, model, center_criterion,
        train_loader, val_loader,
        optimizer, optimizer_center,
        scheduler, loss_func,
        num_query, start_epoch=0,
    )


if __name__ == '__main__':
    main()
