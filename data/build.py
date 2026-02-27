# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

from torch.utils.data import DataLoader

from .collate_batch import train_collate_fn, train_collate_fn_with_domain, val_collate_fn
from .datasets import init_dataset, ImageDataset
from .samplers import RandomIdentitySamplerWithDomain, RandomIdentitySampler_alignedreid, MetaDomainSampler
from .transforms import build_transforms


def make_data_loader(cfg, num_replicas=1, rank=0, seed=42):
    train_transforms = build_transforms(cfg, is_train=True)
    val_transforms = build_transforms(cfg, is_train=False)
    num_workers = cfg.DATALOADER.NUM_WORKERS
    if len(cfg.DATASETS.NAMES) == 1:
        dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR,
                               luperson_root=cfg.DATASETS.LUPERSON_ROOT,
                               part_root=cfg.DATASETS.PART_ROOT,
                               sda_root=cfg.DATASETS.SDA_ROOT)
    else:
        # TODO: add multi dataset to train
        dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR,
                               luperson_root=cfg.DATASETS.LUPERSON_ROOT,
                               part_root=cfg.DATASETS.PART_ROOT,
                               sda_root=cfg.DATASETS.SDA_ROOT)

    num_classes = dataset.num_train_pids

    # Infer number of source domains from training set when available.
    # dataset.train entries may be (img_path, pid, camid) or (img_path, pid, camid, domain).
    num_domains = 1
    try:
        if len(dataset.train) > 0 and len(dataset.train[0]) >= 4:
            domains = [d for *_, d in dataset.train]
            if len(domains) > 0:
                num_domains = int(max(domains)) + 1
    except Exception:
        num_domains = 1
    train_set = ImageDataset(dataset.train, train_transforms)

    # 根据是否使用 center（也就是 MMC 配置），选择是否返回 domain_label
    if cfg.MODEL.IF_WITH_CENTER == 'yes':
        collate = train_collate_fn_with_domain
    else:
        collate = train_collate_fn

    if cfg.DATALOADER.SAMPLER == 'softmax':
        sampler = None
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=collate, pin_memory=False, persistent_workers=False if num_workers > 0 else False
        )
    else:
        # ============ META Training Strategy ============
        # For multi-expert training, use MetaDomainSampler to ensure:
        # - Each batch contains samples from ONLY ONE domain
        # - Round-robin through domains (0, 1, 2, 0, 1, 2, ...)
        # This allows training one expert at a time with domain-specific data
        
        if num_domains > 1 and len(dataset.train) > 0 and len(dataset.train[0]) >= 5:
            # Use META sampler for multi-domain datasets
            sampler = MetaDomainSampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE,
                                        num_replicas=num_replicas, rank=rank, seed=seed)
        else:
            # Single domain: use standard sampler
            sampler = RandomIdentitySampler_alignedreid(dataset.train, cfg.DATALOADER.NUM_INSTANCE)
        
        # DDP 时 DataLoader 的 batch_size 是 per-GPU 的
        per_gpu_batch = cfg.SOLVER.IMS_PER_BATCH // num_replicas
        train_loader = DataLoader(
            train_set, batch_size=per_gpu_batch,
            sampler=sampler,
            num_workers=num_workers, collate_fn=collate,
            pin_memory=False, persistent_workers=False if num_workers > 0 else False
        )

    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn, pin_memory=False, persistent_workers=False if num_workers > 0 else False
    )
    
    # Get domain-specific class numbers for META experts
    domain_num_classes = getattr(dataset, 'domain_num_classes', None)
    
    return train_loader, val_loader, len(dataset.query), num_classes, num_domains, domain_num_classes, sampler
