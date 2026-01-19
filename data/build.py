# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

from torch.utils.data import DataLoader

from .collate_batch import train_collate_fn, train_collate_fn_with_domain, val_collate_fn
from .datasets import init_dataset, ImageDataset
from .samplers import RandomIdentitySamplerWithDomain, RandomIdentitySampler_alignedreid  # New add by gu
from .transforms import build_transforms


def make_data_loader(cfg):
    train_transforms = build_transforms(cfg, is_train=True)
    val_transforms = build_transforms(cfg, is_train=False)
    num_workers = cfg.DATALOADER.NUM_WORKERS
    if len(cfg.DATASETS.NAMES) == 1:
        dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR)
    else:
        # TODO: add multi dataset to train
        dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR)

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
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=collate
        )
    else:
        # 根据数据集是否有 domain_label 选择采样器
        if num_domains > 1 and len(dataset.train) > 0 and len(dataset.train[0]) >= 4:
            # 多域数据集，使用 Domain-aware 采样器
            sampler = RandomIdentitySamplerWithDomain(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
        else:
            # 单域数据集，使用普通采样器
            sampler = RandomIdentitySampler_alignedreid(dataset.train, cfg.DATALOADER.NUM_INSTANCE)
        
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
            sampler=sampler,
            num_workers=num_workers, collate_fn=collate
        )

    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    # return train_loader, val_loader, len(dataset.query), num_classes, num_domains
    return train_loader, val_loader, len(dataset.query), num_classes