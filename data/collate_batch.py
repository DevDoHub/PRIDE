# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch


def train_collate_fn(batch):
    # Support batch elements from ImageDataset that may be 4-tuple or 5-tuple
    first = batch[0]
    if len(first) == 4:
        imgs, pids, _, img_paths = zip(*batch)
    else:
        imgs, pids, _, img_paths, domains = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids


def train_collate_fn_with_domain(batch):
    """带 domain_label 的 collate

    输入 batch 中的每个元素来自 ImageDataset.__getitem__，形如
    (img, pid, camid, img_path)。这里根据 img_path 判断样本源于哪个数据集，
    例如 msmt17 / cuhk03，对应不同的 domain_label。
    """
    # Support batch elements that optionally include explicit domain label
    first = batch[0]
    if len(first) == 4:
        imgs, pids, _, img_paths = zip(*batch)
        # infer domain from img_paths
        domain_labels = []
        for path in img_paths:
            p = path.lower()
            if 'msmt17' in p:
                domain_labels.append(0)
            elif 'cuhk-sysu' in p or 'cuhksysu' in p:
                domain_labels.append(1)
            elif 'cuhk03' in p:
                domain_labels.append(2)
            else:
                domain_labels.append(0)
    else:
        imgs, pids, pids_agg, img_paths, domain_labels = zip(*batch)

    pids = torch.tensor(pids, dtype=torch.int64)
    pids_agg = torch.tensor(pids_agg, dtype=torch.int64)
    domain_labels = torch.tensor(domain_labels, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, pids_agg, domain_labels


def val_collate_fn(batch):
    # Support optional domain element in dataset items
    first = batch[0]
    if len(first) == 4:
        imgs, pids, camids, _ = zip(*batch)
    else:
        imgs, pids, camids, _, domain = zip(*batch)
    return torch.stack(imgs, dim=0), pids, camids
