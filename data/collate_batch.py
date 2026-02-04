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

    输入 batch 中的每个元素来自 ImageDataset.__getitem__:
    - 4-tuple: (img, pid, camid, img_path) - 需要从 img_path 推断 domain
    - 5-tuple: (img, pid_original, pid_global, camid, domain) - 直接使用 domain
    
    返回: (imgs, pids_original, pids_global, domain_labels)
    """
    first = batch[0]
    
    if len(first) == 4:
        # Old format: infer domain from img_paths
        imgs, pids, _, img_paths = zip(*batch)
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
        pids_agg = pids  # No separate global PIDs
    
    elif len(first) == 6:
        # New format: (img, pid_original, pid_global, camid, domain, img_path)
        imgs, pids, pids_agg, _, domain_labels, img_path = zip(*batch)
    
    else:
        raise ValueError(f"Unexpected batch element length: {len(first)}")

    pids = torch.tensor(pids, dtype=torch.int64)
    pids_agg = torch.tensor(pids_agg, dtype=torch.int64)
    domain_labels = torch.tensor(domain_labels, dtype=torch.int64)
    
    return torch.stack(imgs, dim=0), pids, pids_agg, domain_labels


def val_collate_fn(batch):
    # Support optional domain element in dataset items
    # ImageDataset returns: (img, pid, camid, img_path) for 4-tuple
    #                   or: (img, pid, pid_agg, camid, domain) for 5-tuple
    first = batch[0]
    if len(first) == 4:
        imgs, pids, camids, _ = zip(*batch)
    else:
        imgs, pids, _, camids, domain, img_path = zip(*batch)
    return torch.stack(imgs, dim=0), pids, camids

def memory_collate_fn(batch):
    # Support optional domain element in dataset items
    # ImageDataset returns: (img, pid, camid, img_path) for 4-tuple
    #                   or: (img, pid, pid_agg, camid, domain) for 5-tuple
    first = batch[0]
    if len(first) == 4:
        imgs, pids, camids, _ = zip(*batch)
    else:
        imgs, pids, pids_agg, camids, domain, img_path = zip(*batch)
    return torch.stack(imgs, dim=0), pids_agg, camids, img_path
