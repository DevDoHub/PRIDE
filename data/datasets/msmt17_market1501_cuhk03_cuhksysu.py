# encoding: utf-8
"""
Combined dataset: MSMT17 + Market1501 + CUHK03 for training, CUHK-SYSU for testing
Domain labels: 0=MSMT17, 1=Market1501, 2=CUHK03

目的: 测试 BN Calibration 在域差距更大的 benchmark 上的效果
CUHK-SYSU 的特殊性: 街景检测数据,与规范采集的数据集差异显著
"""

import os.path as osp
from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .market1501 import Market1501
from .cuhk03 import CUHK03
from .cuhksysu import CUHKSYSU


class MSMT17_Market1501_CUHK03_CUHKSYSU(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization (高域差距版本)
    Training: MSMT17 + Market1501 + CUHK03 (3 source domains, 规范采集数据)
    Testing: CUHK-SYSU (target domain, 街景检测数据)
    
    Dataset statistics:
    Training domains:
    - MSMT17:     1,041 IDs,  ~32k images (domain=0, 大场景监控)
    - Market1501:   751 IDs,  ~12k images (domain=1, 校园监控)
    - CUHK03:       767 IDs,  ~7k images  (domain=2, 受控环境)
    Total:        2,559 IDs,  ~51k images
    
    Testing domain:
    - CUHK-SYSU: 11,934 IDs, query ~6k + gallery ~11k images (街景检测)
    
    预期: BN统计量差异显著 → BN Calibration 应该有效
    """
    
    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(MSMT17_Market1501_CUHK03_CUHKSYSU, self).__init__()
        
        # Load MSMT17 (domain 0)
        msmt17 = MSMT17(root=root, verbose=False)
        
        # Load Market1501 (domain 1)
        market = Market1501(root=root, verbose=False)
        
        # Load CUHK03 (domain 2)
        cuhk03 = CUHK03(root=root, verbose=False)
        
        # Load CUHK-SYSU for testing
        cuhksysu_raw = CUHKSYSU(root=root, verbose=False)
        
        # CUHK-SYSU 本身没有 query/gallery 划分，需要手动创建
        # 策略：对每个ID，随机选1张作为query，其余作为gallery
        from collections import defaultdict
        import random
        random.seed(42)  # 固定随机种子保证可复现
        
        pid_to_imgs = defaultdict(list)
        for img_path, pid, camid in cuhksysu_raw.train:
            pid_to_imgs[pid].append((img_path, pid, camid))
        
        cuhksysu_query = []
        cuhksysu_gallery = []
        for pid, imgs in pid_to_imgs.items():
            if len(imgs) >= 2:  # 至少2张才能划分
                random.shuffle(imgs)
                cuhksysu_query.append(imgs[0])  # 第1张作为query
                cuhksysu_gallery.extend(imgs[1:])  # 其余作为gallery
        
        if verbose:
            print(f"CUHK-SYSU test split: {len(cuhksysu_query)} query, {len(cuhksysu_gallery)} gallery")
        
        # Combine training sets with domain labels and PID offsets
        train = []
        pid_offset = 0
        
        # MSMT17: domain=0
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, pid + pid_offset, camid, 0))  # domain=0
        pid_offset += msmt17.num_train_pids
        if verbose:
            print(f"MSMT17:     {msmt17.num_train_pids} IDs, {msmt17.num_train_imgs} images (PID: 0-{pid_offset-1})")
        
        # Market1501: domain=1
        for img_path, pid, camid in market.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))  # domain=1
        pid_offset += market.num_train_pids
        if verbose:
            print(f"Market1501: {market.num_train_pids} IDs, {market.num_train_imgs} images (PID: {pid_offset-market.num_train_pids}-{pid_offset-1})")
        
        # CUHK03: domain=2
        for img_path, pid, camid in cuhk03.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))  # domain=2
        pid_offset += cuhk03.num_train_pids
        if verbose:
            print(f"CUHK03:     {cuhk03.num_train_pids} IDs, {cuhk03.num_train_imgs} images (PID: {pid_offset-cuhk03.num_train_pids}-{pid_offset-1})")
        
        # CUHK-SYSU for testing (use created query/gallery split)
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in cuhksysu_query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in cuhksysu_gallery]
        
        # Count unique PIDs in query and gallery
        query_pids = set([pid for _, pid, _ in cuhksysu_query])
        gallery_pids = set([pid for _, pid, _ in cuhksysu_gallery])
        
        if verbose:
            print("=" * 50)
            print("Combined Dataset Statistics:")
            print(f"Training:   {pid_offset} IDs, {len(train)} images (3 domains)")
            print(f"Query:      {len(query_pids)} IDs, {len(query)} images")
            print(f"Gallery:    {len(gallery_pids)} IDs, {len(gallery)} images")
            print("=" * 50)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(msmt17.num_train_cams, market.num_train_cams, cuhk03.num_train_cams)
        
        self.num_query_pids = len(query_pids)
        self.num_query_imgs = len(query)
        self.num_query_cams = 15  # CUHK-SYSU has 15 cameras
        
        self.num_gallery_pids = len(gallery_pids)
        self.num_gallery_imgs = len(gallery)
        self.num_gallery_cams = 15
        
        # Domain-specific number of classes for META experts
        # [domain_0, domain_1, domain_2]
        self.domain_num_classes = [msmt17.num_train_pids, market.num_train_pids, cuhk03.num_train_pids]
