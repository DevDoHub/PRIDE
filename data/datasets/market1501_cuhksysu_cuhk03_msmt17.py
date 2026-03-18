# encoding: utf-8
"""
Combined dataset: Market1501 + CUHK-SYSU + CUHK03 for training, MSMT17 for testing
Domain labels: 0=Market1501, 1=CUHK-SYSU, 2=CUHK03, 3=MSMT17(test)
"""

import os.path as osp
from .bases import BaseImageDataset
from .market1501 import Market1501
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03
from .msmt17 import MSMT17


class Market1501_CUHKSYSU_CUHK03_MSMT17(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization
    Training: Market1501 + CUHK-SYSU + CUHK03 (3 source domains)
    Testing: MSMT17 (target domain)
    
    Dataset statistics:
    Training domains:
    - Market1501: 1,501 IDs,  ~12k images (domain=0)
    - CUHK-SYSU: 11,934 IDs,  ~35k images (domain=1)
    - CUHK03:     1,467 IDs,  ~14k images (domain=2)
    Total:       14,902 IDs, ~61k images
    
    Testing domain:
    - MSMT17:     4,101 IDs, query 11,261 + gallery 82,161 images
    """
    
    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(Market1501_CUHKSYSU_CUHK03_MSMT17, self).__init__()
        
        # Load Market1501 (domain 0)
        market = Market1501(root=root, verbose=False)
        
        # Load CUHK-SYSU (domain 1)
        cuhksysu = CUHKSYSU(root=root, verbose=False)
        
        # Load CUHK03 (domain 2)
        cuhk03 = CUHK03(root=root, verbose=False)
        
        # Load MSMT17 for testing
        msmt17 = MSMT17(root=root, verbose=False)
        
        # Combine training sets with domain labels and PID offsets
        train = []
        pid_offset = 0
        
        # Market1501: domain=0, PIDs 0-1500
        for img_path, pid, camid in market.train:
            train.append((img_path, pid, pid + pid_offset, camid, 0))  # domain=0
        pid_offset += market.num_train_pids
        if verbose:
            print(f"Market1501: {market.num_train_pids} IDs, {market.num_train_imgs} images (PID: 0-{pid_offset-1})")
        
        # CUHK-SYSU: domain=1, PIDs continue from Market1501
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))  # domain=1
        pid_offset += cuhksysu.num_train_pids
        if verbose:
            print(f"CUHK-SYSU: {cuhksysu.num_train_pids} IDs, {cuhksysu.num_train_imgs} images (PID: {pid_offset-cuhksysu.num_train_pids}-{pid_offset-1})")
        
        # CUHK03: domain=2, PIDs continue
        for img_path, pid, camid in cuhk03.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))  # domain=2
        pid_offset += cuhk03.num_train_pids
        if verbose:
            print(f"CUHK03:     {cuhk03.num_train_pids} IDs, {cuhk03.num_train_imgs} images (PID: {pid_offset-cuhk03.num_train_pids}-{pid_offset-1})")
        
        # MSMT17 for testing (domain doesn't matter for test)
        # Use 5-tuple format: (img_path, pid_original, pid_global, camid, domain)
        # For test set, pid_original and pid_global are the same
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in msmt17.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in msmt17.gallery]
        
        if verbose:
            print("=" * 50)
            print("Combined Dataset Statistics:")
            print(f"Training:   {pid_offset} IDs, {len(train)} images (3 domains)")
            print(f"Query:      {msmt17.num_query_pids} IDs, {msmt17.num_query_imgs} images")
            print(f"Gallery:    {msmt17.num_gallery_pids} IDs, {msmt17.num_gallery_imgs} images")
            print("=" * 50)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(market.num_train_cams, cuhksysu.num_train_cams, cuhk03.num_train_cams)
        
        self.num_query_pids = msmt17.num_query_pids
        self.num_query_imgs = msmt17.num_query_imgs
        self.num_query_cams = msmt17.num_query_cams
        
        self.num_gallery_pids = msmt17.num_gallery_pids
        self.num_gallery_imgs = msmt17.num_gallery_imgs
        self.num_gallery_cams = msmt17.num_gallery_cams
        self.num_gallery_cams = msmt17.num_gallery_cams
        
        # Domain-specific number of classes for META experts
        # [domain_0, domain_1, domain_2]
        self.domain_num_classes = [market.num_train_pids, cuhksysu.num_train_pids, cuhk03.num_train_pids]
