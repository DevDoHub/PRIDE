# encoding: utf-8
"""
Combined dataset: MSMT17 + CUHK-SYSU + CUHK03 for training, Market1501 for testing
Domain labels: 0=MSMT17, 1=CUHK-SYSU, 2=CUHK03
"""

import logging
import os.path as osp
from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03
from .market1501 import Market1501

logger = logging.getLogger("reid_baseline")


class MSMT17_CUHKSYSU_CUHK03_Market1501(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization
    Training: MSMT17 + CUHK-SYSU + CUHK03 (3 source domains)
    Testing: Market1501 (target domain)
    
    Dataset statistics:
    Training domains:
    - MSMT17:     4,101 IDs, ~126k images (domain=0)
    - CUHK-SYSU: 11,934 IDs,  ~35k images (domain=1)
    - CUHK03:     1,467 IDs,  ~14k images (domain=2)
    Total:       17,502 IDs, ~175k images
    
    Testing domain:
    - Market1501: 1,501 IDs, query 3,368 + gallery 15,913 images
    """
    
    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(MSMT17_CUHKSYSU_CUHK03_Market1501, self).__init__()
        
        # Load MSMT17 (domain 0)
        msmt17 = MSMT17(root=root, verbose=False)
        
        # Load CUHK-SYSU (domain 1)
        cuhksysu = CUHKSYSU(root=root, verbose=False)
        
        # Load CUHK03 (domain 2)
        cuhk03 = CUHK03(root=root, verbose=False)
        
        # Load Market1501 for testing
        market = Market1501(root=root, verbose=False)
        
        # Combine training sets with domain labels and PID offsets
        train = []
        pid_offset = 0
        
        # MSMT17: domain=0, PIDs 0-4100
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, pid + pid_offset, camid, 0))  # domain=0
        pid_offset += msmt17.num_train_pids
        if verbose:
            logger.info(f"MSMT17:     {msmt17.num_train_pids} IDs, {msmt17.num_train_imgs} images (PID: 0-{pid_offset-1})")
        
        # CUHK-SYSU: domain=1, PIDs continue from MSMT17
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))  # domain=1
        pid_offset += cuhksysu.num_train_pids
        if verbose:
            logger.info(f"CUHK-SYSU: {cuhksysu.num_train_pids} IDs, {cuhksysu.num_train_imgs} images (PID: {pid_offset-cuhksysu.num_train_pids}-{pid_offset-1})")
        
        # CUHK03: domain=2, PIDs continue
        for img_path, pid, camid in cuhk03.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))  # domain=2
        pid_offset += cuhk03.num_train_pids
        if verbose:
            logger.info(f"CUHK03:     {cuhk03.num_train_pids} IDs, {cuhk03.num_train_imgs} images (PID: {pid_offset-cuhk03.num_train_pids}-{pid_offset-1})")
        
        # Market1501 for testing (domain doesn't matter for test)
        # Use 5-tuple format: (img_path, pid_original, pid_global, camid, domain)
        # For test set, pid_original and pid_global are the same
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]
        
        if verbose:
            logger.info("=" * 50)
            logger.info("Combined Dataset Statistics:")
            logger.info(f"Training:   {pid_offset} IDs, {len(train)} images (3 domains)")
            logger.info(f"Query:      {market.num_query_pids} IDs, {market.num_query_imgs} images")
            logger.info(f"Gallery:    {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            logger.info("=" * 50)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(msmt17.num_train_cams, cuhksysu.num_train_cams, cuhk03.num_train_cams)
        
        self.num_query_pids = market.num_query_pids
        self.num_query_imgs = market.num_query_imgs
        self.num_query_cams = market.num_query_cams
        
        self.num_gallery_pids = market.num_gallery_pids
        self.num_gallery_imgs = market.num_gallery_imgs
        self.num_gallery_cams = market.num_gallery_cams
        
        # Domain-specific number of classes for META experts
        # [domain_0, domain_1, domain_2]
        self.domain_num_classes = [msmt17.num_train_pids, cuhksysu.num_train_pids, cuhk03.num_train_pids]
