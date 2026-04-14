# encoding: utf-8
"""
Combined dataset: MSMT17(all) + CUHK-SYSU(all) + CUHK03(all) for training, Market1501 for testing
Training includes both train and test (query+gallery) sets from source domains.
Note: Since datasets are open-set, test set IDs are different persons from train set IDs
      even if they have the same numeric value. Therefore, test set PIDs need separate offsets.

Domain labels: 0=MSMT17, 1=CUHK-SYSU, 2=CUHK03
"""

import os.path as osp
from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03
from .market1501 import Market1501


class MSMT17_CUHKSYSU_CUHK03_All_Market1501(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization (Using ALL data from source domains)
    
    Training: MSMT17(train+query+gallery) + CUHK-SYSU(train) + CUHK03(train+query+gallery)
    Testing: Market1501 (target domain)
    
    IMPORTANT: Open-set protocol
    - Train and test sets have disjoint identities even if numeric IDs overlap
    - Test set PIDs are remapped with separate offsets to avoid collision
    
    Dataset statistics (approximate):
    Training domains:
    - MSMT17 train:     1,041 IDs, ~32k images (domain=0)
    - MSMT17 test:      3,060 IDs, ~93k images (domain=0, separate PIDs)
    - CUHK-SYSU:       11,934 IDs, ~35k images (domain=1)
    - CUHK03 train:       767 IDs, ~7k images  (domain=2)
    - CUHK03 test:        700 IDs, ~7k images  (domain=2, separate PIDs)
    
    Testing domain:
    - Market1501: 1,501 IDs, query 3,368 + gallery 15,913 images
    """
    
    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(MSMT17_CUHKSYSU_CUHK03_All_Market1501, self).__init__()
        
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
        
        # Track domain-specific class counts
        domain_num_classes = []
        
        # ====== MSMT17 (domain=0) ======
        msmt17_train_start = pid_offset
        
        # MSMT17 train set
        msmt17_train_pids = set()
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, pid + pid_offset, camid, 0))
            msmt17_train_pids.add(pid)
        msmt17_num_train_pids = len(msmt17_train_pids)
        pid_offset += msmt17_num_train_pids
        
        # MSMT17 test set (query + gallery) - OPEN SET: different persons, need separate offset
        # First, collect and relabel test PIDs
        msmt17_test_pids = set()
        for img_path, pid, camid in msmt17.query:
            msmt17_test_pids.add(pid)
        for img_path, pid, camid in msmt17.gallery:
            msmt17_test_pids.add(pid)
        
        # Create mapping for test PIDs (relabel to continuous IDs)
        msmt17_test_pid2label = {pid: label for label, pid in enumerate(sorted(msmt17_test_pids))}
        msmt17_num_test_pids = len(msmt17_test_pids)
        
        # Add query images with remapped PIDs
        for img_path, pid, camid in msmt17.query:
            new_pid = msmt17_test_pid2label[pid] + pid_offset
            train.append((img_path, msmt17_test_pid2label[pid], new_pid, camid, 0))
        
        # Add gallery images with remapped PIDs
        for img_path, pid, camid in msmt17.gallery:
            new_pid = msmt17_test_pid2label[pid] + pid_offset
            train.append((img_path, msmt17_test_pid2label[pid], new_pid, camid, 0))
        
        pid_offset += msmt17_num_test_pids
        msmt17_total_pids = msmt17_num_train_pids + msmt17_num_test_pids
        msmt17_total_imgs = len(msmt17.train) + len(msmt17.query) + len(msmt17.gallery)
        domain_num_classes.append(msmt17_total_pids)
        
        if verbose:
            print(f"MSMT17 train: {msmt17_num_train_pids} IDs, {len(msmt17.train)} images")
            print(f"MSMT17 test:  {msmt17_num_test_pids} IDs, {len(msmt17.query) + len(msmt17.gallery)} images (query+gallery)")
            print(f"MSMT17 total: {msmt17_total_pids} IDs, {msmt17_total_imgs} images (PID: {msmt17_train_start}-{pid_offset-1})")
        
        # ====== CUHK-SYSU (domain=1) ======
        cuhksysu_start = pid_offset
        
        # CUHK-SYSU only has train set (query/gallery are empty)
        cuhksysu_train_pids = set()
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))
            cuhksysu_train_pids.add(pid)
        cuhksysu_num_pids = len(cuhksysu_train_pids)
        pid_offset += cuhksysu_num_pids
        domain_num_classes.append(cuhksysu_num_pids)
        
        if verbose:
            print(f"CUHK-SYSU:    {cuhksysu_num_pids} IDs, {len(cuhksysu.train)} images (PID: {cuhksysu_start}-{pid_offset-1})")
        
        # ====== CUHK03 (domain=2) ======
        cuhk03_train_start = pid_offset
        
        # CUHK03 train set
        cuhk03_train_pids = set()
        for img_path, pid, camid in cuhk03.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))
            cuhk03_train_pids.add(pid)
        cuhk03_num_train_pids = len(cuhk03_train_pids)
        pid_offset += cuhk03_num_train_pids
        
        # CUHK03 test set (query + gallery) - OPEN SET: different persons, need separate offset
        cuhk03_test_pids = set()
        for img_path, pid, camid in cuhk03.query:
            if pid >= 0:  # skip junk images with pid=-1
                cuhk03_test_pids.add(pid)
        for img_path, pid, camid in cuhk03.gallery:
            if pid >= 0:
                cuhk03_test_pids.add(pid)
        
        # Create mapping for test PIDs
        cuhk03_test_pid2label = {pid: label for label, pid in enumerate(sorted(cuhk03_test_pids))}
        cuhk03_num_test_pids = len(cuhk03_test_pids)
        
        # Add query images with remapped PIDs
        for img_path, pid, camid in cuhk03.query:
            if pid >= 0:
                new_pid = cuhk03_test_pid2label[pid] + pid_offset
                train.append((img_path, cuhk03_test_pid2label[pid], new_pid, camid, 2))
        
        # Add gallery images with remapped PIDs  
        for img_path, pid, camid in cuhk03.gallery:
            if pid >= 0:
                new_pid = cuhk03_test_pid2label[pid] + pid_offset
                train.append((img_path, cuhk03_test_pid2label[pid], new_pid, camid, 2))
        
        pid_offset += cuhk03_num_test_pids
        cuhk03_total_pids = cuhk03_num_train_pids + cuhk03_num_test_pids
        cuhk03_total_imgs = len(cuhk03.train) + len(cuhk03.query) + len(cuhk03.gallery)
        domain_num_classes.append(cuhk03_total_pids)
        
        if verbose:
            print(f"CUHK03 train: {cuhk03_num_train_pids} IDs, {len(cuhk03.train)} images")
            print(f"CUHK03 test:  {cuhk03_num_test_pids} IDs, {len(cuhk03.query) + len(cuhk03.gallery)} images (query+gallery)")
            print(f"CUHK03 total: {cuhk03_total_pids} IDs, {cuhk03_total_imgs} images (PID: {cuhk03_train_start}-{pid_offset-1})")
        
        # ====== Market1501 for testing (domain=3) ======
        # Use 5-tuple format: (img_path, pid_original, pid_global, camid, domain)
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]
        
        if verbose:
            print("=" * 60)
            print("Combined Dataset Statistics (ALL source data for training):")
            print(f"Training:   {pid_offset} IDs, {len(train)} images (3 domains)")
            print(f"  - MSMT17:     {msmt17_total_pids} IDs, {msmt17_total_imgs} images")
            print(f"  - CUHK-SYSU:  {cuhksysu_num_pids} IDs, {len(cuhksysu.train)} images")
            print(f"  - CUHK03:     {cuhk03_total_pids} IDs, {cuhk03_total_imgs} images")
            print(f"Query:      {market.num_query_pids} IDs, {market.num_query_imgs} images")
            print(f"Gallery:    {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            print("=" * 60)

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
        # [domain_0 (MSMT17 all), domain_1 (CUHK-SYSU), domain_2 (CUHK03 all)]
        self.domain_num_classes = domain_num_classes
