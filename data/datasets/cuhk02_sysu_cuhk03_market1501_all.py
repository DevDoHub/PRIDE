# encoding: utf-8
"""
Combined dataset: CUHK02(all) + CUHK-SYSU(all) + CUHK03(all) + Market1501(all) for training,
                  PRID2011 for testing.

All images (train + query + gallery) from every source dataset are used as training data.
IMPORTANT: CUHK03 and Market1501 are open-set benchmarks — their query/gallery IDs are
           different persons from their train IDs even if the numbers overlap, so they
           must be accumulated after the train IDs with a separate offset.

Domain labels: 0=CUHK02, 1=CUHK-SYSU, 2=CUHK03, 3=Market1501
Testing: PRID2011 (query=100 from cam_a, gallery=649 from cam_b)
"""

import os.path as osp
from .bases import BaseImageDataset
from .cuhk02 import CUHK02
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03
from .market1501 import Market1501
from .prid2011 import PRID2011


class CUHK02_SYSU_CUHK03_Market1501_All(BaseImageDataset):
    """
    Combined Dataset (ALL data for training, no test split).

    Training:
      - CUHK02:     1,816 IDs,  7,264 images            (domain=0, train only)
      - CUHK-SYSU: 11,934 IDs, ~35k  images             (domain=1, train only)
      - CUHK03 train:  767 IDs,  ~7k  images            (domain=2)
      - CUHK03 test:   700 IDs,  ~7k  images            (domain=2, separate offset)
      - Market1501 train: 751 IDs, 12,936 images        (domain=3)
      - Market1501 test:  750 IDs, 19,281 images        (domain=3, separate offset)

    self.query and self.gallery are empty (no evaluation target domain).
    """

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(CUHK02_SYSU_CUHK03_Market1501_All, self).__init__()

        cuhk02   = CUHK02(root=root, verbose=False)
        cuhksysu = CUHKSYSU(root=root, verbose=False)
        cuhk03   = CUHK03(root=root, verbose=False)
        market   = Market1501(root=root, verbose=False)

        train = []
        pid_offset = 0
        domain_num_classes = []

        # ====== CUHK02 (domain=0) — train only ======
        cuhk02_start = pid_offset
        cuhk02_pids = set()
        for img_path, pid, camid in cuhk02.train:
            train.append((img_path, pid, pid + pid_offset, camid, 0))
            cuhk02_pids.add(pid)
        cuhk02_num_pids = len(cuhk02_pids)
        pid_offset += cuhk02_num_pids
        domain_num_classes.append(cuhk02_num_pids)

        if verbose:
            print(f"CUHK02:       {cuhk02_num_pids} IDs, {len(cuhk02.train)} images "
                  f"(PID: {cuhk02_start}-{pid_offset-1})")

        # ====== CUHK-SYSU (domain=1) — train only ======
        cuhksysu_start = pid_offset
        cuhksysu_pids = set()
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))
            cuhksysu_pids.add(pid)
        cuhksysu_num_pids = len(cuhksysu_pids)
        pid_offset += cuhksysu_num_pids
        domain_num_classes.append(cuhksysu_num_pids)

        if verbose:
            print(f"CUHK-SYSU:    {cuhksysu_num_pids} IDs, {len(cuhksysu.train)} images "
                  f"(PID: {cuhksysu_start}-{pid_offset-1})")

        # ====== CUHK03 (domain=2) ======
        cuhk03_train_start = pid_offset

        # CUHK03 train set
        cuhk03_train_pids = set()
        for img_path, pid, camid in cuhk03.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))
            cuhk03_train_pids.add(pid)
        cuhk03_num_train_pids = len(cuhk03_train_pids)
        pid_offset += cuhk03_num_train_pids

        # CUHK03 query+gallery — open-set, different persons, need separate offset
        cuhk03_test_pids = set()
        for img_path, pid, camid in cuhk03.query:
            if pid >= 0:
                cuhk03_test_pids.add(pid)
        for img_path, pid, camid in cuhk03.gallery:
            if pid >= 0:
                cuhk03_test_pids.add(pid)

        cuhk03_test_pid2label = {pid: label for label, pid in enumerate(sorted(cuhk03_test_pids))}
        cuhk03_num_test_pids = len(cuhk03_test_pids)

        for img_path, pid, camid in cuhk03.query:
            if pid >= 0:
                local = cuhk03_test_pid2label[pid]
                train.append((img_path, local, local + pid_offset, camid, 2))
        for img_path, pid, camid in cuhk03.gallery:
            if pid >= 0:
                local = cuhk03_test_pid2label[pid]
                train.append((img_path, local, local + pid_offset, camid, 2))

        pid_offset += cuhk03_num_test_pids
        cuhk03_total_pids = cuhk03_num_train_pids + cuhk03_num_test_pids
        cuhk03_total_imgs = len(cuhk03.train) + len(cuhk03.query) + len(cuhk03.gallery)
        domain_num_classes.append(cuhk03_total_pids)

        if verbose:
            print(f"CUHK03 train: {cuhk03_num_train_pids} IDs, {len(cuhk03.train)} images")
            print(f"CUHK03 test:  {cuhk03_num_test_pids} IDs, "
                  f"{len(cuhk03.query) + len(cuhk03.gallery)} images (query+gallery, separate offset)")
            print(f"CUHK03 total: {cuhk03_total_pids} IDs, {cuhk03_total_imgs} images "
                  f"(PID: {cuhk03_train_start}-{pid_offset-1})")

        # ====== Market1501 (domain=3) ======
        market_train_start = pid_offset

        # Market1501 train set
        market_train_pids = set()
        for img_path, pid, camid in market.train:
            train.append((img_path, pid, pid + pid_offset, camid, 3))
            market_train_pids.add(pid)
        market_num_train_pids = len(market_train_pids)
        pid_offset += market_num_train_pids

        # Market1501 query+gallery — open-set, different persons, need separate offset
        market_test_pids = set()
        for img_path, pid, camid in market.query:
            if pid >= 0:
                market_test_pids.add(pid)
        for img_path, pid, camid in market.gallery:
            if pid >= 0:
                market_test_pids.add(pid)

        market_test_pid2label = {pid: label for label, pid in enumerate(sorted(market_test_pids))}
        market_num_test_pids = len(market_test_pids)

        for img_path, pid, camid in market.query:
            if pid >= 0:
                local = market_test_pid2label[pid]
                train.append((img_path, local, local + pid_offset, camid, 3))
        for img_path, pid, camid in market.gallery:
            if pid >= 0:
                local = market_test_pid2label[pid]
                train.append((img_path, local, local + pid_offset, camid, 3))

        pid_offset += market_num_test_pids
        market_total_pids = market_num_train_pids + market_num_test_pids
        market_total_imgs = len(market.train) + len(market.query) + len(market.gallery)
        domain_num_classes.append(market_total_pids)

        # ====== PRID2011 for testing ======
        prid = PRID2011(root=root, verbose=False)
        # query/gallery use original PIDs (no relabeling), keeping matching pairs consistent
        query   = [(img_path, pid, camid) for img_path, pid, camid in prid.query]
        gallery = [(img_path, pid, camid) for img_path, pid, camid in prid.gallery]

        if verbose:
            print(f"Market1501 train: {market_num_train_pids} IDs, {len(market.train)} images")
            print(f"Market1501 test:  {market_num_test_pids} IDs, "
                  f"{len(market.query) + len(market.gallery)} images (query+gallery, separate offset)")
            print(f"Market1501 total: {market_total_pids} IDs, {market_total_imgs} images "
                  f"(PID: {market_train_start}-{pid_offset-1})")
            print("=" * 60)
            print("Combined Dataset Statistics:")
            print(f"Total training: {pid_offset} IDs, {len(train)} images (4 domains)")
            print(f"  - CUHK02:     {cuhk02_num_pids} IDs, {len(cuhk02.train)} images")
            print(f"  - CUHK-SYSU:  {cuhksysu_num_pids} IDs, {len(cuhksysu.train)} images")
            print(f"  - CUHK03:     {cuhk03_total_pids} IDs, {cuhk03_total_imgs} images")
            print(f"  - Market1501: {market_total_pids} IDs, {market_total_imgs} images")
            print(f"Testing (PRID2011): query={len(query)}, gallery={len(gallery)}")
            print("=" * 60)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(
            cuhk02.num_train_cams,
            cuhksysu.num_train_cams,
            cuhk03.num_train_cams,
            market.num_train_cams,
        )

        self.num_query_pids, self.num_query_imgs, self.num_query_cams = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = self.get_imagedata_info(self.gallery)

        # Domain-specific number of classes for META experts
        # [domain_0 CUHK02, domain_1 CUHK-SYSU, domain_2 CUHK03-all, domain_3 Market1501-all]
        self.domain_num_classes = domain_num_classes
