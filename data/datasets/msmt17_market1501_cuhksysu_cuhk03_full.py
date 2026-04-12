# encoding: utf-8
"""
Combined dataset: MSMT17(全) + Market1501(全) + CUHK-SYSU(全) for training, CUHK03 for testing
Domain labels: 0=MSMT17, 1=Market1501, 2=CUHK-SYSU

"全" means ALL splits (train + query + gallery) of each source dataset are used for training.
- MSMT17:     train+val+query+gallery  → all 3,060 IDs (train/test PIDs有重叠，统一relabel)
- Market1501: train+query+gallery      → all ~1,501 IDs (background pid=0 excluded)
- CUHK-SYSU:  already full             → all 11,934 IDs
"""

from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .market1501 import Market1501
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03

import os.path as osp


class MSMT17_Market1501_CUHKSYSU_CUHK03_Full(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization — Full data version
    Training: MSMT17(全) + Market1501(全) + CUHK-SYSU(全)
    Testing:  CUHK03 (target domain, zero-shot DG)

    Tuple format: (img_path, domain_local_pid, global_pid, camid, domain)
      - domain_local_pid: 0-based PID within its domain, used by domain expert head
      - global_pid:       globally unique PID (domain_local_pid + per-domain offset)

    Dataset statistics (approximate):
    Training domains:
    - MSMT17 全:    4,101 IDs, ~126k images (train+val+query+gallery)  (domain=0)
    - Market1501 全:~1,501 IDs, ~32k images (train+query+gallery)       (domain=1)
    - CUHK-SYSU 全: 11,934 IDs, ~35k images                            (domain=2)

    Testing domain:
    - CUHK03: ~1,360 IDs, query + gallery images
    """

    dataset_name = 'msmt17_market1501_cuhksysu_cuhk03_full'

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(MSMT17_Market1501_CUHKSYSU_CUHK03_Full, self).__init__()

        # Load source domains
        msmt17 = MSMT17(root=root, verbose=False)
        market = Market1501(root=root, verbose=False)
        cuhksysu = CUHKSYSU(root=root, verbose=False)

        # Load CUHK03 for testing
        cuhk03 = CUHK03(root=root, verbose=False)

        train = []
        pid_offset = 0  # running global PID offset

        # -------------------------------------------------------
        # Domain 0 — MSMT17 全 (train+val already merged in msmt17.train)
        # MSMT17 PID numbering: train has PIDs 0-1040, test has PIDs 0-3059.
        # PIDs 0-1040 are the SAME persons in both splits (overlap!).
        # PIDs 1041-3059 are test-only persons.
        # We must merge them correctly: same PID = same person.
        # Strategy: collect all (img, pid, camid) tuples, relabel globally.
        # -------------------------------------------------------
        msmt17_all = msmt17.train + msmt17.query + msmt17.gallery
        msmt17_all_pids_sorted = sorted(set(pid for _, pid, _ in msmt17_all))
        msmt17_pid2label = {pid: label for label, pid in enumerate(msmt17_all_pids_sorted)}
        msmt17_total_pids = len(msmt17_all_pids_sorted)

        for img_path, pid, camid in msmt17_all:
            local_pid = msmt17_pid2label[pid]
            train.append((img_path, local_pid, local_pid + pid_offset, camid, 0))

        pid_offset += msmt17_total_pids

        if verbose:
            print(f"MSMT17 全:     {msmt17_total_pids} IDs, "
                  f"{len(msmt17_all)} images "
                  f"(train+val+query+gallery, PID: 0-{msmt17_total_pids-1})")

        # -------------------------------------------------------
        # Domain 1 — Market1501 全 (train+query+gallery)
        # market.train has relabeled PIDs 0..num_train_pids-1.
        # market.query/gallery keep raw original PIDs (not relabeled).
        # Train and test PIDs are disjoint in Market1501, but we still
        # do a unified relabel from raw PIDs for correctness.
        # Strategy: re-read raw PIDs from train filenames, merge with
        #           query/gallery PIDs, then relabel 0-based.
        # -------------------------------------------------------
        import glob as _glob
        import re as _re
        _pattern = _re.compile(r'([-\d]+)_c(\d)')
        # Collect raw PIDs from train dir
        market_train_raw = []
        for img_path in _glob.glob(osp.join(market.train_dir, '*.jpg')):
            pid_raw, camid_raw = map(int, _pattern.search(img_path).groups())
            if pid_raw == -1:
                continue
            market_train_raw.append((img_path, pid_raw, camid_raw - 1))

        # Collect raw PIDs from query+gallery (exclude background pid<=0 and junk pid=-1)
        market_test_raw = [
            (img_path, pid, camid)
            for img_path, pid, camid in market.query + market.gallery
            if pid > 0
        ]

        market_all = market_train_raw + market_test_raw
        market_all_raw_pids_sorted = sorted(set(pid for _, pid, _ in market_all))
        market_pid2label = {pid: label for label, pid in enumerate(market_all_raw_pids_sorted)}
        market_total_pids = len(market_all_raw_pids_sorted)

        for img_path, raw_pid, camid in market_all:
            local_pid = market_pid2label[raw_pid]
            train.append((img_path, local_pid, local_pid + pid_offset, camid, 1))

        pid_offset += market_total_pids

        if verbose:
            print(f"Market1501 全: {market_total_pids} IDs, "
                  f"{len(market_all)} images "
                  f"(train+query+gallery, PID: {msmt17_total_pids}-{msmt17_total_pids+market_total_pids-1})")

        # -------------------------------------------------------
        # Domain 2 — CUHK-SYSU 全 (already full in cuhksysu.train)
        # -------------------------------------------------------
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 2))
        cuhksysu_total_pids = cuhksysu.num_train_pids
        pid_offset += cuhksysu_total_pids

        if verbose:
            print(f"CUHK-SYSU 全:  {cuhksysu_total_pids} IDs, "
                  f"{cuhksysu.num_train_imgs} images "
                  f"(PID: {msmt17_total_pids+market_total_pids}-{pid_offset-1})")

        # -------------------------------------------------------
        # CUHK03 for testing (query + gallery)
        # -------------------------------------------------------
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in cuhk03.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in cuhk03.gallery]

        if verbose:
            print("=" * 60)
            print("Combined Full Dataset Statistics:")
            print(f"Training:   {pid_offset} IDs, {len(train)} images (3 domains)")
            print(f"Query:      {cuhk03.num_query_pids} IDs, {cuhk03.num_query_imgs} images")
            print(f"Gallery:    {cuhk03.num_gallery_pids} IDs, {cuhk03.num_gallery_imgs} images")
            print("=" * 60)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(
            msmt17.num_train_cams,
            market.num_train_cams,
            cuhksysu.num_train_cams,
        )

        self.num_query_pids = cuhk03.num_query_pids
        self.num_query_imgs = cuhk03.num_query_imgs
        self.num_query_cams = cuhk03.num_query_cams

        self.num_gallery_pids = cuhk03.num_gallery_pids
        self.num_gallery_imgs = cuhk03.num_gallery_imgs
        self.num_gallery_cams = cuhk03.num_gallery_cams

        # Domain-specific number of classes for expert heads
        # [domain_0, domain_1, domain_2]
        self.domain_num_classes = [msmt17_total_pids, market_total_pids, cuhksysu_total_pids]
