# encoding: utf-8
"""
Combined dataset: MSMT17(all) + CUHK-SYSU(all) + CUHK03(all) for training, Market1501 for testing
Domain labels: 0=MSMT17, 1=CUHK-SYSU, 2=CUHK03

Difference from msmt17_cuhksysu_cuhk03_market1501.py:
  - MSMT17: train+val+query+gallery (previously: train+val only)
  - CUHK03: train+query+gallery     (previously: train only)
  - CUHK-SYSU: unchanged (already uses full Person.mat)
"""

import os.path as osp
from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03
from .market1501 import Market1501


class MSMT17Full_CUHKSYSU_CUHK03Full_Market1501(BaseImageDataset):
    """
    Combined Dataset for Domain Generalization
    Training: MSMT17(all) + CUHK-SYSU(all) + CUHK03(all) (3 source domains)
    Testing:  Market1501 (target domain)

    PID policy per source domain:
      - Train-split PIDs are kept as-is (already 0-based & contiguous).
      - Test-split (query+gallery) PIDs are remapped to start from
        num_train_pids within that domain, then the global offset is applied.
      - Duplicate image paths across query and gallery are kept only once.
    """

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(MSMT17Full_CUHKSYSU_CUHK03Full_Market1501, self).__init__()

        # ── Load all source datasets ──────────────────────────────────────
        msmt17   = MSMT17(root=root, verbose=False)
        cuhksysu = CUHKSYSU(root=root, verbose=False)
        cuhk03   = CUHK03(root=root, verbose=False)
        market   = Market1501(root=root, verbose=False)

        train = []
        pid_offset = 0

        # ── MSMT17 (domain=0): train+val + query + gallery ────────────────
        # MSMT17 train PIDs: 0 .. num_train_pids-1  (relabeled, check asserts)
        # MSMT17 test  PIDs: 0 .. num_test_pids-1   (separate people, also 0-based)
        # => remap test PIDs to num_train_pids .. num_train_pids+num_test_pids-1
        msmt17_start = pid_offset
        seen = set()

        for img_path, pid, camid in msmt17.train:
            if img_path not in seen:
                seen.add(img_path)
                train.append((img_path, pid, pid + pid_offset, camid, 0))

        # Build test-PID remap (query and gallery share the same identity space)
        msmt17_test_pids = sorted(
            set(pid for _, pid, _ in list(msmt17.query) + list(msmt17.gallery))
        )
        msmt17_test_pid_map = {pid: i + msmt17.num_train_pids
                               for i, pid in enumerate(msmt17_test_pids)}

        for img_path, pid, camid in list(msmt17.query) + list(msmt17.gallery):
            if img_path not in seen:
                seen.add(img_path)
                remapped = msmt17_test_pid_map[pid]
                train.append((img_path, remapped, remapped + pid_offset, camid, 0))

        msmt17_total_pids = msmt17.num_train_pids + len(msmt17_test_pids)
        msmt17_total_imgs = sum(1 for t in train if t[4] == 0)
        pid_offset += msmt17_total_pids

        if verbose:
            print(f"MSMT17(all):  {msmt17_total_pids} IDs, {msmt17_total_imgs} images "
                  f"(PID: {msmt17_start}-{pid_offset - 1})")

        # ── CUHK-SYSU (domain=1): already full (Person.mat, 11934 persons) ──
        cuhksysu_start = pid_offset
        for img_path, pid, camid in cuhksysu.train:
            train.append((img_path, pid, pid + pid_offset, camid, 1))
        pid_offset += cuhksysu.num_train_pids

        if verbose:
            print(f"CUHK-SYSU:    {cuhksysu.num_train_pids} IDs, {len(cuhksysu.train)} images "
                  f"(PID: {cuhksysu_start}-{pid_offset - 1})")

        # ── CUHK03 (domain=2): train + query + gallery ────────────────────
        # CUHK03 train PIDs: 0 .. num_train_pids-1  (relabeled)
        # CUHK03 query/gallery PIDs: raw values (relabel=False); collect & remap
        cuhk03_start = pid_offset
        seen = set()

        for img_path, pid, camid in cuhk03.train:
            if img_path not in seen:
                seen.add(img_path)
                train.append((img_path, pid, pid + pid_offset, camid, 2))

        cuhk03_test_pids = sorted(
            set(pid for _, pid, _ in list(cuhk03.query) + list(cuhk03.gallery))
        )
        cuhk03_test_pid_map = {pid: i + cuhk03.num_train_pids
                               for i, pid in enumerate(cuhk03_test_pids)}

        for img_path, pid, camid in list(cuhk03.query) + list(cuhk03.gallery):
            if img_path not in seen:
                seen.add(img_path)
                remapped = cuhk03_test_pid_map[pid]
                train.append((img_path, remapped, remapped + pid_offset, camid, 2))

        cuhk03_total_pids = cuhk03.num_train_pids + len(cuhk03_test_pids)
        cuhk03_total_imgs = sum(1 for t in train if t[4] == 2)
        pid_offset += cuhk03_total_pids

        if verbose:
            print(f"CUHK03(all):  {cuhk03_total_pids} IDs, {cuhk03_total_imgs} images "
                  f"(PID: {cuhk03_start}-{pid_offset - 1})")

        # ── Market1501 for testing (domain=3) ─────────────────────────────
        query   = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]

        if verbose:
            print("=" * 60)
            print("Combined Dataset Statistics (Full):")
            print(f"  Training: {pid_offset} IDs, {len(train)} images (3 domains)")
            print(f"  Query:    {market.num_query_pids} IDs, {market.num_query_imgs} images")
            print(f"  Gallery:  {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            print("=" * 60)

        self.train   = train
        self.query   = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = max(
            msmt17.num_train_cams,
            cuhksysu.num_train_cams,
            cuhk03.num_train_cams,
        )

        self.num_query_pids   = market.num_query_pids
        self.num_query_imgs   = market.num_query_imgs
        self.num_query_cams   = market.num_query_cams

        self.num_gallery_pids = market.num_gallery_pids
        self.num_gallery_imgs = market.num_gallery_imgs
        self.num_gallery_cams = market.num_gallery_cams

        # Domain-specific classifier sizes for META / multi-expert heads
        # [domain_0_classes, domain_1_classes, domain_2_classes]
        self.domain_num_classes = [
            msmt17_total_pids,
            cuhksysu.num_train_pids,
            cuhk03_total_pids,
        ]
