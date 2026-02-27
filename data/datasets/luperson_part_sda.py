# encoding: utf-8
"""
LUPerson + Part + SDA combined dataset for large-scale DG pretraining.

Training (3 source domains):
  - Domain 0 (LUPerson): ~37,466 IDs, ~1,020,022 images (real, unlabeled tracklets)
    Directory: {luperson_root}/*.jpg
    Naming: scene_cam_tracklet_frame.jpg → pid = scene_cam_tracklet, camid = cam

  - Domain 1 (Part): ~312K IDs, ~4.8M images (real, labeled)
    Directory: {part_root}/PartN/ID/img.jpg  (Part1~Part11)
    pid = folder name (globally unique integer across PartN), camid = 0

  - Domain 2 (SDA): ~68,126 IDs, ~1,362,520 images (synthetic)
    Directory: {sda_root}/c_X_Y/PID_IMGIDX.jpg
    pid = int from filename prefix, camid = 0, each PID has 20 images

Testing: Market1501 (target domain, unseen)
"""

import logging
import os
import os.path as osp
import pickle
import time

from .bases import BaseImageDataset
from .market1501 import Market1501

logger = logging.getLogger("reid_baseline")


class LUPersonPartSDA(BaseImageDataset):
    """
    LUPerson + Part + SDA combined dataset for large-scale DG pretraining.
    3 training domains (real-unlabeled / real-labeled / synthetic) + Market1501 test.
    """

    dataset_name = 'luperson_part_sda'

    def __init__(self, root='/home/haoluo/data', verbose=True,
                 luperson_root='/hy-tmp/luperson',
                 part_root='/hy-tmp/part',
                 sda_root='/hy-tmp/sda',
                 **kwargs):
        super(LUPersonPartSDA, self).__init__()

        self.luperson_root = luperson_root
        self.part_root = part_root
        self.sda_root = sda_root

        # Cache directory for file index (scanning millions of files is slow)
        cache_dir = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'logs')
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = osp.join(cache_dir, 'luperson_part_sda_index.pkl')

        # === Step 1: Build or load cached index ===
        if osp.exists(cache_file):
            if verbose:
                logger.info(f"Loading cached index from {cache_file} ...")
            with open(cache_file, 'rb') as f:
                cached = pickle.load(f)
            luperson_data = cached['luperson']  # dict: str_pid -> [(img_path, camid), ...]
            part_data = cached['part']          # dict: int_pid -> [img_path, ...]
            sda_data = cached['sda']            # dict: int_pid -> [img_path, ...]
            if verbose:
                lu_imgs = sum(len(v) for v in luperson_data.values())
                pt_imgs = sum(len(v) for v in part_data.values())
                sd_imgs = sum(len(v) for v in sda_data.values())
                logger.info(f"  LUPerson: {len(luperson_data)} IDs, {lu_imgs} images")
                logger.info(f"  Part:     {len(part_data)} IDs, {pt_imgs} images")
                logger.info(f"  SDA:      {len(sda_data)} IDs, {sd_imgs} images")
        else:
            if verbose:
                logger.info("Building file index (first time, may take a few minutes) ...")
            luperson_data = self._index_luperson(luperson_root, verbose)
            part_data = self._index_part(part_root, verbose)
            sda_data = self._index_sda(sda_root, verbose)

            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'luperson': luperson_data,
                    'part': part_data,
                    'sda': sda_data,
                }, f)
            if verbose:
                logger.info(f"Saved index to {cache_file}")

        # === Step 2: Build training set with global PID relabeling ===
        # Format: (img_path, pid_local, pid_global, camid, domain_id)
        train = []
        pid_offset = 0

        # Domain 0: LUPerson
        lu_pid_map = {str_pid: idx for idx, str_pid in enumerate(sorted(luperson_data.keys()))}
        for str_pid, items in luperson_data.items():
            local_pid = lu_pid_map[str_pid]
            global_pid = local_pid + pid_offset
            for img_path, camid in items:
                train.append((img_path, local_pid, global_pid, camid, 0))
        num_lu_ids = len(lu_pid_map)
        num_lu_imgs = sum(len(v) for v in luperson_data.values())
        pid_offset += num_lu_ids

        # Domain 1: Part (all Part1~Part11 merged)
        pt_pid_map = {int_pid: idx for idx, int_pid in enumerate(sorted(part_data.keys()))}
        for int_pid, img_paths in part_data.items():
            local_pid = pt_pid_map[int_pid]
            global_pid = local_pid + pid_offset
            for img_path in img_paths:
                train.append((img_path, local_pid, global_pid, 0, 1))
        num_pt_ids = len(pt_pid_map)
        num_pt_imgs = sum(len(v) for v in part_data.values())
        pid_offset += num_pt_ids

        # Domain 2: SDA (synthetic)
        sd_pid_map = {int_pid: idx for idx, int_pid in enumerate(sorted(sda_data.keys()))}
        for int_pid, img_paths in sda_data.items():
            local_pid = sd_pid_map[int_pid]
            global_pid = local_pid + pid_offset
            for img_path in img_paths:
                train.append((img_path, local_pid, global_pid, 0, 2))
        num_sd_ids = len(sd_pid_map)
        num_sd_imgs = sum(len(v) for v in sda_data.values())
        pid_offset += num_sd_ids

        # === Step 3: Market1501 test set ===
        market = Market1501(root=root, verbose=False)
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]

        # === Store ===
        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = 38  # LUPerson has up to ~38 cameras

        self.num_query_pids = market.num_query_pids
        self.num_query_imgs = market.num_query_imgs
        self.num_query_cams = market.num_query_cams

        self.num_gallery_pids = market.num_gallery_pids
        self.num_gallery_imgs = market.num_gallery_imgs
        self.num_gallery_cams = market.num_gallery_cams

        # Domain-specific number of classes for META experts
        self.domain_num_classes = [num_lu_ids, num_pt_ids, num_sd_ids]

        if verbose:
            logger.info("=" * 60)
            logger.info("LUPerson + Part + SDA Combined Dataset Statistics:")
            logger.info(f"  Domain 0 (LUPerson): {num_lu_ids:>6d} IDs, {num_lu_imgs:>8d} images")
            logger.info(f"  Domain 1 (Part):     {num_pt_ids:>6d} IDs, {num_pt_imgs:>8d} images")
            logger.info(f"  Domain 2 (SDA):      {num_sd_ids:>6d} IDs, {num_sd_imgs:>8d} images")
            logger.info(f"  Total Training:      {pid_offset:>6d} IDs, {len(train):>8d} images")
            logger.info(f"  domain_num_classes:  {self.domain_num_classes}")
            logger.info(f"  Query:   {market.num_query_pids} IDs, {market.num_query_imgs} images")
            logger.info(f"  Gallery: {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            logger.info("=" * 60)

    @staticmethod
    def _index_luperson(luperson_root, verbose=True):
        """
        Index LUPerson flat directory.
        Naming: scene_cam_tracklet_frame.jpg
        Returns: dict[str_pid] -> [(img_path, camid), ...]
        """
        t0 = time.time()
        data = {}
        for fname in os.listdir(luperson_root):
            if not fname.endswith('.jpg'):
                continue
            parts = fname[:-4].split('_')
            if len(parts) < 4:
                continue
            str_pid = '_'.join(parts[:3])  # scene_cam_tracklet
            camid = int(parts[1])
            img_path = osp.join(luperson_root, fname)
            if str_pid not in data:
                data[str_pid] = []
            data[str_pid].append((img_path, camid))
        if verbose:
            total_imgs = sum(len(v) for v in data.values())
            logger.info(f"  Indexed LUPerson: {len(data)} IDs, {total_imgs} images in {time.time()-t0:.1f}s")
        return data

    @staticmethod
    def _index_part(part_root, verbose=True):
        """
        Index Part dataset (Part1~Part11, all merged into single domain).
        Structure: PartN/ID/img.jpg
        IDs are globally unique integers across all PartN.
        Returns: dict[int_pid] -> [img_path, ...]
        """
        t0 = time.time()
        data = {}
        for part_name in sorted(os.listdir(part_root)):
            part_dir = osp.join(part_root, part_name)
            if not osp.isdir(part_dir) or not part_name.startswith('Part'):
                continue
            for pid_name in os.listdir(part_dir):
                pid_dir = osp.join(part_dir, pid_name)
                if not osp.isdir(pid_dir):
                    continue
                int_pid = int(pid_name)
                if int_pid not in data:
                    data[int_pid] = []
                for img_name in os.listdir(pid_dir):
                    if img_name.endswith(('.jpg', '.png', '.jpeg')):
                        data[int_pid].append(osp.join(pid_dir, img_name))
        if verbose:
            total_imgs = sum(len(v) for v in data.values())
            logger.info(f"  Indexed Part: {len(data)} IDs, {total_imgs} images in {time.time()-t0:.1f}s")
        return data

    @staticmethod
    def _index_sda(sda_root, verbose=True):
        """
        Index SDA synthetic dataset.
        Structure: c_X_Y/PID_IMGIDX.jpg  (PID is int, each PID has 20 images)
        Returns: dict[int_pid] -> [img_path, ...]
        """
        t0 = time.time()
        data = {}
        for dirname in sorted(os.listdir(sda_root)):
            dirpath = osp.join(sda_root, dirname)
            if not dirname.startswith('c_') or not osp.isdir(dirpath):
                continue
            for fname in os.listdir(dirpath):
                if not fname.endswith('.jpg'):
                    continue
                # Naming: PID_IMGIDX.jpg
                int_pid = int(fname.split('_')[0])
                img_path = osp.join(dirpath, fname)
                if int_pid not in data:
                    data[int_pid] = []
                data[int_pid].append(img_path)
        if verbose:
            total_imgs = sum(len(v) for v in data.values())
            logger.info(f"  Indexed SDA: {len(data)} IDs, {total_imgs} images in {time.time()-t0:.1f}s")
        return data
