# encoding: utf-8
"""
LUPerson + Part + SDA **mini** subset for cheap local debugging.

Reuses the cached index built by LUPersonPartSDA and subsamples each domain
to a specified number of images (default: 300K per domain).

Testing: Market1501 (target domain, unseen)
"""

import logging
import math
import os
import os.path as osp
import pickle
import random
import time

from .bases import BaseImageDataset
from .market1501 import Market1501

logger = logging.getLogger("reid_baseline")

# --- 默认截取配置: 每个域取 30 万张 ---
DEFAULT_MINI_CFG = {
    # max_total_images: 每个域最多保留的图片总数
    # 策略: 保留所有 ID，按比例均匀截取每个 ID 的图片，每个 ID 至少保留 1 张
    'luperson': {'max_total_images': 300000},  # 原 1,020,022 → 300K
    'part':     {'max_total_images': 300000},  # 原 4,791,771 → 300K
    'sda':      {'max_total_images': 300000},  # 原 1,362,520 → 300K
}


class LUPersonPartSDAMini(BaseImageDataset):
    """
    Mini-sampled LUPerson + Part + SDA dataset for quick debugging.
    Requires the full index cache (luperson_part_sda_index.pkl) to already exist.
    Run the full LUPersonPartSDA once on a big machine to create the cache,
    then copy the pkl to your local logs/ folder.
    """

    dataset_name = 'luperson_part_sda_mini'

    def __init__(self, root='/home/haoluo/data', verbose=True,
                 luperson_root='/hy-tmp/luperson',
                 part_root='/hy-tmp/part',
                 sda_root='/hy-tmp/sda',
                 mini_cfg=None,
                 mini_seed=42,
                 **kwargs):
        super(LUPersonPartSDAMini, self).__init__()

        self.luperson_root = luperson_root
        self.part_root = part_root
        self.sda_root = sda_root

        if mini_cfg is None:
            mini_cfg = DEFAULT_MINI_CFG

        # === Step 1: Load cached index ===
        cache_dir = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'logs')
        cache_file = osp.join(cache_dir, 'luperson_part_sda_index.pkl')

        if not osp.exists(cache_file):
            # 如果缓存不存在，尝试现场建立索引（会比较慢）
            logger.warning(f"Cache not found at {cache_file}, building index on-the-fly ...")
            from .luperson_part_sda import LUPersonPartSDA
            # 临时实例化完整版来建索引
            LUPersonPartSDA(root=root, verbose=verbose,
                            luperson_root=luperson_root,
                            part_root=part_root,
                            sda_root=sda_root)
            assert osp.exists(cache_file), f"Failed to create cache at {cache_file}"

        if verbose:
            logger.info(f"[Mini] Loading cached index from {cache_file} ...")
        with open(cache_file, 'rb') as f:
            cached = pickle.load(f)
        luperson_data = cached['luperson']  # dict: str_pid -> [(img_path, camid), ...]
        part_data = cached['part']          # dict: int_pid -> [img_path, ...]
        sda_data = cached['sda']            # dict: int_pid -> [img_path, ...]

        # === Step 2: Subsample each domain ===
        rng = random.Random(mini_seed)  # 独立随机状态，不影响全局

        luperson_data = self._subsample_by_total(luperson_data, rng, mini_cfg['luperson']['max_total_images'], 'LUPerson', verbose)
        part_data = self._subsample_by_total(part_data, rng, mini_cfg['part']['max_total_images'], 'Part', verbose)
        sda_data = self._subsample_by_total(sda_data, rng, mini_cfg['sda']['max_total_images'], 'SDA', verbose)

        # === Step 3: Build training set with global PID relabeling ===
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

        # Domain 1: Part
        pt_pid_map = {int_pid: idx for idx, int_pid in enumerate(sorted(part_data.keys()))}
        for int_pid, img_paths in part_data.items():
            local_pid = pt_pid_map[int_pid]
            global_pid = local_pid + pid_offset
            for img_path in img_paths:
                train.append((img_path, local_pid, global_pid, 0, 1))
        num_pt_ids = len(pt_pid_map)
        num_pt_imgs = sum(len(v) for v in part_data.values())
        pid_offset += num_pt_ids

        # Domain 2: SDA
        sd_pid_map = {int_pid: idx for idx, int_pid in enumerate(sorted(sda_data.keys()))}
        for int_pid, img_paths in sda_data.items():
            local_pid = sd_pid_map[int_pid]
            global_pid = local_pid + pid_offset
            for img_path in img_paths:
                train.append((img_path, local_pid, global_pid, 0, 2))
        num_sd_ids = len(sd_pid_map)
        num_sd_imgs = sum(len(v) for v in sda_data.values())
        pid_offset += num_sd_ids

        # === Step 4: Market1501 test set ===
        market = Market1501(root=root, verbose=False)
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]

        # === Store ===
        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = pid_offset
        self.num_train_imgs = len(train)
        self.num_train_cams = 38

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
            logger.info("[Mini] LUPerson + Part + SDA Subsampled Dataset Statistics:")
            logger.info(f"  Domain 0 (LUPerson): {num_lu_ids:>6d} IDs, {num_lu_imgs:>8d} images")
            logger.info(f"  Domain 1 (Part):     {num_pt_ids:>6d} IDs, {num_pt_imgs:>8d} images")
            logger.info(f"  Domain 2 (SDA):      {num_sd_ids:>6d} IDs, {num_sd_imgs:>8d} images")
            logger.info(f"  Total Training:      {pid_offset:>6d} IDs, {len(train):>8d} images")
            logger.info(f"  domain_num_classes:  {self.domain_num_classes}")
            logger.info(f"  Query:   {market.num_query_pids} IDs, {market.num_query_imgs} images")
            logger.info(f"  Gallery: {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            logger.info("=" * 60)

    @staticmethod
    def _subsample_by_total(data, rng, max_total_images, domain_name='', verbose=True,
                            min_imgs_per_id=4):
        """
        按总图片数截取，同时保证：
        1. 每个 ID 至少保留 min_imgs_per_id 张图片（triplet 采样需要）
        2. 总图片数 <= max_total_images
        3. ID 数量合理（不会让 sampler 慢到卡住）

        策略：
        - 先计算可保留的最大 ID 数 = max_total_images // min_imgs_per_id
        - 如果原始 ID 数超过此上限，随机选 ID
        - 然后按比例截取每个 ID 的图片，floor = min_imgs_per_id
        """
        total_imgs = sum(len(v) for v in data.values())
        num_ids = len(data)

        if max_total_images <= 0 or total_imgs <= max_total_images:
            if verbose:
                logger.info(f"  [Mini] {domain_name}: no subsampling needed "
                            f"({num_ids} IDs, {total_imgs} images <= {max_total_images})")
            return data

        # Step 1: 确定保留多少 ID
        # 每个 ID 至少 min_imgs_per_id 张 → 最多保留这么多 ID
        max_ids = max_total_images // min_imgs_per_id
        all_pids = sorted(data.keys())

        if num_ids > max_ids:
            # 优先选择图片数 >= min_imgs_per_id 的 ID（质量更好）
            good_pids = [pid for pid in all_pids if len(data[pid]) >= min_imgs_per_id]
            bad_pids = [pid for pid in all_pids if len(data[pid]) < min_imgs_per_id]

            if len(good_pids) >= max_ids:
                # 好 ID 足够，从中随机选
                selected_pids = set(rng.sample(good_pids, max_ids))
            else:
                # 好 ID 不够，全部保留 + 从差 ID 中补充
                remaining = max_ids - len(good_pids)
                selected_pids = set(good_pids)
                if remaining > 0 and bad_pids:
                    selected_pids.update(rng.sample(bad_pids, min(remaining, len(bad_pids))))
        else:
            selected_pids = set(all_pids)

        # Step 2: 构建子集，对选中 ID 按比例截取图片
        # 计算当前选中 ID 的总图片数
        selected_total = sum(len(data[pid]) for pid in selected_pids)
        ratio = max_total_images / selected_total if selected_total > max_total_images else 1.0

        result = {}
        actual_total = 0
        for pid in selected_pids:
            items = data[pid]
            n = len(items)
            keep = max(min_imgs_per_id, round(n * ratio))
            if keep >= n:
                result[pid] = items
            else:
                result[pid] = rng.sample(items, keep)
            actual_total += len(result[pid])

        # Step 3: 如果仍然超出（rounding误差），微调
        if actual_total > max_total_images:
            # 从图片最多的 ID 开始削减
            pids_by_count = sorted(result.keys(), key=lambda p: len(result[p]), reverse=True)
            for pid in pids_by_count:
                if actual_total <= max_total_images:
                    break
                items = result[pid]
                if len(items) > min_imgs_per_id:
                    excess = actual_total - max_total_images
                    can_remove = len(items) - min_imgs_per_id
                    remove = min(excess, can_remove)
                    result[pid] = rng.sample(items, len(items) - remove)
                    actual_total -= remove

        if verbose:
            avg_imgs = actual_total / len(result) if result else 0
            logger.info(f"  [Mini] {domain_name}: {num_ids} IDs → {len(result)} IDs, "
                        f"{total_imgs} → {actual_total} images "
                        f"(avg {avg_imgs:.1f} imgs/ID, target={max_total_images})")
        return result
