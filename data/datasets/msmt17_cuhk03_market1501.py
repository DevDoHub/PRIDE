# encoding: utf-8
"""
组合数据集：
- 训练：MSMT17.train + CUHK03.train
- 测试：Market1501.query + Market1501.gallery
"""

import os.path as osp

from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .cuhk03 import CUHK03
from .market1501 import Market1501


class MSMT17CUHK03Market1501(BaseImageDataset):
    """Joint training on MSMT17 + CUHK03, evaluate on Market1501."""

    def __init__(self, root='', verbose=True, **kwargs):
        super(MSMT17CUHK03Market1501, self).__init__()

        # 加载三个原始数据集（使用相同的根目录）
        msmt17 = MSMT17(root=root, verbose=False, pid_begin=0)
        cuhk03 = CUHK03(root=root, verbose=False)
        market = Market1501(root=root, verbose=False)

        # 组合训练集：MSMT17.train + CUHK03.train
        train = []
        # 先加入 MSMT17 的样本，附加 domain_label=0
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, camid, 0))

        # 计算 CUHK03 的 pid 偏移量，避免与 MSMT17 的 pid 冲突
        if msmt17.train:
            max_msmt17_pid = max(pid for _, pid, _ in msmt17.train)
            pid_offset = max_msmt17_pid + 1
        else:
            pid_offset = 0

        # 再加入 CUHK03 的样本，并对 pid 做偏移，附加 domain_label=1
        for img_path, pid, camid in market.train:
            train.append((img_path, pid + pid_offset, camid, 1))

        # 测试集使用 Market1501 的 query 和 gallery
        query = cuhk03.query
        gallery = cuhk03.gallery

        if verbose:
            print("=> MSMT17 + market (train), cuhk03 (test) loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train 
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = self.get_imagedata_info(self.gallery)
