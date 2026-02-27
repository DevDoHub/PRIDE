# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re
import json
import os.path as osp
import os
from .bases import BaseImageDataset
from collections import defaultdict
import pickle
class LUPerson(BaseImageDataset):
    """
    LUPerson

    """
    dataset_dir = 'luperson'

    def __init__(self, root='', verbose=True, pid_begin = 0, **kwargs):
        super(LUPerson, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = '/hy-tmp/luperson'
        self.query_dir = osp.join('./data/market1501', 'query')
        self.gallery_dir = osp.join('./data/market1501', 'bounding_box_test')

        self._check_before_run()
        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, relabel=True, is_train = True)
        query = self._process_dir(self.query_dir, relabel=False, is_train = False)
        gallery = self._process_dir(self.gallery_dir, relabel=False, is_train = False)

        if verbose:
            print("=> luperson loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False, is_train = None):
        if is_train:
            dataset = []
            img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
            with open('./data/luperson/merged_data_simple_normalizer.json', 'rb') as file:
                luperson = json.load(file)
            for pid, img_path in enumerate(img_paths):
                img_name = os.path.basename(img_path)
                caption_list = luperson[img_name]["captain"]
                for caption in caption_list:
                    dataset.append((img_path, caption, pid, 1, 1))
            return dataset   
        else:
            img_paths = sorted(glob.glob(osp.join(dir_path, '*.jpg')))
            pattern = re.compile(r'([-\d]+)_c([\d])')
            # 1. 收集 pid
            pid_container = set()
            parsed = {}  # 缓存解析结果，避免重复正则
            for img_path in img_paths:
                pid, camid = map(int, pattern.search(img_path).groups())
                parsed[img_path] = (pid, camid)
                if pid == -1:
                    continue
                pid_container.add(pid)
            pid2label = {pid: label for label, pid in enumerate(pid_container)}
            # 2. 构造 dataset
            dataset = []
            with open('./data/market1501/market1501_gpt_v1.json', 'r') as f:
                market1501_gpt_v1 = json.load(f)
            for img_path in img_paths:
                pid, camid = parsed[img_path]
                if pid == -1:
                    continue
                assert 0 <= pid <= 1501
                assert 1 <= camid <= 6
                camid -= 1
                if relabel:
                    pid = pid2label[pid]
                if pid in [-1, 0]:
                    des = 'Noisy point'
                else:
                    des = market1501_gpt_v1[img_path]
                dataset.append((img_path, des, self.pid_begin + pid, camid, 1))
            return dataset

