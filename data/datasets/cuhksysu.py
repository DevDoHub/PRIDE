# encoding: utf-8
"""
CUHK-SYSU dataset loader for Person Re-identification
Based on: End-to-End Deep Learning for Person Search (CVPR 2017)
Dataset: http://www.ee.cuhk.edu.hk/~xgwang/PS_Dataset/dataset.html
"""

import os
import os.path as osp
import scipy.io as sio
import numpy as np
from PIL import Image
from .bases import BaseImageDataset


class CUHKSYSU(BaseImageDataset):
    """
    CUHK-SYSU Dataset for Person ReID
    
    Dataset statistics:
    # identities: 11,934 (with at least 2 images per person)
    # images: 18,184 scene images
    # cameras: varies (street snap + movie scenes)
    
    Reference:
    Xiao et al. End-to-End Deep Learning for Person Search. arXiv 2016.
    
    Note: 
    - This dataset is originally for person search (detection + ReID)
    - We extract person crops for ReID training
    - Using Train.mat for training (5,532 persons)
    - Dataset folder structure:
        cuhk-sysu/
            Image/
                SSM/  (scene images)
            annotation/
                Images.mat
                Person.mat
                pool.mat
                test/
                    train_test/
                        Train.mat
                        TestG50.mat, ..., TestG4000.mat
    """
    dataset_dir = 'cuhk-sysu'

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(CUHKSYSU, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        
        # Processed crops directory
        self.processed_dir = osp.join(self.dataset_dir, 'processed')
        self.train_crop_dir = osp.join(self.processed_dir, 'bounding_box_train')
        
        # Check if processed crops exist
        train = []
        if osp.exists(self.train_crop_dir):
            train = self._process_dir(self.train_crop_dir, relabel=True)
        else:
            print(f"Warning: CUHK-SYSU processed directory '{self.train_crop_dir}' not found. Dataset will be empty.")
        
        # CUHK-SYSU doesn't have standard query/gallery for ReID
        # We use empty sets (will only be used for training in multi-domain setup)
        query = []
        gallery = []

        if verbose:
            print("=> CUHK-SYSU loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = 0, 0, 0
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = 0, 0, 0

    def _process_dir(self, dir_path, relabel=False):
        """Process directory to create dataset list"""
        import glob
        import re
        
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'(\d+)_c(\d+)_(\d+)')

        pid_container = set()
        for img_path in img_paths:
            match = pattern.search(img_path)
            if match:
                pid = int(match.group(1))
                pid_container.add(pid)
        
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        dataset = []
        for img_path in sorted(img_paths):
            match = pattern.search(img_path)
            if not match:
                continue
            
            pid = int(match.group(1))
            camid = int(match.group(2))
            
            camid -= 1  # index starts from 0
            if relabel:
                pid = pid2label[pid]
            
            dataset.append((img_path, pid, camid))

        return dataset
