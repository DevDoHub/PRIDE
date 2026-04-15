# encoding: utf-8
"""
CUHK02 dataset
Reference:
Li et al. Locally Aligned Feature Transforms across Views. CVPR 2013.
URL: http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html

Dataset statistics:
# identities: 1816 (P1:971, P2:306, P3:107, P4:193, P5:239)
# cameras: 10 (2 per pair, 5 pairs)
# splits: train only (no test set)
"""
import glob
import os.path as osp
import re

from .bases import BaseImageDataset


class CUHK02(BaseImageDataset):
    """
    CUHK02
    Only training set is available (no query/gallery).

    Structure:
        cuhk02/
            P1/cam1/*.png
            P1/cam2/*.png
            ...
            P5/cam1/*.png
            P5/cam2/*.png

    Image naming: {pid:03d}_{xxxxx}.png
    Camera IDs are assigned globally: pair Pi with cam{j} -> camid = (i-1)*2 + (j-1)
    Person IDs are assigned globally across all pairs with relabeling.
    """
    dataset_dir = 'cuhk02'
    pairs = ['P1', 'P2', 'P3', 'P4', 'P5']

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(CUHK02, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self._check_before_run()

        train = self._process_all_dirs(relabel=True)

        if verbose:
            print("=> CUHK02 loaded")
            num_pids, num_imgs, num_cams = self.get_imagedata_info(train)
            print("Dataset statistics:")
            print("  ----------------------------------------")
            print("  subset   | # ids | # images | # cameras")
            print("  ----------------------------------------")
            print("  train    | {:5d} | {:8d} | {:9d}".format(num_pids, num_imgs, num_cams))
            print("  ----------------------------------------")

        self.train = train
        self.query = []
        self.gallery = []

        self.num_train_pids, self.num_train_imgs, self.num_train_cams = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = 0, 0, 0
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = 0, 0, 0

    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        for pair in self.pairs:
            for cam in ['cam1', 'cam2']:
                d = osp.join(self.dataset_dir, pair, cam)
                if not osp.exists(d):
                    raise RuntimeError("'{}' is not available".format(d))

    def _process_all_dirs(self, relabel=True):
        pattern = re.compile(r'^(\d{3})_')

        # First pass: collect all (pair_idx, local_pid) to build global pid map
        pid_container = set()
        for pair_idx, pair in enumerate(self.pairs):
            for cam_idx, cam in enumerate(['cam1', 'cam2']):
                dir_path = osp.join(self.dataset_dir, pair, cam)
                img_paths = glob.glob(osp.join(dir_path, '*.png'))
                for img_path in img_paths:
                    fname = osp.basename(img_path)
                    m = pattern.search(fname)
                    if m is None:
                        continue
                    local_pid = int(m.group(1))
                    pid_container.add((pair_idx, local_pid))

        pid2label = {pid_key: label for label, pid_key in enumerate(sorted(pid_container))}

        # Second pass: build dataset list
        dataset = []
        for pair_idx, pair in enumerate(self.pairs):
            for cam_idx, cam in enumerate(['cam1', 'cam2']):
                camid = pair_idx * 2 + cam_idx
                dir_path = osp.join(self.dataset_dir, pair, cam)
                img_paths = sorted(glob.glob(osp.join(dir_path, '*.png')))
                for img_path in img_paths:
                    fname = osp.basename(img_path)
                    m = pattern.search(fname)
                    if m is None:
                        continue
                    local_pid = int(m.group(1))
                    pid_key = (pair_idx, local_pid)
                    pid = pid2label[pid_key] if relabel else local_pid
                    dataset.append((img_path, pid, camid))

        return dataset
