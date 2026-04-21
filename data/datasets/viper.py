# encoding: utf-8
"""
VIPeR dataset (Viewpoint Invariant Pedestrian Recognition)

Reference:
  Gray et al. Evaluating Appearance Models for Recognition, Reacquisition,
  and Tracking. PETS 2007.

Dataset statistics:
  # identities : 632  (persons 000-631)
  # cameras    : 2    (cam_a, cam_b)
  # images     : 1264 total (1 per person per camera)

Standard 10-trial evaluation protocol (following [12]):
  - 5 random 316/316 train-test splits of the 632 persons.
  - For each split, evaluate TWICE:
      * "normal"  : test half as probe+gallery
      * "swapped" : train half as probe+gallery
  - Total 10 evaluations; report CMC averaged over all 10.

split_id encoding:
  split_id = seed * 10 + swap_flag
    seed      : 0-4 (which of the 5 random splits)
    swap_flag : 0 = normal (test half), 1 = swapped (train half)

  So split_id = 0..9 encodes all 10 evaluations with seeds 0-4.
  Any split_id outside 0-9 is treated as:
      seed      = split_id // 2
      swap_flag = split_id %  2
  to support custom seeds via SEEDS list.
"""
import glob
import os.path as osp
import re

import numpy as np

from .bases import BaseImageDataset


class VIPeR(BaseImageDataset):
    """
    VIPeR (Viewpoint Invariant Pedestrian Recognition)

    Standard 10-trial protocol:
      5 random 316/316 splits × 2 (normal + swapped) = 10 evaluations.
      split_id in [0..9]:
        seed      = split_id // 2
        swap_flag = split_id %  2
    """
    dataset_dir = 'VIPeR'

    NUM_IDS    = 632
    NUM_TEST   = 316   # half used as test set
    NUM_SPLITS = 5     # 5 random splits

    def __init__(self, root='/home/haoluo/data', verbose=True, split_id=0, **kwargs):
        super(VIPeR, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.cam_a_dir   = osp.join(self.dataset_dir, 'cam_a')
        self.cam_b_dir   = osp.join(self.dataset_dir, 'cam_b')

        self._check_before_run()

        # sorted image paths and integer pids  (000 → 0, 001 → 1, …)
        self._cam_a_paths = sorted(glob.glob(osp.join(self.cam_a_dir, '*.bmp')))
        self._cam_b_paths = sorted(glob.glob(osp.join(self.cam_b_dir, '*.bmp')))
        self._cam_a_pids  = [self._parse_pid(p) for p in self._cam_a_paths]
        self._cam_b_pids  = [self._parse_pid(p) for p in self._cam_b_paths]

        assert len(self._cam_a_paths) == self.NUM_IDS, \
            f"cam_a: expected {self.NUM_IDS} images, got {len(self._cam_a_paths)}"
        assert len(self._cam_b_paths) == self.NUM_IDS, \
            f"cam_b: expected {self.NUM_IDS} images, got {len(self._cam_b_paths)}"

        # Decode split_id → (seed, swap_flag)
        seed      = split_id // 2
        swap_flag = split_id %  2

        query, gallery = self._make_trial_split(seed=seed, swap=swap_flag)
        train = self._process_train_split()

        if verbose:
            print("=> VIPeR loaded")
            swap_str = "swapped" if swap_flag else "normal"
            print(f"   split_id={split_id}  seed={seed}  mode={swap_str}")
            self.print_dataset_statistics(train, query, gallery)

        self.train   = train
        self.query   = query
        self.gallery = gallery

        self.num_train_pids,   self.num_train_imgs,   self.num_train_cams   = self.get_imagedata_info(self.train)
        self.num_query_pids,   self.num_query_imgs,   self.num_query_cams   = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        for d in [self.dataset_dir, self.cam_a_dir, self.cam_b_dir]:
            if not osp.exists(d):
                raise RuntimeError(f"'{d}' is not available")

    @staticmethod
    def _parse_pid(img_path):
        """Extract integer pid from filename 'NNN_angle.bmp'."""
        fname = osp.basename(img_path)
        m = re.match(r'^(\d+)_', fname)
        assert m is not None, f"Unexpected filename: {fname}"
        return int(m.group(1))

    def _make_trial_split(self, seed, swap=0):
        """
        Generate one (query, gallery) split.

        Args:
            seed  (int) : RNG seed for the 316/316 partition.
            swap  (int) : 0 → use test half as evaluation set,
                          1 → use train half as evaluation set.

        Returns:
            query   : list of (img_path, pid, camid=0)  — 316 cam_a images
            gallery : list of (img_path, pid, camid=1)  — 316 cam_b images
        """
        rng = np.random.RandomState(seed)
        all_pids = np.array(sorted(set(self._cam_a_pids)))   # 0..631
        perm     = rng.permutation(len(all_pids))
        test_pids  = set(all_pids[perm[:self.NUM_TEST]].tolist())
        train_pids = set(all_pids[perm[self.NUM_TEST:]].tolist())

        eval_pids = train_pids if swap else test_pids

        # build pid→path look-up for cam_b
        cam_b_lookup = {pid: path for pid, path in
                        zip(self._cam_b_pids, self._cam_b_paths)}

        query   = []
        gallery = []
        for pid, path in zip(self._cam_a_pids, self._cam_a_paths):
            if pid in eval_pids:
                query.append((path, pid, 0))
        for pid in sorted(eval_pids):
            gallery.append((cam_b_lookup[pid], pid, 1))

        return query, gallery

    def _process_train_split(self):
        """
        Training split: all 1264 images from both cameras, with relabeled pids.
        cam_a → camid=0, cam_b → camid=1.
        """
        all_paths = (
            [(p, 0) for p in self._cam_a_paths]
            + [(p, 1) for p in self._cam_b_paths]
        )
        all_raw_pids = self._cam_a_pids + self._cam_b_pids
        pid2label    = {pid: lbl for lbl, pid in enumerate(sorted(set(all_raw_pids)))}

        dataset = []
        for (img_path, camid), raw_pid in zip(all_paths, all_raw_pids):
            dataset.append((img_path, pid2label[raw_pid], camid))
        return dataset
