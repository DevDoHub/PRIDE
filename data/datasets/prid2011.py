# encoding: utf-8
"""
PRID 2011 dataset (single-shot version)
Reference:
Hirzer et al. Person Re-Identification by Descriptive and Discriminative
Classification. SCIA 2011.

Dataset statistics:
  # identities in cam_a  : 385 (persons 1-385)
  # identities in cam_b  : 749 (persons 1-749)
  # overlapping persons  : 200 (persons 1-200 appear in both cameras)
  # non-overlap in cam_b : 549 (persons 201-749)

Standard 10-trial evaluation protocol:
  - For each trial, randomly select 100 from the 200 overlapping persons as probe (cam_a).
  - Gallery: those 100 matching persons from cam_b
             + 549 non-overlapping cam_b persons (201-749)
             = 649 gallery images total.
  - The remaining 100 overlapping cam_b persons (not selected) are excluded.
  - Report CMC averaged over 10 independent trials.
"""
import glob
import os.path as osp
import re

import numpy as np

from .bases import BaseImageDataset


class PRID2011(BaseImageDataset):
    """
    PRID2011 (single-shot)

    Standard 10-trial protocol (Hirzer et al., SCIA 2011):
      For each trial:
        probe   : 100 randomly chosen from the 200 overlapping cam_a persons (camid=0)
        gallery : 100 matching cam_b persons + 549 non-overlapping cam_b persons (camid=1)
                  = 649 total, excluding the unselected 100 overlapping cam_b persons

    self.query / self.gallery hold a deterministic first trial (seed=0) for
    compatibility with the standard make_data_loader pipeline.
    Use get_trial_splits() for the full 10-trial random evaluation.

    self.train contains all single-shot images (both cameras, relabeled) so the
    dataset can also be used as a training source domain.
    """
    dataset_dir = 'prid_2011'

    # Standard protocol constants
    NUM_OVERLAP = 200   # persons 1-200 appear in both cam_a and cam_b
    NUM_PROBE   = 100   # probe size per trial
    NUM_TRIALS  = 10    # number of random trials

    def __init__(self, root='/home/haoluo/data', verbose=True, split_id=0, **kwargs):
        super(PRID2011, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.cam_a_dir = osp.join(self.dataset_dir, 'single_shot', 'cam_a')
        self.cam_b_dir = osp.join(self.dataset_dir, 'single_shot', 'cam_b')

        self._check_before_run()

        # Cache sorted paths and pids for trial generation
        self._cam_a_paths = sorted(glob.glob(osp.join(self.cam_a_dir, '*.png')))
        self._cam_b_paths = sorted(glob.glob(osp.join(self.cam_b_dir, '*.png')))
        self._cam_a_pids  = [self._parse_pid(p) for p in self._cam_a_paths]
        self._cam_b_pids  = [self._parse_pid(p) for p in self._cam_b_paths]

        # Use split_id as seed so main_test.py can request different random splits
        query, gallery = self._make_trial_split(seed=split_id)
        train = self._process_train_split()

        if verbose:
            print("=> PRID2011 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train   = train
        self.query   = query
        self.gallery = gallery

        self.num_train_pids,   self.num_train_imgs,   self.num_train_cams   = self.get_imagedata_info(self.train)
        self.num_query_pids,   self.num_query_imgs,   self.num_query_cams   = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.cam_a_dir):
            raise RuntimeError("'{}' is not available".format(self.cam_a_dir))
        if not osp.exists(self.cam_b_dir):
            raise RuntimeError("'{}' is not available".format(self.cam_b_dir))

    @staticmethod
    def _parse_pid(img_path):
        """Extract integer pid from filename 'person_XXXX.png'."""
        fname = osp.basename(img_path)
        m = re.search(r'person_(\d+)', fname)
        assert m is not None, "Unexpected filename: {}".format(fname)
        return int(m.group(1))

    def _make_trial_split(self, seed):
        """
        Generate one (query, gallery) split for the standard 10-trial protocol.

        Args:
            seed (int): RNG seed for reproducibility.

        Returns:
            query   : list of (img_path, pid, camid=0)  — 100 cam_a images
            gallery : list of (img_path, pid, camid=1)  — 649 cam_b images
        """
        rng = np.random.RandomState(seed)

        # Indices in cam_a that belong to overlapping persons (pid <= NUM_OVERLAP)
        overlap_a_idx = [i for i, pid in enumerate(self._cam_a_pids)
                         if pid <= self.NUM_OVERLAP]

        # Randomly select NUM_PROBE of them as probe
        chosen_idx = rng.choice(overlap_a_idx, self.NUM_PROBE, replace=False)
        chosen_pids = {self._cam_a_pids[i] for i in chosen_idx}

        query = [(self._cam_a_paths[i], self._cam_a_pids[i], 0)
                 for i in sorted(chosen_idx)]

        # Gallery: matching cam_b persons + non-overlapping cam_b persons
        gallery = []
        for i, (p, pid) in enumerate(zip(self._cam_b_paths, self._cam_b_pids)):
            if pid in chosen_pids:          # true match — always include
                gallery.append((p, pid, 1))
            elif pid > self.NUM_OVERLAP:    # non-overlapping distractor — always include
                gallery.append((p, pid, 1))
            # else: overlapping but not selected as probe — EXCLUDE

        return query, gallery

    def get_trial_splits(self, num_trials=None, seed=42):
        """
        Generate multiple random trial splits for the standard 10-trial evaluation.

        Args:
            num_trials (int): number of trials (default: self.NUM_TRIALS = 10).
            seed (int): base seed; trial t uses seed + t.

        Returns:
            list of (query, gallery) tuples, one per trial.
        """
        num_trials = num_trials or self.NUM_TRIALS
        return [self._make_trial_split(seed + t) for t in range(num_trials)]

    def _process_eval_split(self):
        """
        Legacy helper — returns the deterministic trial-0 split.
        Kept for backwards compatibility.

        Standard A->B evaluation (100 query / 649 gallery):
          query   : first 100 persons of cam_a (pid 1~100, camid=0)
          gallery : cam_b persons 1~100 (true matches)
                  + cam_b persons 201~749 (non-overlap distractors)
                  = 649 images total (camid=1)
          cam_b persons 101~200 are excluded from evaluation.
        PIDs are kept as-is so matching pairs share the same pid.
        """
        cam_a_paths = sorted(glob.glob(osp.join(self.cam_a_dir, '*.png')))
        cam_b_paths = sorted(glob.glob(osp.join(self.cam_b_dir, '*.png')))

        query = []
        for img_path in cam_a_paths:
            pid = self._parse_pid(img_path)
            if pid > 100:
                break
            query.append((img_path, pid, 0))  # camid=0 for cam_a

        gallery = []
        for img_path in cam_b_paths:
            pid = self._parse_pid(img_path)
            if 101 <= pid <= 200:
                continue  # exclude the "other half" overlap persons
            gallery.append((img_path, pid, 1))  # camid=1 for cam_b

        return query, gallery

    def _process_train_split(self):
        """
        For use as a source domain: all images from both cameras, relabeled.
        cam_a -> camid=0, cam_b -> camid=1
        """
        pattern = re.compile(r'person_(\d+)')
        all_paths = (
            [(p, 0) for p in sorted(glob.glob(osp.join(self.cam_a_dir, '*.png')))]
            + [(p, 1) for p in sorted(glob.glob(osp.join(self.cam_b_dir, '*.png')))]
        )

        pid_set = set()
        for img_path, camid in all_paths:
            pid_set.add(self._parse_pid(img_path))
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_set))}

        dataset = []
        for img_path, camid in all_paths:
            pid = pid2label[self._parse_pid(img_path)]
            dataset.append((img_path, pid, camid))

        return dataset
