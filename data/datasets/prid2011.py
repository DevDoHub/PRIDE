# encoding: utf-8
"""
PRID 2011 dataset (single-shot version)
Reference:
Hirzer et al. Person Re-Identification by Descriptive and Discriminative
Classification. SCIA 2011.

Dataset statistics:
# identities in cam_a: 385, cam_b: 749
# identities appearing in both views (matching pairs): 200
# evaluation: probe = first 200 of cam_a, gallery = all 749 of cam_b
"""
import glob
import os.path as osp
import re

from .bases import BaseImageDataset


class PRID2011(BaseImageDataset):
    """
    PRID2011 (single-shot)

    Evaluation protocol A->B:
      query   : first 200 persons of cam_a  (camid=0)
      gallery : all 749 persons of cam_b    (camid=1)

    No separate training split is provided by the dataset itself.
    self.train is set to the same images as query+gallery for compatibility
    when used as a source domain (all images, relabeled).
    """
    dataset_dir = 'prid_2011'

    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(PRID2011, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.cam_a_dir = osp.join(self.dataset_dir, 'single_shot', 'cam_a')
        self.cam_b_dir = osp.join(self.dataset_dir, 'single_shot', 'cam_b')

        self._check_before_run()

        query, gallery = self._process_eval_split()
        train = self._process_train_split()

        if verbose:
            print("=> PRID2011 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = self.get_imagedata_info(self.query)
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
        """Extract integer pid from 'person_XXXX.png'."""
        fname = osp.basename(img_path)
        m = re.search(r'person_(\d+)', fname)
        assert m is not None, "Unexpected filename: {}".format(fname)
        return int(m.group(1))

    def _process_eval_split(self):
        """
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
