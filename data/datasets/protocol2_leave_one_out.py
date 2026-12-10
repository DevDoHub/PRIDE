# encoding: utf-8
"""Protocol-2 leave-one-out multi-source DG datasets for target MSMT17 and target CUHK03."""
from .bases import BaseImageDataset
from .market1501 import Market1501
from .msmt17 import MSMT17
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03


def _combine_sources_and_target(sources, target, verbose=True):
    train = []
    pid_offset = 0
    domain_num_classes = []
    max_cams = 0
    for dom_idx, (name, src_ds) in enumerate(sources):
        for img_path, pid, camid in src_ds.train:
            train.append((img_path, pid, pid + pid_offset, camid, dom_idx))
        start_p = pid_offset
        pid_offset += src_ds.num_train_pids
        domain_num_classes.append(src_ds.num_train_pids)
        max_cams = max(max_cams, src_ds.num_train_cams)
        if verbose:
            print(f"{name:10s}: {src_ds.num_train_pids:5d} IDs, {src_ds.num_train_imgs:6d} images (PID: {start_p}-{pid_offset-1}, dom={dom_idx})")

    t_name, tgt_ds = target
    query = [(img_path, pid, pid, camid, len(sources)) for img_path, pid, camid in tgt_ds.query]
    gallery = [(img_path, pid, pid, camid, len(sources)) for img_path, pid, camid in tgt_ds.gallery]
    if verbose:
        print("=" * 50)
        print(f"Protocol-2 Target [{t_name}] Statistics:")
        print(f"Training:   {pid_offset} IDs, {len(train)} images ({len(sources)} domains)")
        print(f"Query:      {tgt_ds.num_query_pids} IDs, {tgt_ds.num_query_imgs} images")
        print(f"Gallery:    {tgt_ds.num_gallery_pids} IDs, {tgt_ds.num_gallery_imgs} images")
        print("=" * 50)
    return train, query, gallery, pid_offset, max_cams, tgt_ds, domain_num_classes


class Market1501_CUHKSYSU_CUHK03_MSMT17(BaseImageDataset):
    """Protocol-2: Market1501 + CUHK-SYSU + CUHK03 (train) -> MSMT17 (test)."""
    def __init__(self, root="./data", verbose=True, **kwargs):
        super().__init__()
        m = Market1501(root=root, verbose=False)
        cs = CUHKSYSU(root=root, verbose=False)
        c3 = CUHK03(root=root, verbose=False)
        ms = MSMT17(root=root, verbose=False)
        tr, q, g, n_pids, max_c, tgt, dom_cls = _combine_sources_and_target(
            [("Market1501", m), ("CUHK-SYSU", cs), ("CUHK03", c3)], ("MSMT17", ms), verbose=verbose
        )
        self.train, self.query, self.gallery = tr, q, g
        self.num_train_pids, self.num_train_imgs, self.num_train_cams = n_pids, len(tr), max_c
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = tgt.num_query_pids, tgt.num_query_imgs, tgt.num_query_cams
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = tgt.num_gallery_pids, tgt.num_gallery_imgs, tgt.num_gallery_cams
        self.domain_num_classes = dom_cls


class Market1501_MSMT17_CUHKSYSU_CUHK03(BaseImageDataset):
    """Protocol-2: Market1501 + MSMT17 + CUHK-SYSU (train) -> CUHK03 (test)."""
    def __init__(self, root="./data", verbose=True, **kwargs):
        super().__init__()
        m = Market1501(root=root, verbose=False)
        ms = MSMT17(root=root, verbose=False)
        cs = CUHKSYSU(root=root, verbose=False)
        c3 = CUHK03(root=root, verbose=False)
        tr, q, g, n_pids, max_c, tgt, dom_cls = _combine_sources_and_target(
            [("Market1501", m), ("MSMT17", ms), ("CUHK-SYSU", cs)], ("CUHK03", c3), verbose=verbose
        )
        self.train, self.query, self.gallery = tr, q, g
        self.num_train_pids, self.num_train_imgs, self.num_train_cams = n_pids, len(tr), max_c
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = tgt.num_query_pids, tgt.num_query_imgs, tgt.num_query_cams
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = tgt.num_gallery_pids, tgt.num_gallery_imgs, tgt.num_gallery_cams
        self.domain_num_classes = dom_cls
