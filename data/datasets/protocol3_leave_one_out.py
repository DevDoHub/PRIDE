# encoding: utf-8
"""Protocol-3 (Full Source Sets: train + query + gallery) leave-one-out multi-source DG-ReID datasets.

Rigorous PID relabeling guarantees:
  1. Disjoint relabeling between each source domain's `train` split and `query + gallery` test split
     (prevents raw PID collisions such as MSMT17 where both train [0..1040] and test [0..3059] start at 0).
  2. Strict filtering of Market-1501 background distractors (`pid == 0` in gallery) and junk (`pid < 0`).
  3. Zero target-domain image leakage into `self.train`.
"""
from .bases import BaseImageDataset
from .market1501 import Market1501
from .msmt17 import MSMT17
from .cuhksysu import CUHKSYSU
from .cuhk03 import CUHK03


def _extract_full_domain_samples(name, ds):
    """Returns list of (img_path, local_contiguous_pid, camid) and num_local_pids for a full source domain."""
    if name == "CUHK-SYSU":
        # CUHK-SYSU already contains all 11,934 labeled identities (34,574 images) in ds.train
        train_pids = sorted(list({pid for _, pid, _ in ds.train}))
        p2l = {p: i for i, p in enumerate(train_pids)}
        samples = [(img_path, p2l[pid], camid) for img_path, pid, camid in ds.train]
        return samples, len(train_pids)

    # 1. Source train split (already relabeled 0..N_train-1, but re-verify contiguity)
    tr_pids = sorted(list({pid for _, pid, _ in ds.train if pid >= 0}))
    tr_p2l = {p: i for i, p in enumerate(tr_pids)}
    samples = [(img_path, tr_p2l[pid], camid) for img_path, pid, camid in ds.train if pid >= 0]
    offset = len(tr_pids)

    # 2. Source query + gallery splits (filter out Market1501 pid==0 background distractors and any pid < 0)
    raw_test = ds.query + ds.gallery
    if name in ("Market1501", "CUHK03"):
        # In Market1501 (1..1501) and CUHK03 (1..1467), valid person IDs in query/gallery are strictly > 0; pid==0 is background distractor
        valid_test = [(p, pid, cid) for p, pid, cid in raw_test if pid > 0]
    else:
        # In MSMT17, test list_query/list_gallery PIDs are 0..3059 (all 3,060 valid test identities)
        valid_test = [(p, pid, cid) for p, pid, cid in raw_test if pid >= 0]

    te_pids = sorted(list({pid for _, pid, _ in valid_test}))
    te_p2l = {p: offset + i for i, p in enumerate(te_pids)}
    # Deduplicate image paths if any file appears in both query and gallery
    seen_paths = {p for p, _, _ in samples}
    for img_path, pid, camid in valid_test:
        if img_path in seen_paths:
            continue
        seen_paths.add(img_path)
        samples.append((img_path, te_p2l[pid], camid))

    total_local_pids = offset + len(te_pids)
    return samples, total_local_pids


def _combine_full_sources_and_target(sources, target, verbose=True):
    train = []
    pid_offset = 0
    domain_num_classes = []
    max_cams = 0

    for dom_idx, (name, src_ds) in enumerate(sources):
        dom_samples, dom_n_pids = _extract_full_domain_samples(name, src_ds)
        for img_path, local_pid, camid in dom_samples:
            train.append((img_path, local_pid, local_pid + pid_offset, camid, dom_idx))
            if camid + 1 > max_cams:
                max_cams = camid + 1
        start_p = pid_offset
        pid_offset += dom_n_pids
        domain_num_classes.append(dom_n_pids)
        if verbose:
            print(
                f"[P3-Full] {name:10s}: {dom_n_pids:5d} IDs, {len(dom_samples):6d} images "
                f"(PID: {start_p}-{pid_offset-1}, dom={dom_idx})"
            )

    t_name, tgt_ds = target
    query = [(img_path, pid, pid, camid, len(sources)) for img_path, pid, camid in tgt_ds.query]
    gallery = [(img_path, pid, pid, camid, len(sources)) for img_path, pid, camid in tgt_ds.gallery]
    if verbose:
        print("=" * 56)
        print(f"Protocol-3 (Full Source Sets) Target [{t_name}] Statistics:")
        print(f"Training:   {pid_offset} IDs, {len(train)} images ({len(sources)} domains)")
        print(f"Query:      {tgt_ds.num_query_pids} IDs, {tgt_ds.num_query_imgs} images")
        print(f"Gallery:    {tgt_ds.num_gallery_pids} IDs, {tgt_ds.num_gallery_imgs} images")
        print("=" * 56)
    return train, query, gallery, pid_offset, max_cams, tgt_ds, domain_num_classes


class P3_MSMT17_CUHKSYSU_CUHK03_Market1501(BaseImageDataset):
    """Protocol-3 (Full): MSMT17 + CUHK-SYSU + CUHK03 (all splits) -> Market1501 (test)."""
    def __init__(self, root="./data", verbose=True, **kwargs):
        super().__init__()
        ms = MSMT17(root=root, verbose=False)
        cs = CUHKSYSU(root=root, verbose=False)
        c3 = CUHK03(root=root, verbose=False)
        m = Market1501(root=root, verbose=False)
        tr, q, g, n_pids, max_c, tgt, dom_cls = _combine_full_sources_and_target(
            [("MSMT17", ms), ("CUHK-SYSU", cs), ("CUHK03", c3)], ("Market1501", m), verbose=verbose
        )
        self.train, self.query, self.gallery = tr, q, g
        self.num_train_pids, self.num_train_imgs, self.num_train_cams = n_pids, len(tr), max_c
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = tgt.num_query_pids, tgt.num_query_imgs, tgt.num_query_cams
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = tgt.num_gallery_pids, tgt.num_gallery_imgs, tgt.num_gallery_cams
        self.domain_num_classes = dom_cls


class P3_Market1501_MSMT17_CUHKSYSU_CUHK03(BaseImageDataset):
    """Protocol-3 (Full): Market1501 + MSMT17 + CUHK-SYSU (all splits) -> CUHK03 (test)."""
    def __init__(self, root="./data", verbose=True, **kwargs):
        super().__init__()
        m = Market1501(root=root, verbose=False)
        ms = MSMT17(root=root, verbose=False)
        cs = CUHKSYSU(root=root, verbose=False)
        c3 = CUHK03(root=root, verbose=False)
        tr, q, g, n_pids, max_c, tgt, dom_cls = _combine_full_sources_and_target(
            [("Market1501", m), ("MSMT17", ms), ("CUHK-SYSU", cs)], ("CUHK03", c3), verbose=verbose
        )
        self.train, self.query, self.gallery = tr, q, g
        self.num_train_pids, self.num_train_imgs, self.num_train_cams = n_pids, len(tr), max_c
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = tgt.num_query_pids, tgt.num_query_imgs, tgt.num_query_cams
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = tgt.num_gallery_pids, tgt.num_gallery_imgs, tgt.num_gallery_cams
        self.domain_num_classes = dom_cls


class P3_Market1501_CUHKSYSU_CUHK03_MSMT17(BaseImageDataset):
    """Protocol-3 (Full): Market1501 + CUHK-SYSU + CUHK03 (all splits) -> MSMT17 (test)."""
    def __init__(self, root="./data", verbose=True, **kwargs):
        super().__init__()
        m = Market1501(root=root, verbose=False)
        cs = CUHKSYSU(root=root, verbose=False)
        c3 = CUHK03(root=root, verbose=False)
        ms = MSMT17(root=root, verbose=False)
        tr, q, g, n_pids, max_c, tgt, dom_cls = _combine_full_sources_and_target(
            [("Market1501", m), ("CUHK-SYSU", cs), ("CUHK03", c3)], ("MSMT17", ms), verbose=verbose
        )
        self.train, self.query, self.gallery = tr, q, g
        self.num_train_pids, self.num_train_imgs, self.num_train_cams = n_pids, len(tr), max_c
        self.num_query_pids, self.num_query_imgs, self.num_query_cams = tgt.num_query_pids, tgt.num_query_imgs, tgt.num_query_cams
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams = tgt.num_gallery_pids, tgt.num_gallery_imgs, tgt.num_gallery_cams
        self.domain_num_classes = dom_cls
