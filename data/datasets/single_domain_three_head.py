# encoding: utf-8
"""
验证实验3: 三头同域 (Three Heads Same Domain)
所有3个Expert都用MSMT17的数据训练, 但假装来自3个不同域
用于区分: 多头结构的正则化效果 vs 域多样性带来的梯度差异

Domain labels: 0=MSMT17_copy0, 1=MSMT17_copy1, 2=MSMT17_copy2
"""

import os.path as osp
from .bases import BaseImageDataset
from .msmt17 import MSMT17
from .market1501 import Market1501


class SingleDomainThreeHead(BaseImageDataset):
    """
    单域三头实验数据集
    
    训练: MSMT17 数据复制3份, 每份标记为不同的 domain (0, 1, 2)
    测试: Market1501 (与正常实验一致)
    
    关键设计:
    - 3份数据使用相同的图片, 但有独立的 PID 空间 (每份 PID 偏移)
    - 这样每个 Expert 都在相同数据分布上训练
    - 但保持了多头结构 (3 个 Expert + 1 个 Agg)
    - 如果 Exp-3 ≈ Exp-1(正常多域) → 多头正则化是核心
    - 如果 Exp-3 << Exp-1 → 域多样性是核心
    """
    
    def __init__(self, root='/home/haoluo/data', verbose=True, **kwargs):
        super(SingleDomainThreeHead, self).__init__()
        
        # 只加载 MSMT17
        msmt17 = MSMT17(root=root, verbose=False)
        
        # 加载 Market1501 用于测试
        market = Market1501(root=root, verbose=False)
        
        # 将 MSMT17 数据复制3份, 每份标记为不同域
        # 关键设计: pid_global 对3份数据保持相同 (同一个人的全局ID不变)
        # 而 pid_original 是域内的局部ID (用于Expert classifier)
        # 这样:
        # - Expert classifier: 每个域看到 msmt17_pids 个类 (正确)
        # - Agg classifier: 看到 msmt17_pids 个类 (同一人=同一类, 不引入label noise)
        # - 与原始多域设置的唯一区别: 数据分布相同
        train = []
        
        # Domain 0: MSMT17 原始数据
        for img_path, pid, camid in msmt17.train:
            # (img_path, pid_original, pid_global, camid, domain_id)
            train.append((img_path, pid, pid, camid, 0))
        if verbose:
            print(f"Domain 0 (MSMT17 copy): {msmt17.num_train_pids} IDs, {msmt17.num_train_imgs} images")
        
        # Domain 1: MSMT17 数据, pid_original相同, pid_global相同
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, pid, camid, 1))
        if verbose:
            print(f"Domain 1 (MSMT17 copy): {msmt17.num_train_pids} IDs, {msmt17.num_train_imgs} images")
        
        # Domain 2: MSMT17 数据, pid_original相同, pid_global相同
        for img_path, pid, camid in msmt17.train:
            train.append((img_path, pid, pid, camid, 2))
        if verbose:
            print(f"Domain 2 (MSMT17 copy): {msmt17.num_train_pids} IDs, {msmt17.num_train_imgs} images")
        
        # 测试集
        query = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.query]
        gallery = [(img_path, pid, pid, camid, 3) for img_path, pid, camid in market.gallery]
        
        if verbose:
            print("=" * 50)
            print("Single-Domain Three-Head Dataset Statistics:")
            print(f"Training:   {msmt17.num_train_pids} unique IDs, {len(train)} images (same data x3, 3 pseudo-domains)")
            print(f"Query:      {market.num_query_pids} IDs, {market.num_query_imgs} images")
            print(f"Gallery:    {market.num_gallery_pids} IDs, {market.num_gallery_imgs} images")
            print("=" * 50)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids = msmt17.num_train_pids  # 全局PID数 = MSMT17的PID数 (不是3倍)
        self.num_train_imgs = len(train)
        self.num_train_cams = msmt17.num_train_cams
        
        self.num_query_pids = market.num_query_pids
        self.num_query_imgs = market.num_query_imgs
        self.num_query_cams = market.num_query_cams
        
        self.num_gallery_pids = market.num_gallery_pids
        self.num_gallery_imgs = market.num_gallery_imgs
        self.num_gallery_cams = market.num_gallery_cams
        
        # 每个域的类数相同 (都是 MSMT17 的 PID 数)
        self.domain_num_classes = [msmt17.num_train_pids, msmt17.num_train_pids, msmt17.num_train_pids]
