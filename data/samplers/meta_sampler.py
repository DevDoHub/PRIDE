# encoding: utf-8
"""
META Sampler: Each batch comes from a single domain
训练Expert1时batch全部来自domain=0
训练Expert2时batch全部来自domain=1
训练Expert3时batch全部来自domain=2

支持 DDP: 所有 GPU 同步处理相同 domain，各取不同 PID 子集
"""

import copy
import random
from collections import defaultdict
from torch.utils.data.sampler import Sampler


class MetaDomainSampler(Sampler):
    """
    META-style sampler: each batch contains samples from ONLY ONE domain
    
    Strategy:
        - Round-robin through domains (0, 1, 2, 0, 1, 2, ...)
        - Each batch: num_identities_per_batch PIDs, each with num_instances samples
        - All samples in a batch from the same domain
    
    DDP 支持:
        - 所有 rank 使用相同的 RNG seed → 保证同步处理相同 domain
        - 每个 rank 取全局 batch 的不同切片 → 不同 GPU 处理不同 PID
        - set_epoch() 控制每轮的随机种子
    """
    def __init__(self, data_source, batch_size, num_instances,
                 num_replicas=1, rank=0, seed=42):
        """
        Args:
            data_source: list of (img_path, pid_original, pid_global, camid, domain_id)
            batch_size: 全局 batch size (所有 GPU 合计)
            num_instances: number of instances per identity
            num_replicas: DDP world_size (默认 1 = 单卡)
            rank: 当前 GPU rank (默认 0)
            seed: 随机种子 (所有 rank 必须一致)
        """
        self.data_source = data_source
        self.batch_size = batch_size  # 全局 batch size
        self.num_instances = num_instances
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        
        self.num_identities_per_batch = self.batch_size // self.num_instances
        # 每个 rank 分到的 identity 数
        self.per_rank_ids = self.num_identities_per_batch // self.num_replicas
        self.per_rank_batch = self.per_rank_ids * self.num_instances
        
        # Build index: domain -> pid_global -> list of indices
        self.domain_index = defaultdict(lambda: defaultdict(list))
        self.all_domains = set()
        
        for idx, item in enumerate(self.data_source):
            _, pid_original, pid_global, _, domain_id = item
            self.domain_index[domain_id][pid_global].append(idx)
            self.all_domains.add(domain_id)
        
        self.all_domains = sorted(list(self.all_domains))
        self.num_domains = len(self.all_domains)
        
        # Calculate total batches per epoch
        self.total_batches = self._calculate_total_batches()
        self.length = self.total_batches * self.per_rank_batch
    
    def set_epoch(self, epoch):
        """DDP: 每个 epoch 设置不同种子以保证数据多样性"""
        self.epoch = epoch
        
    def _calculate_total_batches(self):
        """Calculate total batches to cover all data"""
        max_batches_per_domain = 0
        for domain_id in self.all_domains:
            num_pids = len(self.domain_index[domain_id])
            batches = max(1, num_pids // self.num_identities_per_batch)
            max_batches_per_domain = max(max_batches_per_domain, batches)
        
        # Round-robin: total_batches = max_batches * num_domains
        return max_batches_per_domain * self.num_domains
    
    def __iter__(self):
        """Generate batches in round-robin manner across domains
        
        DDP 关键: 所有 rank 使用相同 RNG → 相同 domain 顺序 + 相同 PID 采样
        每个 rank 只取自己那部分 PID 对应的 indices
        """
        # 所有 rank 使用相同 seed → 生成相同的全局 batch
        g = random.Random(self.seed + self.epoch)
        
        final_idxs = []
        
        # Create working copy of domain index
        domain_index_copy = {}
        for domain_id in self.all_domains:
            domain_index_copy[domain_id] = {pid: list(indices) for pid, indices in self.domain_index[domain_id].items()}
        
        # Round-robin through domains
        domain_cycle_idx = 0
        batches_generated = 0
        
        while batches_generated < self.total_batches:
            # Select current domain (所有 rank 一致)
            current_domain = self.all_domains[domain_cycle_idx % self.num_domains]
            domain_cycle_idx += 1
            
            # Check if current domain is exhausted, reset if needed
            if len(domain_index_copy[current_domain]) == 0:
                domain_index_copy[current_domain] = {pid: list(indices) for pid, indices in self.domain_index[current_domain].items()}
            
            # Sample PIDs from current domain (用共享 RNG，所有 rank 结果一致)
            available_pids = list(domain_index_copy[current_domain].keys())
            
            if len(available_pids) < self.num_identities_per_batch:
                selected_pids = [available_pids[g.randint(0, len(available_pids) - 1)] for _ in range(self.num_identities_per_batch)]
            else:
                selected_pids = g.sample(available_pids, self.num_identities_per_batch)
            
            # DDP: 当前 rank 只取自己的切片
            rank_start = self.rank * self.per_rank_ids
            rank_end = rank_start + self.per_rank_ids
            my_pids = selected_pids[rank_start:rank_end]
            
            # For each selected PID, sample instances
            batch_idxs = []
            for pid in my_pids:
                idx_list = list(self.domain_index[current_domain][pid])
                
                if len(idx_list) == 0:
                    continue
                    
                if len(idx_list) < self.num_instances:
                    idxs = [idx_list[g.randint(0, len(idx_list) - 1)] for _ in range(self.num_instances)]
                else:
                    idxs = g.sample(idx_list, self.num_instances)
                
                batch_idxs.extend(idxs)
            
            # 所有 rank 都要消耗完整 PID 列表（保持 RNG 同步），
            # 但只有当前 rank 的 PID 没被 pop 的也要处理
            # 这里把所有 selected_pids 都 pop 掉，保持 working copy 一致
            for pid in selected_pids:
                domain_index_copy[current_domain].pop(pid, None)
            
            final_idxs.extend(batch_idxs)
            batches_generated += 1
        
        return iter(final_idxs)
    
    def __len__(self):
        return self.length
