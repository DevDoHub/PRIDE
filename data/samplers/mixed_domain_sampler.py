# encoding: utf-8
"""
Domain-Balanced PK Sampler for multi-domain ReID training.

Each batch: uniformly select domains, then sample P/D identities from each domain.
This ensures every domain is well-represented regardless of its ID count.
"""

import random
from collections import defaultdict
from torch.utils.data.sampler import Sampler


class MixedDomainPKSampler(Sampler):
    """
    Domain-balanced PK sampler.

    Each batch: for each domain, sample P/D identities × K instances.
    Ensures balanced domain representation even when ID counts differ vastly
    (e.g., CUHK-SYSU 11934 IDs vs CUHK03 767 IDs).
    """

    def __init__(self, data_source, batch_size, num_instances):
        """
        Args:
            data_source: list of (img_path, pid_domain, pid_global, camid, domain_id)
            batch_size: total batch size (P * K)
            num_instances: K (instances per identity)
        """
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances

        # Build per-domain structures: domain_id -> {pid_global -> [dataset_indices]}
        self.domain_pid_index = defaultdict(lambda: defaultdict(list))
        for idx, item in enumerate(data_source):
            pid_global = item[2]
            domain_id = item[4]
            self.domain_pid_index[domain_id][pid_global].append(idx)

        self.domains = sorted(self.domain_pid_index.keys())
        self.num_domains = len(self.domains)

        # Per-domain PID lists
        self.domain_pids = {d: list(self.domain_pid_index[d].keys()) for d in self.domains}

        # P identities per batch, split evenly across domains
        self.num_pids_per_batch = batch_size // num_instances
        self.pids_per_domain = self.num_pids_per_batch // self.num_domains
        # Remainder goes to domains round-robin
        self.remainder = self.num_pids_per_batch - self.pids_per_domain * self.num_domains

        # Epoch length: based on the largest domain (so smaller domains cycle)
        max_domain_pids = max(len(pids) for pids in self.domain_pids.values())
        self.num_batches = max(1, max_domain_pids // self.pids_per_domain)
        self.length = self.num_batches * self.batch_size

    def __iter__(self):
        # Shuffle PIDs within each domain independently
        domain_pid_lists = {}
        domain_ptrs = {}
        for d in self.domains:
            pids = list(self.domain_pids[d])
            random.shuffle(pids)
            domain_pid_lists[d] = pids
            domain_ptrs[d] = 0

        final_idxs = []

        for batch_i in range(self.num_batches):
            batch_idxs = []

            for di, d in enumerate(self.domains):
                # How many PIDs from this domain
                n_pids = self.pids_per_domain + (1 if di < self.remainder else 0)

                pid_list = domain_pid_lists[d]
                ptr = domain_ptrs[d]

                selected_pids = []
                for _ in range(n_pids):
                    if ptr >= len(pid_list):
                        random.shuffle(pid_list)
                        ptr = 0
                    selected_pids.append(pid_list[ptr])
                    ptr += 1
                domain_ptrs[d] = ptr

                # For each PID, sample K instances
                for pid in selected_pids:
                    idx_list = self.domain_pid_index[d][pid]
                    if len(idx_list) < self.num_instances:
                        idxs = random.choices(idx_list, k=self.num_instances)
                    else:
                        idxs = random.sample(idx_list, self.num_instances)
                    batch_idxs.extend(idxs)

            # Shuffle within batch to mix domains
            random.shuffle(batch_idxs)
            final_idxs.extend(batch_idxs)

        return iter(final_idxs)

    def __len__(self):
        return self.length
