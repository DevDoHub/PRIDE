# encoding: utf-8
"""
META Sampler: Each batch comes from a single domain
训练Expert1时batch全部来自domain=0
训练Expert2时batch全部来自domain=1
训练Expert3时batch全部来自domain=2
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
    """
    def __init__(self, data_source, batch_size, num_instances):
        """
        Args:
            data_source: list of (img_path, pid_original, pid_global, camid, domain_id)
            batch_size: total batch size = num_identities_per_batch * num_instances
            num_instances: number of instances per identity
        """
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_identities_per_batch = self.batch_size // self.num_instances
        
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
        self.length = self.total_batches * self.batch_size
        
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
        """Generate batches in round-robin manner across domains"""
        final_idxs = []
        
        # Create working copy of domain index (浅拷贝，减少内存占用)
        domain_index_copy = {}
        for domain_id in self.all_domains:
            domain_index_copy[domain_id] = {pid: list(indices) for pid, indices in self.domain_index[domain_id].items()}
        
        # Round-robin through domains
        domain_cycle_idx = 0
        batches_generated = 0
        
        while batches_generated < self.total_batches:
            # Select current domain
            current_domain = self.all_domains[domain_cycle_idx % self.num_domains]
            domain_cycle_idx += 1
            
            # Check if current domain is exhausted, reset if needed
            if len(domain_index_copy[current_domain]) == 0:
                domain_index_copy[current_domain] = {pid: list(indices) for pid, indices in self.domain_index[current_domain].items()}
            
            # Sample PIDs from current domain
            available_pids = list(domain_index_copy[current_domain].keys())
            
            if len(available_pids) < self.num_identities_per_batch:
                # Not enough PIDs, sample with replacement
                selected_pids = random.choices(available_pids, k=self.num_identities_per_batch)
            else:
                # Enough PIDs, sample without replacement
                selected_pids = random.sample(available_pids, self.num_identities_per_batch)
            
            # For each selected PID, sample instances
            batch_idxs = []
            for pid in selected_pids:
                # Get fresh index list from original data (not the working copy)
                # This ensures we always have data to sample from
                idx_list = list(self.domain_index[current_domain][pid])
                
                if len(idx_list) == 0:
                    # Skip empty PID (should not happen, but safety check)
                    continue
                    
                if len(idx_list) < self.num_instances:
                    # Not enough instances, sample with replacement
                    idxs = random.choices(idx_list, k=self.num_instances)
                else:
                    # Enough instances, sample without replacement
                    idxs = random.sample(idx_list, self.num_instances)
                
                batch_idxs.extend(idxs)
            
            # Remove used PIDs from working copy AFTER sampling
            for pid in selected_pids:
                domain_index_copy[current_domain].pop(pid, None)
            
            final_idxs.extend(batch_idxs)
            batches_generated += 1
        
        return iter(final_idxs)
    
    def __len__(self):
        return self.length
