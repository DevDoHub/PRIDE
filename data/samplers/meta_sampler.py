# encoding: utf-8
"""
META Sampler: Each batch comes from a single domain
训练Expert1时batch全部来自domain=0
训练Expert2时batch全部来自domain=1
训练Expert3时batch全部来自domain=2
"""

import math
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
        """Calculate total batches to cover all images (ceil to avoid truncation).
        Each PID needs ceil(num_imgs / num_instances) visits to exhaust its images.
        """
        max_batches_per_domain = 0
        for domain_id in self.all_domains:
            total_pid_slots = sum(
                math.ceil(len(indices) / self.num_instances)
                for indices in self.domain_index[domain_id].values()
            )
            batches = max(1, math.ceil(total_pid_slots / self.num_identities_per_batch))
            max_batches_per_domain = max(max_batches_per_domain, batches)
        return max_batches_per_domain * self.num_domains

    def _build_pid_queue(self, domain_id):
        """Build weighted PID list: each PID appears ceil(num_imgs/k) times,
        so iterating once through the list will consume all images exactly."""
        pid_list = []
        for pid, indices in self.domain_index[domain_id].items():
            visits = math.ceil(len(indices) / self.num_instances)
            pid_list.extend([pid] * visits)
        random.shuffle(pid_list)
        return pid_list

    def __iter__(self):
        """Generate batches in round-robin manner across domains"""
        final_idxs = []

        # Weighted PID queues: one entry per required visit
        pid_queues = {d: self._build_pid_queue(d) for d in self.all_domains}

        # Image queues: domain -> pid -> remaining indices (cycles when exhausted)
        img_queues = {}
        for domain_id in self.all_domains:
            img_queues[domain_id] = {}
            for pid, indices in self.domain_index[domain_id].items():
                shuffled = list(indices)
                random.shuffle(shuffled)
                img_queues[domain_id][pid] = shuffled

        domain_cycle_idx = 0
        batches_generated = 0

        while batches_generated < self.total_batches:
            current_domain = self.all_domains[domain_cycle_idx % self.num_domains]
            domain_cycle_idx += 1

            pid_queue = pid_queues[current_domain]

            # Refill with a fresh weighted queue if not enough remaining
            while len(pid_queue) < self.num_identities_per_batch:
                pid_queue.extend(self._build_pid_queue(current_domain))

            selected_pids = pid_queue[:self.num_identities_per_batch]
            pid_queues[current_domain] = pid_queue[self.num_identities_per_batch:]

            # For each selected PID, draw instances from its image queue
            batch_idxs = []
            for pid in selected_pids:
                queue = img_queues[current_domain][pid]
                idxs = []
                while len(idxs) < self.num_instances:
                    if not queue:
                        # Queue exhausted: reshuffle all images of this PID
                        queue = list(self.domain_index[current_domain][pid])
                        random.shuffle(queue)
                    take = min(self.num_instances - len(idxs), len(queue))
                    idxs.extend(queue[:take])
                    queue = queue[take:]
                img_queues[current_domain][pid] = queue
                batch_idxs.extend(idxs)

            final_idxs.extend(batch_idxs)
            batches_generated += 1

        return iter(final_idxs)
    
    def __len__(self):
        return self.length
