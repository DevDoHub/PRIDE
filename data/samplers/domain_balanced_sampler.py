# encoding: utf-8
"""
Domain-Balanced Mixed-Domain PK Sampler for Multi-Expert DG-ReID (META-DIDN).

解决标准 MixedDomainPKSampler 在域规模悬殊 (CUHK-SYSU 11934 IDs vs MSMT17 1041 IDs vs CUHK03 767 IDs)
时 ~87% 样本偏向大域、小域专家子批次过小导致 BN 统计量不稳与 Triplet 难例不足的问题。

策略:
  - 每个 batch 同时包含全部 K 个源域 (默认 3 个域)
  - 将 batch 内的 P = batch_size // num_instances 个身份名额按 1:1:...:1 均分给各域
    (例如 batch=256, K_inst=4 -> P=64 IDs -> 每域每批稳定获得 21~22 个 ID = 84~88 张原图，
     开启双视图强增强后每域专家单步实际获得 168~176 张纯本域样本)
  - 各域独立无放回抽样 PID，耗尽后独立重置，总迭代数完整覆盖最大域 (与 MetaDomainSampler 总吞吐对齐)
"""

import random
from collections import defaultdict
from torch.utils.data.sampler import Sampler


class DomainBalancedMixedPKSampler(Sampler):
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        assert batch_size % num_instances == 0, (
            f"batch_size ({batch_size}) must be divisible by num_instances ({num_instances})"
        )
        self.num_pids_per_batch = batch_size // num_instances

        # domain_id -> pid_global -> list of dataset indices
        self.domain_index = defaultdict(lambda: defaultdict(list))
        self.all_domains = set()

        for idx, item in enumerate(self.data_source):
            # format: (img_path, pid_domain, pid_global, camid, domain_id)
            _, _, pid_global, _, domain_id = item
            self.domain_index[domain_id][pid_global].append(idx)
            self.all_domains.add(domain_id)

        self.all_domains = sorted(list(self.all_domains))
        self.num_domains = len(self.all_domains)
        assert self.num_domains >= 1, "No domains found in dataset.train"
        assert self.num_pids_per_batch >= self.num_domains, (
            f"num_pids_per_batch ({self.num_pids_per_batch}) must >= num_domains ({self.num_domains})"
        )

        # 计算覆盖最大域所需的总 batch 数 (与 MetaDomainSampler 单轮总样本量对齐)
        base_pids_per_dom = self.num_pids_per_batch // self.num_domains
        max_pids = max(len(self.domain_index[d]) for d in self.all_domains)
        # 平均每批每域分配 num_pids_per_batch / num_domains 个 PID
        avg_pids_per_dom = self.num_pids_per_batch / float(self.num_domains)
        self.total_batches = max(1, int(round(max_pids / avg_pids_per_dom)))
        self.length = self.total_batches * self.batch_size

    def _allocate_domain_quotas(self, batch_idx):
        """均分 P 个 PID 名额给各域，余数按 batch_idx 轮转确保严格均衡。"""
        base = self.num_pids_per_batch // self.num_domains
        rem = self.num_pids_per_batch % self.num_domains
        quotas = {}
        for i, d in enumerate(self.all_domains):
            extra = 1 if ((i + batch_idx) % self.num_domains) < rem else 0
            quotas[d] = base + extra
        return quotas

    def __iter__(self):
        final_idxs = []

        # 各域独立维护待抽取的打乱 PID 队列，无放回消费，耗尽即重新洗牌补充
        domain_pid_pools = {}
        for d in self.all_domains:
            pids = list(self.domain_index[d].keys())
            random.shuffle(pids)
            domain_pid_pools[d] = pids

        for b_idx in range(self.total_batches):
            quotas = self._allocate_domain_quotas(b_idx)
            batch_idxs = []

            for d in self.all_domains:
                q = quotas[d]
                selected_pids = []
                while len(selected_pids) < q:
                    pool = domain_pid_pools[d]
                    if not pool:
                        pool = list(self.domain_index[d].keys())
                        random.shuffle(pool)
                        domain_pid_pools[d] = pool
                    take = min(q - len(selected_pids), len(pool))
                    # 从尾部 pop，O(1) 且避免同批重复（除非单域总 PID 数 < q）
                    for _ in range(take):
                        cand = pool.pop()
                        selected_pids.append(cand)

                for pid in selected_pids:
                    idx_list = self.domain_index[d][pid]
                    if len(idx_list) >= self.num_instances:
                        idxs = random.sample(idx_list, self.num_instances)
                    else:
                        idxs = random.choices(idx_list, k=self.num_instances)
                    batch_idxs.extend(idxs)

            final_idxs.extend(batch_idxs)

        self.length = len(final_idxs)
        return iter(final_idxs)

    def __len__(self):
        return self.length
