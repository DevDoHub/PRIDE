# encoding: utf-8
"""
@author:  liaoxingyu
@contact: liaoxingyu2@jd.com
"""

import copy
import random
import torch
from collections import defaultdict

import numpy as np
from torch.utils.data.sampler import Sampler


class RandomIdentitySamplerWithDomain(Sampler):
    """
    每个 batch：
      - 每个 identity 至少有 num_instances 张样本
      - batch 内至少包含 min_domains 个不同 domain
      - 不强制 domain 平均
    """
    def __init__(self, data_source, batch_size, num_instances, min_domains=3):
        """
        data_source: list of (img_path, pid, camid, domain_label)
        batch_size: 总 batch size = num_identities_per_batch * num_instances
        num_instances: 每个 identity 的样本数
        min_domains: batch 内最少的 domain 数
        """
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_identities_per_batch = self.batch_size // self.num_instances
        self.min_domains = min_domains

        # domain -> pid_agg -> list[{idx: pid}]  保留原始pid信息
        self.domain_index_dic = defaultdict(lambda: defaultdict(list))
        self.all_domains = set()
        for idx, (_, pid, pid_agg, _, domain_label) in enumerate(self.data_source):
            self.domain_index_dic[domain_label][pid_agg].append({'idx': idx, 'pid': pid})
            self.all_domains.add(domain_label)
        self.all_domains = list(self.all_domains)

        # 所有 pid
        self.all_pids = []
        for d in self.domain_index_dic:
            self.all_pids.extend(list(self.domain_index_dic[d].keys()))

    def __iter__(self):
        final_idxs = []
        length = len(self.data_source)

        # 使用浅拷贝而非深拷贝，减少内存占用
        # 只拷贝dict结构，list内容共享（反正每次只读取idx）
        domain_index_dic = {d: {pid: list(indices) for pid, indices in p_dict.items()} 
                            for d, p_dict in self.domain_index_dic.items()}

        while len(final_idxs) < length:
            batch_idxs = []
            pid_per_batch = []
            domains_in_batch = set()

            # -------------------------------------------------------------
            #  STEP 1: 强制满足 min_domains (Cross-Domain 核心)
            # -------------------------------------------------------------
            # 我们需要从不同的 Domain 中采样。
            # 如果某个 Domain 空了，必须立刻原地复活（重置），保证随时有货可取。
            
            # 首先检查并重置所有空的 Domain
            for d in list(domain_index_dic.keys()):
                if len(domain_index_dic[d]) == 0:
                    # 重置这个 Domain (浅拷贝)
                    domain_index_dic[d] = {pid: list(indices) for pid, indices in self.domain_index_dic[d].items()}

            # 随机选取 min_domains 个 Domain
            available_domains = list(domain_index_dic.keys())
            if len(available_domains) >= self.min_domains:
                selected_domains = random.sample(available_domains, self.min_domains)
            else:
                selected_domains = available_domains # 不够就全上

            # 从这些 Domain 中各取 1 个 ID 放入 Batch
            for d in selected_domains:
                pids = list(domain_index_dic[d].keys())
                pid = random.choice(pids)
                
                idx_pid_list = domain_index_dic[d].pop(pid)
                # 提取实际的索引
                actual_idxs = [item['idx'] for item in idx_pid_list]
                
                if len(actual_idxs) < self.num_instances:
                    idxs = random.choices(actual_idxs, k=self.num_instances)
                else:
                    idxs = random.sample(actual_idxs, self.num_instances)
                
                batch_idxs.extend(idxs)
                pid_per_batch.append((pid, d))
                domains_in_batch.add(d)

            # -------------------------------------------------------------
            #  STEP 2: 填充剩余的 Batch 容量
            # -------------------------------------------------------------
            # 计算还剩多少空位 (IDs)
            slots_needed = self.num_identities_per_batch - len(pid_per_batch)
            
            if slots_needed > 0:
                # 扁平化所有可用的 (pid, domain)
                available_pids = [(pid, d) for d, p_dict in domain_index_dic.items() for pid in p_dict.keys()]
                
                # 开始随机填充
                random.shuffle(available_pids)
                # 取前 slots_needed 个
                # 注意：如果全场真的没那么多 ID (极罕见情况)，就取完为止
                selected = available_pids[:slots_needed]

                for pid, d in selected:
                    idx_pid_list = domain_index_dic[d].pop(pid)
                    # 提取实际的索引
                    actual_idxs = [item['idx'] for item in idx_pid_list]
                    
                    if len(actual_idxs) < self.num_instances:
                        idxs = random.choices(actual_idxs, k=self.num_instances)
                    else:
                        idxs = random.sample(actual_idxs, self.num_instances)
                    
                    batch_idxs.extend(idxs)
                    pid_per_batch.append((pid, d))
            
            # -------------------------------------------------------------
            #  STEP 3: 提交 Batch
            # -------------------------------------------------------------
            # 只有当凑满了完美 Batch (即 64 张图) 才算数。
            # 如果因为某种极端原因凑不满，就直接丢弃这一轮，进入下一轮循环继续凑。
            if len(batch_idxs) == self.batch_size:
                final_idxs.extend(batch_idxs)
            else:
                # 理论上 Step 1 和 Step 2 的复活机制保证了永远有货，
                # 不会走到这个 else，除非 num_pids_per_batch 大于 总 ID 数
                pass

        # 截断到预期的总长度 (避免无限循环导致的超量)
        
        # 强制截断到整数倍 batch_size，丢弃多余的部分
        # 这是为了防止 TripletLoss 在最后一个不完整的 batch 上报错
        total_size = len(final_idxs)
        num_batches = total_size // self.batch_size
        final_idxs = final_idxs[:num_batches * self.batch_size]

        return iter(final_idxs)
   
    def __len__(self):
        return len(self.data_source)


# New add by gu
class RandomIdentitySampler_alignedreid(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.

    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/utils/data/sampler.py.

    Args:
        data_source (Dataset): dataset to sample from.
        num_instances (int): number of instances per identity.
    """
    def __init__(self, data_source, num_instances):
        self.data_source = data_source
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        for index, (_, pid, _) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

    def __iter__(self):
        indices = torch.randperm(self.num_identities)
        ret = []
        for i in indices:
            pid = self.pids[i]
            t = self.index_dic[pid]
            replace = False if len(t) >= self.num_instances else True
            t = np.random.choice(t, size=self.num_instances, replace=replace)
            ret.extend(t)
        return iter(ret)

    def __len__(self):
        return self.num_identities * self.num_instances
