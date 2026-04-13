# encoding: utf-8
"""
测试 MetaDomainSampler 对 msmt17_cuhksysu_cuhk03_all_market1501 的采样覆盖率
"""

import sys
sys.path.insert(0, '/root/reid-strong-baseline')

from collections import Counter, defaultdict
from data.datasets import init_dataset
from data.samplers.meta_sampler import MetaDomainSampler


def test_sampler_coverage():
    print("=" * 70)
    print("测试 MetaDomainSampler 采样覆盖率")
    print("=" * 70)
    
    # 加载数据集
    ds = init_dataset('msmt17_cuhksysu_cuhk03_all_market1501', 
                      root='/root/reid-strong-baseline/data')
    
    # 创建采样器
    batch_size = 128
    num_instances = 4
    sampler = MetaDomainSampler(ds.train, batch_size=batch_size, num_instances=num_instances)
    
    print(f"\n配置:")
    print(f"  batch_size: {batch_size}")
    print(f"  num_instances: {num_instances}")
    print(f"  num_identities_per_batch: {sampler.num_identities_per_batch}")
    print(f"  total_batches: {sampler.total_batches}")
    print(f"  len(sampler): {len(sampler)}")
    
    # 统计每个域的图片数
    domain_images = defaultdict(set)
    for idx, item in enumerate(ds.train):
        _, _, _, _, domain_id = item
        domain_images[domain_id].add(idx)
    
    print(f"\n数据集统计:")
    for domain_id in sorted(domain_images.keys()):
        print(f"  Domain {domain_id}: {len(domain_images[domain_id])} images")
    print(f"  Total: {len(ds.train)} images")
    
    # 运行一个epoch的采样
    print(f"\n运行采样...")
    sampled_indices = list(sampler)
    print(f"  采样完成，共 {len(sampled_indices)} 个样本")
    
    # 统计每个图片被采样的次数
    sample_counts = Counter(sampled_indices)
    
    # 按域统计覆盖率
    print(f"\n" + "=" * 70)
    print("按域统计覆盖率:")
    print("=" * 70)
    
    total_covered = 0
    total_images = 0
    
    for domain_id in sorted(domain_images.keys()):
        domain_idxs = domain_images[domain_id]
        covered = sum(1 for idx in domain_idxs if sample_counts[idx] > 0)
        total_img = len(domain_idxs)
        
        # 统计该域的采样分布
        domain_counts = [sample_counts[idx] for idx in domain_idxs]
        min_count = min(domain_counts) if domain_counts else 0
        max_count = max(domain_counts) if domain_counts else 0
        avg_count = sum(domain_counts) / len(domain_counts) if domain_counts else 0
        
        domain_name = {0: 'MSMT17', 1: 'CUHK-SYSU', 2: 'CUHK03'}.get(domain_id, f'Domain{domain_id}')
        
        print(f"\n{domain_name} (domain={domain_id}):")
        print(f"  图片数: {total_img}")
        print(f"  覆盖数: {covered}")
        print(f"  覆盖率: {covered/total_img*100:.2f}%")
        print(f"  采样次数: min={min_count}, max={max_count}, avg={avg_count:.2f}")
        
        # 统计未被采样的图片
        not_sampled = [idx for idx in domain_idxs if sample_counts[idx] == 0]
        if not_sampled:
            print(f"  未采样图片数: {len(not_sampled)}")
        
        total_covered += covered
        total_images += total_img
    
    # 总体统计
    print(f"\n" + "=" * 70)
    print("总体统计:")
    print("=" * 70)
    print(f"  总图片数: {total_images}")
    print(f"  总覆盖数: {total_covered}")
    print(f"  总覆盖率: {total_covered/total_images*100:.2f}%")
    print(f"  总采样数: {len(sampled_indices)}")
    print(f"  采样/图片比: {len(sampled_indices)/total_images:.2f}x")
    
    # 检查PK结构
    print(f"\n" + "=" * 70)
    print("验证PK结构 (检查前10个batch):")
    print("=" * 70)
    
    for batch_idx in range(min(10, sampler.total_batches)):
        start = batch_idx * batch_size
        end = start + batch_size
        batch_indices = sampled_indices[start:end]
        
        # 获取这个batch的域和PID
        domains = set()
        pids = defaultdict(int)
        for idx in batch_indices:
            _, _, pid_global, _, domain_id = ds.train[idx]
            domains.add(domain_id)
            pids[pid_global] += 1
        
        domain_name = {0: 'MSMT17', 1: 'CUHK-SYSU', 2: 'CUHK03'}.get(list(domains)[0], '?')
        
        # 检查是否单域
        single_domain = len(domains) == 1
        # 检查每个PID是否有num_instances个样本
        pk_correct = all(count == num_instances for count in pids.values())
        num_pids = len(pids)
        
        status = "✓" if (single_domain and pk_correct and num_pids == sampler.num_identities_per_batch) else "✗"
        print(f"  Batch {batch_idx}: {domain_name}, {num_pids} PIDs, "
              f"single_domain={single_domain}, pk_correct={pk_correct} {status}")
    
    print(f"\n测试完成!")
    
    return total_covered == total_images


if __name__ == '__main__':
    all_covered = test_sampler_coverage()
    print(f"\n{'='*70}")
    if all_covered:
        print("✓ 所有图片都被采样到!")
    else:
        print("✗ 部分图片未被采样")
    print(f"{'='*70}")
