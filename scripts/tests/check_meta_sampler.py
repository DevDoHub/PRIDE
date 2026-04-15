# encoding: utf-8
"""
独立测试：验证当前分支的 MetaDomainSampler 是否能 100% 覆盖所有图片
使用真实数据集 msmt17_cuhksysu_cuhk03_market1501
"""
import sys
import random
from collections import defaultdict

sys.path.insert(0, '/root/reid-strong-baseline')
from data.samplers.meta_sampler import MetaDomainSampler
from data.datasets import init_dataset

BATCH_SIZE = 64
NUM_INSTANCES = 4
DATASET_NAME = 'msmt17_cuhksysu_cuhk03_market1501_full'
DATA_ROOT = './data'
SEED = 42

DOMAIN_NAMES = {0: 'MSMT17', 1: 'CUHK-SYSU', 2: 'CUHK03'}


def check(train_data):
    random.seed(SEED)
    sampler = MetaDomainSampler(train_data, batch_size=BATCH_SIZE, num_instances=NUM_INSTANCES)
    sampled = list(iter(sampler))

    total = len(train_data)
    covered = set(sampled)

    # 按 domain 统计
    domain_total_imgs = defaultdict(set)
    domain_total_pids = defaultdict(set)
    for i, item in enumerate(train_data):
        _, _, pid_global, _, domain_id = item
        domain_total_imgs[domain_id].add(i)
        domain_total_pids[domain_id].add(pid_global)

    domain_covered_imgs = defaultdict(set)
    domain_covered_pids = defaultdict(set)
    for i in covered:
        _, _, pid_global, _, domain_id = train_data[i]
        domain_covered_imgs[domain_id].add(i)
        domain_covered_pids[domain_id].add(pid_global)

    # 验证每个 batch 内只有单一 domain
    batch_domain_ok = True
    for b in range(len(sampled) // BATCH_SIZE):
        batch = sampled[b * BATCH_SIZE: (b + 1) * BATCH_SIZE]
        domains_in_batch = {train_data[i][4] for i in batch}
        if len(domains_in_batch) > 1:
            print(f"  [FAIL] batch {b} 混了多个 domain: {domains_in_batch}")
            batch_domain_ok = False
            break
    if batch_domain_ok:
        print(f"  [PASS] 每个 batch 均只含单一 domain")

    print()
    all_pass = True
    for d in sorted(domain_total_imgs.keys()):
        name = DOMAIN_NAMES.get(d, f'domain{d}')
        total_i = len(domain_total_imgs[d])
        covered_i = len(domain_covered_imgs[d])
        total_p = len(domain_total_pids[d])
        covered_p = len(domain_covered_pids[d])
        img_ok = covered_i == total_i
        pid_ok = covered_p == total_p
        status = "PASS" if (img_ok and pid_ok) else "FAIL"
        if not (img_ok and pid_ok):
            all_pass = False
        print(f"  [{status}] {name} (domain {d}): "
              f"图片 {covered_i}/{total_i} ({100*covered_i/total_i:.1f}%)  "
              f"PID {covered_p}/{total_p} ({100*covered_p/total_p:.1f}%)")
        if not img_ok:
            print(f"         *** 遗漏图片: {total_i - covered_i} 张 ***")
        if not pid_ok:
            print(f"         *** 遗漏 PID: {total_p - covered_p} 个 ***")

    print()
    global_ok = len(covered) == total
    status = "PASS" if global_ok else "FAIL"
    if not global_ok:
        all_pass = False
    print(f"  [{status}] 全局: 图片 {len(covered)}/{total} ({100*len(covered)/total:.2f}%)")
    print(f"         epoch长度={len(sampled)}, 重复={(len(sampled)-len(covered))} "
          f"({100*(len(sampled)-len(covered))/len(sampled):.1f}%)")
    print()
    print("=" * 50)
    print(f"  总结: {'全部通过 ✓' if all_pass else '存在问题 ✗'}")
    print("=" * 50)


if __name__ == '__main__':
    print(f"加载数据集 {DATASET_NAME} ...")
    dataset = init_dataset(DATASET_NAME, root=DATA_ROOT)
    print(f"训练集: {len(dataset.train)} 条\n")
    check(dataset.train)
