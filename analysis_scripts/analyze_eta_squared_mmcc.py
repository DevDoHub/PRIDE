"""
analyze_eta_squared_mmcc.py
============================
用 m+m+c+c-dataset 训练的权重重新计算每个 ResNet block 的 η²_domain / η²_id。
共 4 个 domain:
  domain 0 = MSMT17     data/msmt17/test
  domain 1 = CUHK03     data/cuhk03/labeled/{query,bounding_box_test}
  domain 2 = CUHK-SYSU  data/cuhk-sysu/cropped_images
  domain 3 = Market1501 data/market1501/{query,bounding_box_test}

每个 domain 等量样本 (先 (domain, pid) 截顶 MAX_PER_PID, 再下采样到四域共同最小值)。

每个 block 输出:
  analysis_data/eta2_mmcc/eta2_report_<layer>_block<idx>.json
  analysis_data/eta2_mmcc/eta2_report_<layer>_block<idx>.txt
  analysis_data/eta2_mmcc/eta2_scatter_<layer>_block<idx>.png
全局汇总:
  analysis_data/eta2_mmcc/summary.json
  analysis_data/eta2_mmcc/summary.txt
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


WEIGHT_PATH  = '/root/reid-strong-baseline/weight/m+m+c+c-dataset/resnet50_model_90.pth'
MSMT_DIR     = '/root/reid-strong-baseline/data/msmt17/test'
CUHK03_DIR   = '/root/reid-strong-baseline/data/cuhk03/labeled'
SYSU_DIR     = '/root/reid-strong-baseline/data/cuhk-sysu/cropped_images'
MARKET_DIR   = '/root/reid-strong-baseline/data/market1501'

OUT_DIR      = '/root/reid-strong-baseline/analysis_data/eta2_mmcc'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight-path', type=str, default=WEIGHT_PATH)
    parser.add_argument('--out-dir', type=str, default=OUT_DIR)
    parser.add_argument('--batch-size', type=int, default=None)
    return parser.parse_args()

IMG_SIZE     = [384, 128]
PIXEL_MEAN   = [0.485, 0.456, 0.406]
PIXEL_STD    = [0.229, 0.224, 0.225]
BATCH_SIZE   = 128
NUM_WORKERS  = 4
DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'

BALANCE_PER_DOMAIN = True
MAX_PER_PID        = 10
TARGET_PER_DOMAIN  = None
RANDOM_SEED        = 42

DOMAIN_NAMES = {
    0: 'MSMT17',
    1: 'CUHK03',
    2: 'CUHK-SYSU',
    3: 'Market1501',
}

# 所有要分析的 block
BLOCKS = [
    ('layer1', 0), ('layer1', 1), ('layer1', 2),
    ('layer2', 0), ('layer2', 1), ('layer2', 2), ('layer2', 3),
    ('layer3', 0), ('layer3', 1), ('layer3', 2), ('layer3', 3), ('layer3', 4), ('layer3', 5),
    ('layer4', 0), ('layer4', 1), ('layer4', 2),
]


class MultiDomainDataset(Dataset):
    def __init__(self, transform):
        self.transform = transform
        self.imgs = []
        self.domains = []
        self.pids = []

    def add_msmt17(self, root, domain_id=0):
        count = 0
        for pid_dir in sorted(os.listdir(root)):
            pid_path = os.path.join(root, pid_dir)
            if not os.path.isdir(pid_path):
                continue
            try:
                pid = int(pid_dir)
            except ValueError:
                continue
            for f in sorted(os.listdir(pid_path)):
                if f.lower().endswith('.jpg'):
                    self.imgs.append(os.path.join(pid_path, f))
                    self.domains.append(domain_id)
                    self.pids.append(pid)
                    count += 1
        print('  MSMT17:     %6d 张 from %s' % (count, root))

    def add_cuhk03(self, root, domain_id=1):
        count = 0
        for sub in ('query', 'bounding_box_test'):
            d = os.path.join(root, sub)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith('.png') or f.lower().endswith('.jpg'):
                    try:
                        pid = int(f[:4])
                    except ValueError:
                        continue
                    self.imgs.append(os.path.join(d, f))
                    self.domains.append(domain_id)
                    self.pids.append(pid)
                    count += 1
        print('  CUHK03:     %6d 张 from %s' % (count, root))

    def add_cuhk_sysu(self, root, domain_id=2):
        pat = re.compile(r'^p(\d+)_s\d+\.jpg$')
        count = 0
        for f in sorted(os.listdir(root)):
            m = pat.match(f)
            if m:
                pid = int(m.group(1))
                self.imgs.append(os.path.join(root, f))
                self.domains.append(domain_id)
                self.pids.append(pid)
                count += 1
        print('  CUHK-SYSU:  %6d 张 from %s' % (count, root))

    def add_market1501(self, root, domain_id=3):
        count = 0
        for sub in ('query', 'bounding_box_test'):
            d = os.path.join(root, sub)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not f.lower().endswith('.jpg'):
                    continue
                head = f.split('_')[0]
                try:
                    pid = int(head)
                except ValueError:
                    continue
                if pid < 0:
                    # Market1501 中 -1 是 junk, 0000 是 distractor, 一律跳过
                    continue
                self.imgs.append(os.path.join(d, f))
                self.domains.append(domain_id)
                self.pids.append(pid)
                count += 1
        print('  Market1501: %6d 张 from %s' % (count, root))

    def balance_domains(self, max_per_pid=10, target_per_domain=None, seed=42):
        rng = np.random.RandomState(seed)
        imgs = np.array(self.imgs)
        domains = np.array(self.domains)
        pids = np.array(self.pids)
        n0 = len(imgs)

        keep_mask = np.zeros(n0, dtype=bool)
        for d in np.unique(domains):
            for p in np.unique(pids[domains == d]):
                idx = np.where((domains == d) & (pids == p))[0]
                if len(idx) > max_per_pid:
                    idx = rng.choice(idx, max_per_pid, replace=False)
                keep_mask[idx] = True
        imgs, domains, pids = imgs[keep_mask], domains[keep_mask], pids[keep_mask]

        per_domain_counts = {int(d): int((domains == d).sum())
                             for d in np.unique(domains)}
        if target_per_domain is None:
            target_per_domain = min(per_domain_counts.values())

        keep_mask = np.zeros(len(imgs), dtype=bool)
        for d in np.unique(domains):
            idx = np.where(domains == d)[0]
            if len(idx) > target_per_domain:
                idx = rng.choice(idx, target_per_domain, replace=False)
            keep_mask[idx] = True
        imgs, domains, pids = imgs[keep_mask], domains[keep_mask], pids[keep_mask]

        self.imgs = imgs.tolist()
        self.domains = domains.tolist()
        self.pids = pids.tolist()

        print('  ▶ 域均衡: %d → %d  (max_per_pid=%d, target_per_domain=%d)' % (
            n0, len(self.imgs), max_per_pid, target_per_domain))
        for d in sorted(np.unique(domains).tolist()):
            mask = domains == d
            print('     domain %d (%s): %d 张, %d 个 ID' % (
                int(d), DOMAIN_NAMES[int(d)], int(mask.sum()),
                len(np.unique(pids[mask]))))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = Image.open(self.imgs[idx]).convert('RGB')
        return self.transform(img), self.domains[idx], self.pids[idx]


def compute_eta2(feats, labels):
    grand_mean = feats.mean(0)
    ss_total = ((feats - grand_mean) ** 2).sum(0)
    ss_between = np.zeros(feats.shape[1], dtype=np.float64)
    for lab in np.unique(labels):
        mask = labels == lab
        n = mask.sum()
        gm = feats[mask].mean(0)
        ss_between += n * (gm - grand_mean) ** 2
    return (ss_between / np.maximum(ss_total, 1e-8)).astype(np.float32)


def compute_eta2_domain(feats, domains):
    return compute_eta2(feats, domains)


def compute_eta2_id_within(feats, domains, pids):
    per_domain = []
    for d in np.unique(domains):
        mask = domains == d
        feats_d = feats[mask]
        pids_d = pids[mask]
        if len(np.unique(pids_d)) < 2:
            continue
        per_domain.append(compute_eta2(feats_d, pids_d))
    if not per_domain:
        return np.zeros(feats.shape[1], dtype=np.float32)
    return np.mean(per_domain, axis=0).astype(np.float32)


def quadrant(eta2_d, eta2_i, thresh=0.10):
    if eta2_d >= thresh and eta2_i < thresh:
        return 'DomainSpecific'
    if eta2_d < thresh and eta2_i >= thresh:
        return 'IDRelevant'
    if eta2_d >= thresh and eta2_i >= thresh:
        return 'Mixed'
    return 'Noise'


def build_report(eta2_domain, eta2_id, feats=None, domains=None,
                 spatial_zero_rate=None,
                 top_k=30, thresh=0.10,
                 reliable_std_thresh=1e-3, reliable_max_zero=0.995):
    """生成每通道报告; 新增字段帮助识别伪通道."""
    D = len(eta2_domain)
    channels = []
    if feats is not None:
        gap_std = feats.std(axis=0)
        gap_zero_rate = (feats == 0).mean(axis=0)
        per_domain_mean = {}
        per_domain_std = {}
        for d in np.unique(domains).tolist():
            mask = domains == d
            per_domain_mean[int(d)] = feats[mask].mean(axis=0)
            per_domain_std[int(d)] = feats[mask].std(axis=0)
    else:
        gap_std = np.zeros(D)
        gap_zero_rate = np.zeros(D)
        per_domain_mean = {}
        per_domain_std = {}

    for c in range(D):
        if per_domain_mean:
            domain_means = np.array([per_domain_mean[d][c]
                                     for d in sorted(per_domain_mean.keys())])
            domain_stds = np.array([per_domain_std[d][c]
                                    for d in sorted(per_domain_mean.keys())])
            pref = int(np.argmax(np.abs(domain_means)))
            second_max = np.sort(np.abs(domain_means))[-2] if len(domain_means) > 1 else 0
            pref_ratio = (float(abs(domain_means[pref])) /
                          max(float(second_max), 1e-12))
            per_domain_mean_list = [float(x) for x in domain_means]
            per_domain_std_list = [float(x) for x in domain_stds]
        else:
            pref = -1
            pref_ratio = float('nan')
            per_domain_mean_list = []
            per_domain_std_list = []

        spatial_zr = (float(spatial_zero_rate[c])
                      if spatial_zero_rate is not None else float('nan'))
        is_reliable = bool(gap_std[c] > reliable_std_thresh and
                           (spatial_zero_rate is None or
                            spatial_zr < reliable_max_zero))

        channels.append({
            'channel': c,
            'eta2_domain': float(eta2_domain[c]),
            'eta2_id': float(eta2_id[c]),
            'quadrant': quadrant(eta2_domain[c], eta2_id[c], thresh),
            'gap_std': float(gap_std[c]),
            'gap_zero_rate': float(gap_zero_rate[c]),
            'spatial_zero_rate': spatial_zr,
            'per_domain_gap_mean': per_domain_mean_list,
            'per_domain_gap_std': per_domain_std_list,
            'preferred_domain': pref,
            'preferred_domain_name': (DOMAIN_NAMES.get(pref, 'NA')
                                     if pref >= 0 else 'NA'),
            'preferred_mean_ratio': pref_ratio,
            'reliable': is_reliable,
        })
    quad_counts = Counter(ch['quadrant'] for ch in channels)
    by_domain = sorted(channels, key=lambda x: -x['eta2_domain'])[:top_k]
    by_id     = sorted(channels, key=lambda x: -x['eta2_id'])[:top_k]
    inv_id    = sorted(
        [ch for ch in channels if ch['eta2_domain'] < thresh],
        key=lambda x: -x['eta2_id'],
    )[:top_k]
    reliable_dom = sorted(
        [ch for ch in channels if ch['reliable']],
        key=lambda x: -x['eta2_domain'],
    )[:top_k]
    return {
        'total_channels': D,
        'threshold': thresh,
        'quadrant_counts': dict(quad_counts),
        'reliable_count': int(sum(ch['reliable'] for ch in channels)),
        'top_domain_specific': by_domain,
        'top_id_relevant': by_id,
        'top_inv_id': inv_id,
        'reliable_top_domain': reliable_dom,
        'all_channels': channels,
    }


def write_block_text(report, layer, idx, txt_path):
    lines = []
    lines.append('=' * 72)
    lines.append('  η² 方差分解 (m+m+c+c-dataset)  block=%s.%d' % (layer, idx))
    lines.append('=' * 72)
    lines.append('  总通道数: %d    阈值: %.2f' % (
        report['total_channels'], report['threshold']))
    lines.append('  reliable 通道数: %d / %d  (gap_std>1e-3 且 spatial_zero_rate<99.5%%)' %
                 (report.get('reliable_count', -1), report['total_channels']))
    lines.append('  四象限分布:')
    for q, n in sorted(report['quadrant_counts'].items()):
        pct = 100.0 * n / report['total_channels']
        lines.append('    %-20s  %4d 个  (%.1f%%)' % (q, n, pct))

    def fmt_table(title, lst):
        lines.append('')
        lines.append('-' * 92)
        lines.append('  ' + title)
        lines.append('  %-8s  %-12s  %-12s  %-12s  %-7s  %-12s  %-11s  %-18s' % (
            'channel', 'eta2_domain', 'eta2_id', 'gap_std', 'reliab',
            'pref_dom', 'pref_ratio', 'quadrant'))
        lines.append('  ' + '-' * 90)
        for ch in lst:
            lines.append('  %-8d  %-12.4f  %-12.4f  %-12.6f  %-7s  %-12s  %-11.2f  %-18s' % (
                ch['channel'], ch['eta2_domain'], ch['eta2_id'],
                ch.get('gap_std', 0.0),
                'Y' if ch.get('reliable', False) else 'N',
                ch.get('preferred_domain_name', 'NA'),
                ch.get('preferred_mean_ratio', float('nan')),
                ch['quadrant']))

    fmt_table('Top-30 by eta2_domain (含伪通道)', report['top_domain_specific'])
    fmt_table('Top-30 RELIABLE high-domain (gap_std>1e-3 + spatial_zero<99.5%)',
              report.get('reliable_top_domain', []))
    fmt_table('Top-30 domain-invariant ID',
              report['top_inv_id'])
    lines.append('')
    lines.append('=' * 92)
    text = '\n'.join(lines)
    with open(txt_path, 'w') as f:
        f.write(text + '\n')


def save_scatter(eta2_domain, eta2_id, layer, idx, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(eta2_id, eta2_domain, s=4, alpha=0.4, c='steelblue')
    th = 0.10
    ax.axhline(th, c='red', ls='--', lw=0.8, label='threshold=%.2f' % th)
    ax.axvline(th, c='red', ls='--', lw=0.8)
    ax.set_xlabel('eta2_id (within-domain)')
    ax.set_ylabel('eta2_domain')
    ax.set_title('m+m+c+c model %s.%d  (4 domains, balanced)' % (layer, idx))
    ax.text(0.02, 0.95, 'DomainSpecific', transform=ax.transAxes,
            color='red', fontsize=9, va='top')
    ax.text(0.65, 0.95, 'Mixed', transform=ax.transAxes,
            color='purple', fontsize=9, va='top')
    ax.text(0.02, 0.05, 'Noise', transform=ax.transAxes,
            color='gray', fontsize=9)
    ax.text(0.65, 0.05, 'IDRelevant', transform=ax.transAxes,
            color='green', fontsize=9)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


@torch.no_grad()
def extract_all_block_features(model, loader, blocks):
    """对所有 block 一次性提取 (B, C) GAP 特征.
    为了避免显存爆炸, hook 内立刻做 GAP, 只保留 (B, C).
    同时累积 spatial 'feat <= 0' 的统计 (用于 spatial_zero_rate)."""
    backbone = model.backbone
    gap = model.gap
    buffers = {key: [] for key in blocks}
    handles = []
    cache = {}
    # spatial zero accumulator: 每个 block 累积一份 (zero_sum_per_channel, total_per_channel)
    zero_sum = {key: None for key in blocks}
    total_count = {key: 0 for key in blocks}

    def make_hook(key):
        def hook(_m, _inp, out):
            # out: (B, C, H, W)
            cache[key] = gap(out).flatten(1).detach()
            zsum = (out == 0).sum(dim=(0, 2, 3)).detach()
            if zero_sum[key] is None:
                zero_sum[key] = zsum.cpu().double()
            else:
                zero_sum[key] += zsum.cpu().double()
            B, _, H, W = out.shape
            total_count[key] += B * H * W
        return hook

    for layer, idx in blocks:
        key = (layer, idx)
        target = getattr(backbone, layer)[idx]
        handles.append(target.register_forward_hook(make_hook(key)))

    all_domains, all_pids = [], []
    try:
        for imgs, doms, pids in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            cache.clear()
            _ = backbone(imgs)
            for key in blocks:
                buffers[key].append(cache[key].cpu().to(torch.float16))
            all_domains.append(doms)
            all_pids.append(pids)
    finally:
        for h in handles:
            h.remove()

    feats = {k: torch.cat(v).float().numpy() for k, v in buffers.items()}
    domains = torch.cat(all_domains).numpy().astype(np.int32)
    pids = torch.cat(all_pids).numpy().astype(np.int32)
    spatial_zero = {k: (zero_sum[k].numpy() / max(total_count[k], 1))
                    for k in blocks}
    return feats, domains, pids, spatial_zero


def main():
    args = parse_args()
    weight_path = args.weight_path
    out_dir = args.out_dir
    batch_size = args.batch_size if args.batch_size is not None else BATCH_SIZE
    os.makedirs(out_dir, exist_ok=True)
    print('DEVICE:', DEVICE)
    print('WEIGHT_PATH:', weight_path)
    print('OUT_DIR:', out_dir)

    transform = T.Compose([
        T.Resize(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(PIXEL_MEAN, PIXEL_STD),
    ])
    ds = MultiDomainDataset(transform)
    print('\n▶ 加载数据集 ...')
    ds.add_msmt17(MSMT_DIR, 0)
    ds.add_cuhk03(CUHK03_DIR, 1)
    ds.add_cuhk_sysu(SYSU_DIR, 2)
    ds.add_market1501(MARKET_DIR, 3)
    print('  总计: %d 张' % len(ds))

    if BALANCE_PER_DOMAIN:
        print('\n▶ 域均衡子采样 ...')
        ds.balance_domains(max_per_pid=MAX_PER_PID,
                           target_per_domain=TARGET_PER_DOMAIN,
                           seed=RANDOM_SEED)

    loader = DataLoader(ds, batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

    print('\n▶ 加载模型 ...')
    model = torch.load(weight_path, map_location='cpu', weights_only=False)
    model.eval().to(DEVICE)

    print('\n▶ 一次前向提取所有 block GAP 特征 ...')
    feats, domains, pids, spatial_zero = extract_all_block_features(
        model, loader, BLOCKS)

    summary = []
    for (layer, idx) in BLOCKS:
        key = (layer, idx)
        f = feats[key]
        block_no = idx + 1
        print('\n▶ %s.%d  shape=%s' % (layer, idx, f.shape))
        eta_d = compute_eta2_domain(f, domains)
        eta_i = compute_eta2_id_within(f, domains, pids)
        report = build_report(eta_d, eta_i,
                              feats=f, domains=domains,
                              spatial_zero_rate=spatial_zero[key],
                              top_k=30, thresh=0.10)

        json_path = os.path.join(out_dir,
                                 'eta2_report_%s_block%d.json' % (layer, block_no))
        txt_path  = os.path.join(out_dir,
                                 'eta2_report_%s_block%d.txt' % (layer, block_no))
        png_path  = os.path.join(out_dir,
                                 'eta2_scatter_%s_block%d.png' % (layer, block_no))

        with open(json_path, 'w') as fp:
            json.dump(report, fp, indent=2)
        write_block_text(report, layer, idx, txt_path)
        save_scatter(eta_d, eta_i, layer, idx, png_path)
        print('  JSON:', json_path)
        print('  TXT :', txt_path)
        print('  PNG :', png_path)

        summary.append({
            'block': '%s.%d' % (layer, idx),
            'layer': layer,
            'block_no': block_no,
            'channels': int(report['total_channels']),
            'reliable_count': int(report['reliable_count']),
            'eta2_domain_mean': float(eta_d.mean()),
            'eta2_domain_max': float(eta_d.max()),
            'eta2_id_mean': float(eta_i.mean()),
            'eta2_id_max': float(eta_i.max()),
            'quadrant_counts': report['quadrant_counts'],
        })

    summary_obj = {
        'weight_path': weight_path,
        'domain_names': {str(k): v for k, v in DOMAIN_NAMES.items()},
        'config': {
            'balance_per_domain': BALANCE_PER_DOMAIN,
            'max_per_pid': MAX_PER_PID,
            'target_per_domain': TARGET_PER_DOMAIN,
            'seed': RANDOM_SEED,
            'batch_size': batch_size,
            'img_size': IMG_SIZE,
        },
        'blocks': summary,
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary_obj, f, indent=2)

    lines = []
    lines.append('4 domains: Market1501 + MSMT17 + CUHK03 + CUHK-SYSU')
    lines.append('weight: %s' % weight_path)
    lines.append('balanced domains, max_per_pid=%d' % MAX_PER_PID)
    lines.append('')
    lines.append('%-12s %8s %10s %12s %12s %12s %12s   quadrants' % (
        'block', 'chs', 'reliable', 'etaD_mean', 'etaD_max',
        'etaI_mean', 'etaI_max'))
    for s in summary:
        qs = s['quadrant_counts']
        qstr = ' '.join('%s=%d' % (k, qs.get(k, 0))
                        for k in ['DomainSpecific', 'IDRelevant', 'Mixed', 'Noise'])
        lines.append('%-12s %8d %10d %12.4f %12.4f %12.4f %12.4f   %s' % (
            s['block'], s['channels'], s.get('reliable_count', -1),
            s['eta2_domain_mean'], s['eta2_domain_max'],
            s['eta2_id_mean'], s['eta2_id_max'], qstr))
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))
    print('\n所有结果在:', out_dir)


if __name__ == '__main__':
    main()
