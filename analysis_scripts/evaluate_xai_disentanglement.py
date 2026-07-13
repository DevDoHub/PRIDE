"""Unified source-only evaluation for post-GAP XAI disentanglers.

This script never reads Market query/gallery.  It evaluates fresh domain
probes on held-out source PIDs, domain/identity effect sizes, retrieval
geometry preservation, and a norm-matched random rank-r removal control.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import cfg
from data.datasets import ImageDataset, init_dataset
from data.transforms import build_transforms


def parse_model_specifications(values):
    specifications = []
    for value in values:
        if '=' not in value:
            raise ValueError('--model must use NAME=/absolute/path.pth')
        name, path = value.split('=', 1)
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        specifications.append((name, path))
    return specifications


def source_collate(batch):
    images, _, global_pids, _, domains = zip(*batch)
    return (
        torch.stack(images),
        torch.tensor(global_pids, dtype=torch.long),
        torch.tensor(domains, dtype=torch.long),
    )


def make_balanced_source_loader(configuration, per_domain, max_per_pid,
                                batch_size, workers, seed):
    dataset = init_dataset(
        configuration.DATASETS.NAMES, root=configuration.DATASETS.ROOT_DIR
    )
    # Only dataset.train is touched.  Market query/gallery remain inaccessible.
    grouped = {}
    for item in dataset.train:
        _, _, global_pid, _, domain = item
        grouped.setdefault((int(domain), int(global_pid)), []).append(item)

    rng = random.Random(seed)
    selected = []
    domain_counts = {}
    domains = sorted({domain for domain, _ in grouped})
    for domain in domains:
        pids = [pid for d, pid in grouped if d == domain]
        rng.shuffle(pids)
        domain_items = []
        # Prefer repeated-PID samples so identity preservation is measurable.
        repeated = [pid for pid in pids if len(grouped[(domain, pid)]) >= 2]
        singletons = [pid for pid in pids if len(grouped[(domain, pid)]) < 2]
        for pid in repeated + singletons:
            items = list(grouped[(domain, pid)])
            rng.shuffle(items)
            domain_items.extend(items[:max_per_pid])
            if len(domain_items) >= per_domain:
                break
        domain_items = domain_items[:per_domain]
        selected.extend(domain_items)
        domain_counts[domain] = len(domain_items)

    common_count = min(domain_counts.values())
    selected = [
        item for domain in domains
        for item in [x for x in selected if int(x[-1]) == domain][:common_count]
    ]
    transform = build_transforms(configuration, is_train=False)
    image_dataset = ImageDataset(selected, transform)
    loader = DataLoader(
        image_dataset, batch_size=batch_size, shuffle=False,
        num_workers=workers, collate_fn=source_collate,
        pin_memory=False,
    )
    return loader, domain_counts, common_count


def checkpoint_model(path):
    checkpoint = torch.load(path, map_location='cpu')
    if not hasattr(checkpoint, 'backbone'):
        raise TypeError(
            'This evaluator expects an Ignite-saved model object with backbone; '
            f'got {type(checkpoint)} from {path}'
        )
    return checkpoint


def backbone_digest(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.backbone.state_dict().items()):
        digest.update(key.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def extract_features(model, loader, device):
    model.to(device)
    model.eval()
    raw_features = []
    identity_features = []
    pids = []
    domains = []
    disentangler = getattr(model, 'embedding_disentangler', None)

    for images, batch_pids, batch_domains in loader:
        images = images.to(device)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            feature_map = model.backbone(images)
            raw = model.gap(feature_map).flatten(1)
        if disentangler is None:
            identity = raw
        else:
            identity = disentangler(raw)['identity_features']
        raw_features.append(raw.float().cpu())
        identity_features.append(identity.float().cpu())
        pids.append(batch_pids)
        domains.append(batch_domains)

    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        torch.cat(raw_features).numpy(),
        torch.cat(identity_features).numpy(),
        torch.cat(pids).numpy(),
        torch.cat(domains).numpy(),
    )


def norm_matched_random_removal(raw, rank, removal_ratio, seed):
    rng = np.random.RandomState(seed)
    basis = rng.randn(raw.shape[1], rank).astype(np.float32)
    basis, _ = np.linalg.qr(basis)
    centered = raw - raw.mean(0, keepdims=True)
    projected = centered.dot(basis).dot(basis.T)
    projected_norm = np.linalg.norm(projected, axis=1, keepdims=True)
    target_norm = removal_ratio * np.linalg.norm(
        raw, axis=1, keepdims=True
    )
    removal = projected * target_norm / np.maximum(projected_norm, 1e-12)
    return raw - removal


def domain_effect_metrics(features, domains):
    x = features.astype(np.float64)
    grand = x.mean(0)
    ss_total = ((x - grand) ** 2).sum(0)
    ss_between = np.zeros(x.shape[1], dtype=np.float64)
    classes = np.unique(domains)
    domain_means = []
    counts = []
    for domain in classes:
        mask = domains == domain
        mean = x[mask].mean(0)
        domain_means.append(mean)
        counts.append(mask.sum())
        ss_between += mask.sum() * (mean - grand) ** 2
    eta_channels = ss_between / np.maximum(ss_total, 1e-12)

    normalized = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    normalized_grand = normalized.mean(0)
    matrix = np.stack([
        np.sqrt(count) * (mean - normalized_grand)
        for count, mean in zip(
            counts,
            [normalized[domains == domain].mean(0) for domain in classes]
        )
    ])
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    directions = vt[:max(len(classes) - 1, 1)]
    projected = (normalized - normalized_grand).dot(directions.T)
    projected_total = (projected ** 2).sum(0)
    projected_between = np.zeros(projected.shape[1])
    for domain in classes:
        mask = domains == domain
        mean = projected[mask].mean(0)
        projected_between += mask.sum() * mean ** 2
    eta_projection = projected_between / np.maximum(projected_total, 1e-12)

    ss_within = np.maximum(ss_total - ss_between, 0.0)
    trace_f = (
        ss_between.sum() / max(len(classes) - 1, 1)
    ) / max(ss_within.sum() / max(len(x) - len(classes), 1), 1e-12)
    return {
        'eta_domain_channel_mean': float(eta_channels.mean()),
        'eta_domain_channel_max': float(eta_channels.max()),
        'eta_domain_projection': float(eta_projection.max()),
        'trace_f_domain': float(trace_f),
    }


def identity_effect_metrics(features, domains, pids):
    x = features.astype(np.float64)
    eta_values = []
    trace_values = []
    for domain in np.unique(domains):
        domain_mask = domains == domain
        xd, pd = x[domain_mask], pids[domain_mask]
        unique, counts = np.unique(pd, return_counts=True)
        valid = unique[counts >= 2]
        keep = np.isin(pd, valid)
        xd, pd = xd[keep], pd[keep]
        if len(valid) < 2:
            continue
        grand = xd.mean(0)
        ss_between = np.zeros(xd.shape[1], dtype=np.float64)
        for pid in valid:
            mask = pd == pid
            mean = xd[mask].mean(0)
            ss_between += mask.sum() * (mean - grand) ** 2
        ss_total = ((xd - grand) ** 2).sum(0)
        ss_within = np.maximum(ss_total - ss_between, 0.0)
        eta_values.append(ss_between.sum() / max(ss_total.sum(), 1e-12))
        trace_values.append(
            (ss_between.sum() / max(len(valid) - 1, 1))
            / max(ss_within.sum() / max(len(xd) - len(valid), 1), 1e-12)
        )
    return {
        'eta_identity_trace': float(np.mean(eta_values)),
        'trace_f_identity': float(np.mean(trace_values)),
    }


def knn_pid_accuracy(features, domains, pids, chunk_size=512):
    normalized = features / np.maximum(
        np.linalg.norm(features, axis=1, keepdims=True), 1e-12
    )
    correct = 0
    total = 0
    for domain in np.unique(domains):
        mask = domains == domain
        xd, pd = normalized[mask], pids[mask]
        _, counts = np.unique(pd, return_counts=True)
        valid_pids = set(np.unique(pd)[counts >= 2].tolist())
        valid_mask = np.array([pid in valid_pids for pid in pd])
        xd, pd = xd[valid_mask], pd[valid_mask]
        for start in range(0, len(xd), chunk_size):
            similarities = xd[start:start + chunk_size].dot(xd.T)
            rows = np.arange(start, min(start + chunk_size, len(xd)))
            similarities[np.arange(len(rows)), rows] = -np.inf
            nearest = similarities.argmax(1)
            correct += int((pd[nearest] == pd[rows]).sum())
            total += len(rows)
    return float(correct / max(total, 1))


def heldout_pid_split(domains, pids, train_fraction, seed):
    rng = np.random.RandomState(seed)
    train_mask = np.zeros(len(pids), dtype=bool)
    test_mask = np.zeros(len(pids), dtype=bool)
    for domain in np.unique(domains):
        domain_pids = np.unique(pids[domains == domain])
        rng.shuffle(domain_pids)
        split = max(1, int(len(domain_pids) * train_fraction))
        train_pids = set(domain_pids[:split].tolist())
        domain_mask = domains == domain
        train_mask |= domain_mask & np.array([
            pid in train_pids for pid in pids
        ])
        test_mask |= domain_mask & ~np.array([
            pid in train_pids for pid in pids
        ])
    return train_mask, test_mask


def train_fresh_probe(features, domains, train_mask, test_mask, nonlinear,
                      epochs, device, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(features).float()
    x = F.normalize(x, dim=1)
    y = torch.from_numpy(domains).long()
    train_x, train_y = x[train_mask].to(device), y[train_mask].to(device)
    test_x, test_y = x[test_mask].to(device), y[test_mask].to(device)
    if nonlinear:
        probe = nn.Sequential(
            nn.Linear(x.size(1), 128), nn.GELU(), nn.Linear(128, 3)
        ).to(device)
    else:
        probe = nn.Linear(x.size(1), 3).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size = 256
    for _ in range(epochs):
        probe.train()
        permutation = torch.randperm(len(train_x), device=device)
        for start in range(0, len(train_x), batch_size):
            indices = permutation[start:start + batch_size]
            loss = F.cross_entropy(probe(train_x[indices]), train_y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    probe.eval()
    with torch.no_grad():
        train_accuracy = (probe(train_x).argmax(1) == train_y).float().mean()
        predictions = probe(test_x).argmax(1)
        test_accuracy = (predictions == test_y).float().mean()
        per_domain = []
        for domain in range(3):
            mask = test_y == domain
            per_domain.append(float((predictions[mask] == domain).float().mean()))
    return {
        'train_accuracy': float(train_accuracy),
        'test_accuracy': float(test_accuracy),
        'test_per_domain': per_domain,
    }


def geometry_metrics(raw, variant, sample_limit, seed):
    raw_n = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    var_n = variant / np.maximum(
        np.linalg.norm(variant, axis=1, keepdims=True), 1e-12
    )
    cosine = (raw_n * var_n).sum(1).mean()
    removed = np.linalg.norm(raw - variant, axis=1).mean() / max(
        np.linalg.norm(raw, axis=1).mean(), 1e-12
    )
    rng = np.random.RandomState(seed)
    indices = rng.choice(
        len(raw), size=min(sample_limit, len(raw)), replace=False
    )
    raw_similarity = raw_n[indices].dot(raw_n[indices].T)
    variant_similarity = var_n[indices].dot(var_n[indices].T)
    return {
        'cosine_to_raw': float(cosine),
        'removed_norm_ratio': float(removed),
        'relation_mae': float(np.abs(
            raw_similarity - variant_similarity
        ).mean()),
    }


def evaluate_variant(name, features, raw, domains, pids, train_mask,
                     test_mask, args, device):
    metrics = {'variant': name, 'num_samples': int(len(features))}
    metrics.update(domain_effect_metrics(features, domains))
    metrics.update(identity_effect_metrics(features, domains, pids))
    metrics.update(geometry_metrics(raw, features, 1024, args.seed))
    metrics['knn_pid_accuracy'] = knn_pid_accuracy(features, domains, pids)
    linear = train_fresh_probe(
        features, domains, train_mask, test_mask, False,
        args.probe_epochs, device, args.seed
    )
    mlp = train_fresh_probe(
        features, domains, train_mask, test_mask, True,
        args.probe_epochs, device, args.seed
    ) if not args.skip_mlp else None
    metrics['linear_probe_train'] = linear['train_accuracy']
    metrics['linear_probe_test'] = linear['test_accuracy']
    metrics['linear_probe_per_domain'] = linear['test_per_domain']
    if mlp is not None:
        metrics['mlp_probe_train'] = mlp['train_accuracy']
        metrics['mlp_probe_test'] = mlp['test_accuracy']
        metrics['mlp_probe_per_domain'] = mlp['test_per_domain']
    return metrics


def write_reports(rows, output_dir, metadata):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'report.json'), 'w') as handle:
        json.dump({'metadata': metadata, 'results': rows}, handle, indent=2)
    scalar_keys = sorted({
        key for row in rows for key, value in row.items()
        if not isinstance(value, (list, dict))
    })
    with open(os.path.join(output_dir, 'summary.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in scalar_keys})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument(
        '--config', default='configs/multi_domain_dch_finetune_xai_subspace.yml'
    )
    parser.add_argument('--output-dir', default='analysis_data/xai_source_only')
    parser.add_argument('--per-domain', type=int, default=3000)
    parser.add_argument('--max-per-pid', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--probe-epochs', type=int, default=25)
    parser.add_argument('--skip-mlp', action='store_true')
    parser.add_argument('--random-rank', type=int, default=8)
    parser.add_argument('--random-removal-ratio', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.freeze()
    specifications = parse_model_specifications(args.model)
    loader, domain_counts, common_count = make_balanced_source_loader(
        cfg, args.per_domain, args.max_per_pid,
        args.batch_size, args.workers, args.seed
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    metadata = {
        'source_only': True,
        'target_dataset_used': False,
        'domain_counts_before_common_trim': domain_counts,
        'samples_per_domain': common_count,
        'models': dict(specifications),
    }

    reference_pids = None
    reference_domains = None
    train_mask = test_mask = None
    seen_random_controls = set()
    backbone_hashes = {}
    for model_name, path in specifications:
        model = checkpoint_model(path)
        backbone_hashes[model_name] = backbone_digest(model)
        raw, identity, pids, domains = extract_features(model, loader, device)
        if reference_pids is None:
            reference_pids, reference_domains = pids, domains
            train_mask, test_mask = heldout_pid_split(
                domains, pids, 0.7, args.seed
            )
        elif not (
                np.array_equal(reference_pids, pids)
                and np.array_equal(reference_domains, domains)):
            raise RuntimeError('Feature extraction order changed across models')

        rows.append(evaluate_variant(
            model_name + '/raw', raw, raw, domains, pids,
            train_mask, test_mask, args, device
        ))
        if not np.allclose(raw, identity):
            rows.append(evaluate_variant(
                model_name + '/identity', identity, raw, domains, pids,
                train_mask, test_mask, args, device
            ))

        raw_fingerprint = hashlib.sha1(raw[:64].tobytes()).hexdigest()
        if raw_fingerprint not in seen_random_controls:
            random_identity = norm_matched_random_removal(
                raw, args.random_rank, args.random_removal_ratio, args.seed
            )
            rows.append(evaluate_variant(
                model_name + '/random_rank{}_ratio{:.2f}'.format(
                    args.random_rank, args.random_removal_ratio
                ),
                random_identity, raw, domains, pids,
                train_mask, test_mask, args, device
            ))
            seen_random_controls.add(raw_fingerprint)

    metadata['backbone_hashes'] = backbone_hashes
    metadata['all_backbones_identical'] = len(set(
        backbone_hashes.values()
    )) == 1
    write_reports(rows, os.path.abspath(args.output_dir), metadata)
    print(json.dumps({'metadata': metadata, 'results': rows}, indent=2))


if __name__ == '__main__':
    main()

