"""Inference-only causal test for source-only XAI channel rankings.

The checkpoint is frozen.  A constant channel scale is applied after the last
layer4 residual block and before GAP.  Since GAP is linear, extracting the
unmodified GAP feature once and applying the same scale afterwards is exactly
equivalent and makes the random controls much cheaper to evaluate::

    GAP(feature_map * scale) == GAP(feature_map) * scale

No parameter is learned and no target image or label is used to select the
channels.  Market1501 is used only to evaluate the already specified variants.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis_scripts.evaluate_xai_disentanglement import (  # noqa: E402
    domain_effect_metrics,
    geometry_metrics,
    identity_effect_metrics,
    knn_pid_accuracy,
    make_balanced_source_loader,
)
from config import cfg  # noqa: E402
from data.collate_batch import val_collate_fn  # noqa: E402
from data.datasets import ImageDataset, init_dataset  # noqa: E402
from data.transforms import build_transforms  # noqa: E402


DEFAULT_WEIGHT = os.path.join(ROOT, 'resnet50_model_120.pth')
DEFAULT_STATS = os.path.join(
    ROOT,
    'analysis_data',
    'norm_disc_dch_source_only',
    'block_layer4_3_channels.csv',
)
DEFAULT_OUTPUT = os.path.join(
    ROOT, 'analysis_data', 'xai_channel_intervention_dch'
)


def parse_strengths(value):
    strengths = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not strengths:
        raise argparse.ArgumentTypeError('at least one strength is required')
    if any(item < 0.0 or item > 1.0 for item in strengths):
        raise argparse.ArgumentTypeError('strengths must be within [0, 1]')
    return sorted(set(strengths))


def file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_model(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location='cpu')
    if not hasattr(checkpoint, 'backbone') or not hasattr(checkpoint, 'gap'):
        raise TypeError(
            'Expected an Ignite-saved model object with backbone and gap; '
            'got {} from {}'.format(type(checkpoint), path)
        )
    for parameter in checkpoint.parameters():
        parameter.requires_grad_(False)
    checkpoint.eval()
    return checkpoint


def verify_source_only_stats(stats_csv, weight_path):
    stats_csv = os.path.abspath(stats_csv)
    metadata_path = os.path.join(os.path.dirname(stats_csv), 'metadata.json')
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(
            'Missing source-only metadata next to channel CSV: ' + metadata_path
        )
    with open(metadata_path) as handle:
        metadata = json.load(handle)
    if metadata.get('source_only') is not True:
        raise RuntimeError('Refusing non-source-only XAI statistics')
    if metadata.get('target_dataset_used') is True:
        raise RuntimeError('Refusing statistics that used the target dataset')
    metadata_weight = metadata.get('weight_path') or metadata.get('weight')
    if metadata_weight:
        expected = os.path.realpath(os.path.expanduser(str(metadata_weight)))
        actual = os.path.realpath(os.path.expanduser(weight_path))
        if expected != actual:
            raise RuntimeError(
                'XAI/model mismatch: metadata weight is {}, requested weight is {}'.format(
                    expected, actual
                )
            )
    return metadata


def load_channel_rows(path):
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
    required = {
        'ch', 'ratio_DI', 'ratio_ID', 'F_dom', 'F_id', 'gap_std', 'reliable'
    }
    missing = required.difference(rows[0] if rows else {})
    if missing:
        raise ValueError('Channel CSV is missing columns: {}'.format(sorted(missing)))
    parsed = []
    for row in rows:
        parsed.append({
            'ch': int(row['ch']),
            'ratio_DI': float(row['ratio_DI']),
            'ratio_ID': float(row['ratio_ID']),
            'F_dom': float(row['F_dom']),
            'F_id': float(row['F_id']),
            'gap_std': float(row['gap_std']),
            'etaD': float(row.get('etaD', 0.0)),
            'etaI': float(row.get('etaI', 0.0)),
            'loading': float(row.get('loading', 0.0)),
            'reliable': str(row['reliable']).strip().lower() in ('1', 'true', 'yes'),
            'quadrant': row.get('quadrant', ''),
        })
    channels = sorted(row['ch'] for row in parsed)
    if channels != list(range(len(parsed))):
        raise ValueError('Expected contiguous channel IDs 0..C-1')
    return parsed


def select_ranked_channels(rows, top_k):
    reliable = [row for row in rows if row['reliable']]
    if top_k < 1 or top_k > len(reliable):
        raise ValueError('top_k={} outside reliable-channel range'.format(top_k))
    xai = sorted(reliable, key=lambda row: row['ratio_DI'], reverse=True)[:top_k]
    identity = sorted(
        reliable, key=lambda row: row['ratio_ID'], reverse=True
    )[:top_k]
    return [row['ch'] for row in xai], [row['ch'] for row in identity]


def energy_matched_random_channels(rows, reference, top_k, seed,
                                   excluded=(), num_bins=10):
    """Sample reliable controls with a gap_std distribution matched by bins."""
    by_channel = {row['ch']: row for row in rows}
    reliable = [row for row in rows if row['reliable']]
    energies = np.asarray([row['gap_std'] for row in reliable], dtype=np.float64)
    edges = np.quantile(energies, np.linspace(0.0, 1.0, num_bins + 1))
    # Repeated quantile edges are harmless; digitize still assigns one bin.
    def bin_id(value):
        return int(np.clip(np.digitize(value, edges[1:-1]), 0, num_bins - 1))

    forbidden = set(reference) | set(excluded)
    pools = defaultdict(list)
    for row in reliable:
        if row['ch'] not in forbidden:
            pools[bin_id(row['gap_std'])].append(row['ch'])

    required = defaultdict(int)
    for channel in reference:
        required[bin_id(by_channel[channel]['gap_std'])] += 1

    rng = np.random.RandomState(seed)
    selected = []
    for index in range(num_bins):
        pool = list(pools[index])
        rng.shuffle(pool)
        take = min(required[index], len(pool))
        selected.extend(pool[:take])
        pools[index] = pool[take:]

    if len(selected) < top_k:
        fallback = [
            channel for pool in pools.values() for channel in pool
            if channel not in selected
        ]
        rng.shuffle(fallback)
        selected.extend(fallback[:top_k - len(selected)])
    if len(selected) != top_k or len(set(selected)) != top_k:
        raise RuntimeError('Could not construct a unique matched random control')
    return sorted(selected)


def source_energy_matched_random_channels(source_features, rows, reference,
                                          top_k, seed, excluded=(),
                                          trials=500, energy_power=1.3):
    """Random control conditioned on actual source activation energy.

    Sampling is weighted only to make the rare high-energy subsets reachable;
    among ``trials`` independently sampled subsets, the subset whose summed
    source RMS energy is closest to the XAI set is retained.  No target feature
    or label is touched.
    """
    reliable = {row['ch'] for row in rows if row['reliable']}
    forbidden = set(reference) | set(excluded)
    candidates = np.asarray(sorted(reliable - forbidden), dtype=np.int64)
    if len(candidates) < top_k:
        raise RuntimeError('Not enough reliable random-control candidates')
    energy = np.mean(np.square(source_features.astype(np.float64)), axis=0)
    target = float(energy[np.asarray(reference, dtype=np.int64)].sum())
    weights = np.power(energy[candidates] + 1e-12, energy_power)
    weights /= weights.sum()
    rng = np.random.RandomState(seed)
    best_error = float('inf')
    best = None
    for _ in range(trials):
        sampled = rng.choice(
            candidates, size=top_k, replace=False, p=weights
        )
        error = abs(float(energy[sampled].sum()) - target)
        if error < best_error:
            best_error = error
            best = sampled
    if best is None:
        raise RuntimeError('Failed to sample a source-energy-matched control')
    return sorted(int(channel) for channel in best)


def summarize_channels(rows, channels):
    selected = [rows[channel] for channel in channels]
    keys = ['ratio_DI', 'ratio_ID', 'F_dom', 'F_id', 'gap_std', 'etaD', 'etaI']
    return {
        'count': len(selected),
        **{
            key + '_mean': float(np.mean([row[key] for row in selected]))
            for key in keys
        },
    }


def market_loader(configuration, batch_size, workers):
    dataset = init_dataset(
        'market1501', root=configuration.DATASETS.ROOT_DIR, verbose=False
    )
    transform = build_transforms(configuration, is_train=False)
    image_dataset = ImageDataset(dataset.query + dataset.gallery, transform)
    loader = DataLoader(
        image_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=val_collate_fn,
        pin_memory=False,
    )
    return loader, len(dataset.query)


@torch.no_grad()
def extract_market_features(model, loader, device):
    model.to(device)
    model.eval()
    features, pids, camids = [], [], []
    for images, batch_pids, batch_camids in loader:
        images = images.to(device)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            feature_map = model.backbone(images)
            feature = model.gap(feature_map).flatten(1)
        features.append(feature.float().cpu())
        pids.extend(batch_pids)
        camids.extend(batch_camids)
    return (
        torch.cat(features).numpy(),
        np.asarray(pids),
        np.asarray(camids),
    )


def load_or_extract_features(args, configuration, model, device):
    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = os.path.join(args.output_dir, 'feature_cache.npz')
    signature = '{}:{}x{}:pd{}:mp{}'.format(
        file_sha256(args.weight_path),
        configuration.INPUT.SIZE_TEST[0],
        configuration.INPUT.SIZE_TEST[1],
        args.per_domain,
        args.max_per_pid,
    )
    if not args.no_cache and os.path.isfile(cache_path):
        cache = np.load(cache_path, allow_pickle=False)
        if str(cache['signature'].item()) == signature:
            print('Reusing feature cache:', cache_path, flush=True)
            return {key: cache[key] for key in cache.files if key != 'signature'}
        print('Ignoring stale feature cache:', cache_path, flush=True)

    print('Extracting frozen Market layer4.3 GAP features ...', flush=True)
    loader, num_query = market_loader(
        configuration, args.batch_size, args.workers
    )
    market_features, market_pids, market_camids = extract_market_features(
        model, loader, device
    )

    print('Extracting balanced source-only layer4.3 GAP features ...', flush=True)
    source_loader, domain_counts, common_count = make_balanced_source_loader(
        configuration, args.per_domain, args.max_per_pid,
        args.batch_size, args.workers, args.seed_base
    )
    source_features = []
    source_pids = []
    source_domains = []
    model.eval()
    for images, pids, domains in source_loader:
        images = images.to(device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            feature_map = model.backbone(images)
            feature = model.gap(feature_map).flatten(1)
        source_features.append(feature.float().cpu())
        source_pids.append(pids)
        source_domains.append(domains)

    result = {
        'market_features': market_features,
        'market_pids': market_pids,
        'market_camids': market_camids,
        'num_query': np.asarray(num_query, dtype=np.int64),
        'source_features': torch.cat(source_features).numpy(),
        'source_pids': torch.cat(source_pids).numpy(),
        'source_domains': torch.cat(source_domains).numpy(),
        'source_common_count': np.asarray(common_count, dtype=np.int64),
        'source_counts': np.asarray(
            [domain_counts[key] for key in sorted(domain_counts)], dtype=np.int64
        ),
    }
    if not args.no_cache:
        np.savez(cache_path, signature=np.asarray(signature), **result)
        print('Saved feature cache:', cache_path, flush=True)
    return result


def intervene(features, channels, strength):
    if strength == 0.0 or not channels:
        return features
    scale = np.ones(features.shape[1], dtype=features.dtype)
    scale[np.asarray(channels, dtype=np.int64)] = 1.0 - strength
    return features * scale[None, :]


def market_metrics(features, pids, camids, num_query, device,
                   query_chunk=128):
    """Compute exact CMC/mAP with chunked GPU ranking when available.

    The repository's legacy evaluator builds the full distance matrix and uses
    Python loops over every gallery element while computing AP.  That is too
    slow for dozens of causal controls.  Cosine ranking is exactly equivalent
    to Euclidean ranking after the same L2 normalization used by the baseline.
    """
    normalized = features / np.maximum(
        np.linalg.norm(features, axis=1, keepdims=True), 1e-12
    )
    qf = torch.from_numpy(normalized[:num_query]).to(device)
    gf = torch.from_numpy(normalized[num_query:]).to(device)
    q_pids, g_pids = pids[:num_query], pids[num_query:]
    q_camids, g_camids = camids[:num_query], camids[num_query:]
    max_rank = min(50, len(g_pids))
    all_cmc = []
    all_ap = []
    with torch.no_grad():
        for start in range(0, len(qf), query_chunk):
            similarities = qf[start:start + query_chunk].mm(gf.t())
            rankings = torch.argsort(
                similarities, dim=1, descending=True
            ).cpu().numpy()
            for local_index, order in enumerate(rankings):
                query_index = start + local_index
                remove = (
                    (g_pids[order] == q_pids[query_index])
                    & (g_camids[order] == q_camids[query_index])
                )
                matches = (
                    g_pids[order] == q_pids[query_index]
                )[~remove].astype(np.int32)
                num_relevant = int(matches.sum())
                if num_relevant == 0:
                    continue
                cumulative = matches.cumsum()
                cmc = cumulative.copy()
                cmc[cmc > 1] = 1
                all_cmc.append(cmc[:max_rank])
                precision = cumulative / (np.arange(len(matches)) + 1.0)
                all_ap.append(float((precision * matches).sum() / num_relevant))
    if not all_cmc:
        raise RuntimeError('No valid Market query identities found')
    cmc = np.asarray(all_cmc, dtype=np.float64).sum(0) / len(all_cmc)
    mean_ap = float(np.mean(all_ap))
    def rank_at(rank):
        return float(cmc[min(rank - 1, len(cmc) - 1)])
    return {
        'market_mAP': float(mean_ap),
        'market_rank1': rank_at(1),
        'market_rank5': rank_at(5),
        'market_rank10': rank_at(10),
    }


def source_metrics(features, raw, domains, pids, seed, include_knn):
    metrics = {}
    metrics.update(domain_effect_metrics(features, domains))
    metrics.update(identity_effect_metrics(features, domains, pids))
    metrics.update(geometry_metrics(raw, features, 1024, seed))
    if include_knn:
        metrics['knn_pid_accuracy'] = knn_pid_accuracy(
            features, domains, pids
        )
    return metrics


def write_progress(rows, metadata, output_dir):
    report_path = os.path.join(output_dir, 'report.json')
    with open(report_path, 'w') as handle:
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


def aggregate_rows(rows, output_dir):
    numeric_keys = sorted({
        key for row in rows for key, value in row.items()
        if isinstance(value, (int, float)) and key not in ('seed', 'strength')
    })
    groups = defaultdict(list)
    for row in rows:
        groups[(row['group'], row['strength'])].append(row)
    aggregate = []
    for (group, strength), group_rows in sorted(groups.items()):
        item = {
            'group': group,
            'strength': strength,
            'runs': len(group_rows),
        }
        for key in numeric_keys:
            values = [row[key] for row in group_rows if key in row]
            if values:
                item[key + '_mean'] = float(np.mean(values))
                item[key + '_std'] = float(np.std(values))
        aggregate.append(item)
    keys = sorted({key for row in aggregate for key in row})
    with open(os.path.join(output_dir, 'aggregate.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(aggregate)
    return aggregate


def build_variants(rows, xai_channels, id_channels, strengths,
                   random_seeds, seed_base, source_features=None):
    variants = [('baseline', None, 0.0, [], True)]
    nonzero = [value for value in strengths if value > 0.0]
    for strength in nonzero:
        variants.append(('xai', None, strength, xai_channels, True))
        variants.append(('id_counterfactual', None, strength, id_channels, True))
    for offset in range(random_seeds):
        seed = seed_base + offset
        if source_features is None:
            channels = energy_matched_random_channels(
                rows, xai_channels, len(xai_channels), seed
            )
        else:
            channels = source_energy_matched_random_channels(
                source_features, rows, xai_channels, len(xai_channels), seed
            )
        for strength in nonzero:
            # kNN for every random seed is expensive and adds little; compute it
            # for the first seed while retaining identity Trace-F for all seeds.
            variants.append(('random', seed, strength, channels, offset == 0))
    return variants


def main():
    parser = argparse.ArgumentParser(
        description='Frozen DCH XAI-vs-random channel intervention'
    )
    parser.add_argument('--weight-path', default=DEFAULT_WEIGHT)
    parser.add_argument('--stats-csv', default=DEFAULT_STATS)
    parser.add_argument('--config', default='configs/multi_domain_dch.yml')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT)
    parser.add_argument('--top-k', type=int, default=75)
    parser.add_argument('--strengths', type=parse_strengths, default=parse_strengths('0,0.1,0.2,0.3'))
    parser.add_argument('--random-seeds', type=int, default=20)
    parser.add_argument('--seed-base', type=int, default=42)
    parser.add_argument('--per-domain', type=int, default=3000)
    parser.add_argument('--max-per-pid', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-cache', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    args.weight_path = os.path.abspath(args.weight_path)
    args.stats_csv = os.path.abspath(args.stats_csv)
    args.output_dir = os.path.abspath(args.output_dir)
    if args.random_seeds < 1:
        parser.error('--random-seeds must be >= 1')

    cfg.merge_from_file(args.config)
    cfg.freeze()
    stats_metadata = verify_source_only_stats(args.stats_csv, args.weight_path)
    channel_rows = load_channel_rows(args.stats_csv)
    xai_channels, id_channels = select_ranked_channels(
        channel_rows, args.top_k
    )
    variants = build_variants(
        channel_rows, xai_channels, id_channels,
        args.strengths, args.random_seeds, args.seed_base
    )
    metadata = {
        'causal_protocol': 'frozen_inference_only',
        'intervention_location': 'after_layer4.3_residual_before_GAP',
        'post_gap_equivalence_used': True,
        'source_only_prior': True,
        'target_used_for_channel_selection': False,
        'weight_path': args.weight_path,
        'weight_sha256': file_sha256(args.weight_path),
        'stats_csv': args.stats_csv,
        'stats_metadata': stats_metadata,
        'top_k': args.top_k,
        'strengths': args.strengths,
        'random_seeds': args.random_seeds,
        'xai_ranking': 'ratio_DI descending among reliable channels',
        'id_ranking': 'ratio_ID descending among reliable channels',
        'random_control': (
            'reliable channels matched to summed XAI activation energy using '
            'source-only features; target features are never used'
        ),
        'xai_channels': xai_channels,
        'id_channels': id_channels,
        'xai_summary': summarize_channels(channel_rows, xai_channels),
        'id_summary': summarize_channels(channel_rows, id_channels),
        'num_variants': len(variants),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'selected_channels.json'), 'w') as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps({
        'xai_channels': xai_channels,
        'id_channels': id_channels,
        'num_variants': len(variants),
        'output_dir': args.output_dir,
    }, indent=2), flush=True)
    if args.dry_run:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_frozen_model(args.weight_path)
    extracted = load_or_extract_features(args, cfg, model, device)
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    market_raw = extracted['market_features']
    market_pids = extracted['market_pids']
    market_camids = extracted['market_camids']
    num_query = int(extracted['num_query'])
    source_raw = extracted['source_features']
    source_pids = extracted['source_pids']
    source_domains = extracted['source_domains']
    if market_raw.shape[1] != len(channel_rows):
        raise RuntimeError(
            'Feature/stat channel mismatch: {} vs {}'.format(
                market_raw.shape[1], len(channel_rows)
            )
        )

    # Replace the dry-run gap_std controls with stricter controls matched on
    # actual source-only activation energy.  This remains independent of
    # Market features and labels.
    variants = build_variants(
        channel_rows, xai_channels, id_channels,
        args.strengths, args.random_seeds, args.seed_base,
        source_features=source_raw,
    )

    rows = []
    for index, (group, seed, strength, channels, include_knn) in enumerate(variants, 1):
        print(
            '[{}/{}] group={} seed={} strength={:.2f}'.format(
                index, len(variants), group, seed, strength
            ),
            flush=True,
        )
        market_variant = intervene(market_raw, channels, strength)
        source_variant = intervene(source_raw, channels, strength)
        result = {
            'group': group,
            'seed': seed,
            'strength': strength,
            'num_channels': len(channels),
            'channels': channels,
        }
        result.update(market_metrics(
            market_variant, market_pids, market_camids, num_query, device
        ))
        result.update(source_metrics(
            source_variant, source_raw, source_domains, source_pids,
            args.seed_base, include_knn
        ))
        rows.append(result)
        write_progress(rows, metadata, args.output_dir)
        print(
            '  mAP={:.2%} R1={:.2%} etaDproj={:.4f} '
            'tFdom={:.2f} tFid={:.2f} removed={:.4f}'.format(
                result['market_mAP'], result['market_rank1'],
                result['eta_domain_projection'], result['trace_f_domain'],
                result['trace_f_identity'], result['removed_norm_ratio'],
            ),
            flush=True,
        )

    aggregate = aggregate_rows(rows, args.output_dir)
    metadata['source_samples'] = int(len(source_raw))
    metadata['market_samples'] = int(len(market_raw))
    metadata['num_query'] = num_query
    metadata['aggregate'] = aggregate
    write_progress(rows, metadata, args.output_dir)
    print('Completed:', os.path.join(args.output_dir, 'report.json'), flush=True)


if __name__ == '__main__':
    main()
