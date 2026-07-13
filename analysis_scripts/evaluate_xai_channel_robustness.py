"""Robustness study for the frozen layer4.3 channel intervention.

This consumes the feature cache produced by
``evaluate_xai_channel_intervention.py``.  It does not train or run the
backbone again.  The study varies the channel budget and the source-only
ranking rule, then compares every budget with source-energy-matched random
sets at the predeclared strongest intervention (0.3).
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis_scripts.evaluate_xai_channel_intervention import (  # noqa: E402
    DEFAULT_STATS,
    intervene,
    load_channel_rows,
    market_metrics,
    parse_strengths,
    source_energy_matched_random_channels,
    source_metrics,
    verify_source_only_stats,
)


DEFAULT_PARENT = os.path.join(
    ROOT, 'analysis_data', 'xai_channel_intervention_dch'
)
DEFAULT_CACHE = os.path.join(DEFAULT_PARENT, 'feature_cache.npz')
DEFAULT_OUTPUT = os.path.join(
    ROOT, 'analysis_data', 'xai_channel_intervention_robustness'
)
DEFAULT_WEIGHT = os.path.join(ROOT, 'resnet50_model_120.pth')


def parse_ints(value):
    values = sorted(set(
        int(item.strip()) for item in value.split(',') if item.strip()
    ))
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError('positive comma-separated integers required')
    return values


def rank_channels(rows, top_k, method):
    reliable = [row for row in rows if row['reliable']]
    if top_k > len(reliable):
        raise ValueError('top_k exceeds reliable channels')
    if method == 'ratio_DI':
        ranked = sorted(reliable, key=lambda row: row['ratio_DI'], reverse=True)
    elif method == 'F_domain':
        ranked = sorted(reliable, key=lambda row: row['F_dom'], reverse=True)
    elif method == 'etaD':
        ranked = sorted(reliable, key=lambda row: row['etaD'], reverse=True)
    elif method == 'loading':
        ranked = sorted(reliable, key=lambda row: row['loading'], reverse=True)
    elif method == 'dual_filter':
        median = float(np.median([row['ratio_DI'] for row in reliable]))
        passed = [row for row in reliable if row['ratio_DI'] >= median]
        failed = [row for row in reliable if row['ratio_DI'] < median]
        ranked = (
            sorted(passed, key=lambda row: row['F_dom'], reverse=True)
            + sorted(failed, key=lambda row: row['F_dom'], reverse=True)
        )
    else:
        raise ValueError('Unknown ranking method: ' + method)
    return [row['ch'] for row in ranked[:top_k]]


def load_cache(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            '{}; run evaluate_xai_channel_intervention.py first'.format(path)
        )
    cache = np.load(path, allow_pickle=False)
    required = {
        'market_features', 'market_pids', 'market_camids', 'num_query',
        'source_features', 'source_pids', 'source_domains',
    }
    missing = required.difference(cache.files)
    if missing:
        raise ValueError('Feature cache missing keys: {}'.format(sorted(missing)))
    return {key: cache[key] for key in required}


def write_rows(rows, metadata, output_dir):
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


def aggregate_random(rows, output_dir):
    groups = defaultdict(list)
    for row in rows:
        if row['family'] == 'random':
            groups[(row['top_k'], row['strength'])].append(row)
    keys = [
        'market_mAP', 'market_rank1', 'eta_domain_projection',
        'trace_f_domain', 'trace_f_identity', 'removed_norm_ratio',
    ]
    aggregated = []
    for (top_k, strength), group in sorted(groups.items()):
        item = {'top_k': top_k, 'strength': strength, 'runs': len(group)}
        for key in keys:
            values = np.asarray([row[key] for row in group])
            item[key + '_mean'] = float(values.mean())
            item[key + '_std'] = float(values.std(ddof=1))
            item[key + '_min'] = float(values.min())
            item[key + '_max'] = float(values.max())
        aggregated.append(item)
    fieldnames = sorted({key for row in aggregated for key in row})
    with open(os.path.join(output_dir, 'random_aggregate.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregated)
    return aggregated


def unique_deterministic_variants(rows, top_ks, methods, strengths,
                                  ranking_k):
    variants = {}
    for top_k in top_ks:
        channels = rank_channels(rows, top_k, 'ratio_DI')
        for strength in strengths:
            if strength > 0:
                key = (tuple(channels), strength)
                variants[key] = ('top_k', 'ratio_DI', top_k, strength, channels)
    for method in methods:
        channels = rank_channels(rows, ranking_k, method)
        for strength in strengths:
            if strength > 0:
                key = (tuple(channels), strength)
                variants.setdefault(
                    key, ('ranking', method, ranking_k, strength, channels)
                )
    return list(variants.values())


def evaluate_one(raw_market, raw_source, market_pids, market_camids,
                 num_query, source_domains, source_pids, channels,
                 strength, device, include_knn=False):
    market_variant = intervene(raw_market, channels, strength)
    source_variant = intervene(raw_source, channels, strength)
    result = market_metrics(
        market_variant, market_pids, market_camids, num_query, device
    )
    result.update(source_metrics(
        source_variant, raw_source, source_domains, source_pids,
        seed=42, include_knn=include_knn,
    ))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight-path', default=DEFAULT_WEIGHT)
    parser.add_argument('--stats-csv', default=DEFAULT_STATS)
    parser.add_argument('--feature-cache', default=DEFAULT_CACHE)
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT)
    parser.add_argument('--top-k-values', type=parse_ints, default=parse_ints('25,50,75,100,150'))
    parser.add_argument('--strengths', type=parse_strengths, default=parse_strengths('0.1,0.2,0.3'))
    parser.add_argument('--ranking-k', type=int, default=75)
    parser.add_argument(
        '--ranking-methods',
        default='ratio_DI,F_domain,etaD,loading,dual_filter',
    )
    parser.add_argument('--random-seeds', type=int, default=20)
    parser.add_argument('--random-strength', type=float, default=0.3)
    parser.add_argument('--seed-base', type=int, default=42)
    args = parser.parse_args()
    args.weight_path = os.path.abspath(args.weight_path)
    args.stats_csv = os.path.abspath(args.stats_csv)
    args.feature_cache = os.path.abspath(args.feature_cache)
    args.output_dir = os.path.abspath(args.output_dir)
    methods = [item.strip() for item in args.ranking_methods.split(',') if item.strip()]
    if args.random_seeds < 2:
        parser.error('--random-seeds must be >= 2 for a standard deviation')
    if not 0.0 < args.random_strength <= 1.0:
        parser.error('--random-strength must be in (0, 1]')

    stats_metadata = verify_source_only_stats(args.stats_csv, args.weight_path)
    channel_rows = load_channel_rows(args.stats_csv)
    cache = load_cache(args.feature_cache)
    raw_market = cache['market_features']
    raw_source = cache['source_features']
    if raw_market.shape[1] != len(channel_rows):
        raise RuntimeError('Feature/stat channel mismatch')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    deterministic = unique_deterministic_variants(
        channel_rows, args.top_k_values, methods,
        args.strengths, args.ranking_k,
    )
    random_variants = []
    for top_k in args.top_k_values:
        reference = rank_channels(channel_rows, top_k, 'ratio_DI')
        for offset in range(args.random_seeds):
            seed = args.seed_base + offset
            channels = source_energy_matched_random_channels(
                raw_source, channel_rows, reference, top_k, seed
            )
            random_variants.append((
                'random', 'energy_matched', top_k,
                args.random_strength, channels, seed,
            ))

    metadata = {
        'protocol': 'frozen_cached_features_no_training',
        'weight_path': args.weight_path,
        'stats_csv': args.stats_csv,
        'stats_metadata': stats_metadata,
        'feature_cache': args.feature_cache,
        'top_k_values': args.top_k_values,
        'strengths': args.strengths,
        'ranking_k': args.ranking_k,
        'ranking_methods': methods,
        'random_seeds': args.random_seeds,
        'random_strength': args.random_strength,
        'random_matching': 'actual source-only summed activation energy',
        'target_used_for_ranking_or_matching': False,
        'deterministic_variants': len(deterministic),
        'random_variants': len(random_variants),
    }
    rows = []
    baseline = {
        'family': 'baseline', 'method': 'none', 'top_k': 0,
        'strength': 0.0, 'seed': None, 'channels': [],
    }
    baseline.update(evaluate_one(
        raw_market, raw_source,
        cache['market_pids'], cache['market_camids'], int(cache['num_query']),
        cache['source_domains'], cache['source_pids'], [], 0.0, device,
        include_knn=True,
    ))
    rows.append(baseline)
    write_rows(rows, metadata, args.output_dir)

    all_variants = [
        (family, method, top_k, strength, channels, None)
        for family, method, top_k, strength, channels in deterministic
    ] + random_variants
    for index, (family, method, top_k, strength, channels, seed) in enumerate(
        all_variants, 1
    ):
        print(
            '[{}/{}] {} method={} K={} strength={} seed={}'.format(
                index, len(all_variants), family, method,
                top_k, strength, seed,
            ), flush=True
        )
        result = {
            'family': family,
            'method': method,
            'top_k': top_k,
            'strength': strength,
            'seed': seed,
            'channels': channels,
        }
        result.update(evaluate_one(
            raw_market, raw_source,
            cache['market_pids'], cache['market_camids'], int(cache['num_query']),
            cache['source_domains'], cache['source_pids'],
            channels, strength, device,
        ))
        rows.append(result)
        write_rows(rows, metadata, args.output_dir)
        print(
            '  mAP={:.2%} R1={:.2%} tFdom={:.2f} tFid={:.2f} removed={:.4f}'.format(
                result['market_mAP'], result['market_rank1'],
                result['trace_f_domain'], result['trace_f_identity'],
                result['removed_norm_ratio'],
            ), flush=True
        )

    metadata['random_aggregate'] = aggregate_random(rows, args.output_dir)
    write_rows(rows, metadata, args.output_dir)
    print('Completed:', os.path.join(args.output_dir, 'report.json'))


if __name__ == '__main__':
    main()
