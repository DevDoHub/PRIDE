import numpy as np
import torch

from analysis_scripts.evaluate_xai_channel_intervention import (
    energy_matched_random_channels,
    intervene,
    market_metrics,
    select_ranked_channels,
    source_energy_matched_random_channels,
)
from data.datasets.eval_reid import eval_func
from analysis_scripts.evaluate_xai_channel_robustness import rank_channels


def _rows(count=40):
    rows = []
    for channel in range(count):
        rows.append({
            'ch': channel,
            'ratio_DI': float(channel + 1),
            'ratio_ID': float(count - channel),
            'F_dom': float(channel + 2),
            'F_id': float(count - channel + 1),
            'gap_std': float(channel + 1) / count,
            'etaD': 0.2,
            'etaI': 0.2,
            'loading': 0.1,
            'reliable': True,
            'quadrant': 'Mixed',
        })
    return rows


def test_ranked_channel_selection_uses_opposite_ratios():
    xai, identity = select_ranked_channels(_rows(), top_k=4)
    assert xai == [39, 38, 37, 36]
    assert identity == [0, 1, 2, 3]


def test_post_gap_scale_equals_pre_gap_scale():
    rng = np.random.RandomState(7)
    feature_map = torch.from_numpy(rng.randn(3, 8, 4, 2).astype(np.float32))
    channels = [1, 5, 7]
    strength = 0.3

    scale = torch.ones(8)
    scale[channels] = 1.0 - strength
    pre_gap = (feature_map * scale[None, :, None, None]).mean((2, 3)).numpy()
    post_gap = intervene(feature_map.mean((2, 3)).numpy(), channels, strength)

    np.testing.assert_allclose(pre_gap, post_gap, rtol=1e-6, atol=1e-6)


def test_energy_matched_random_control_is_deterministic_and_excluded():
    rows = _rows(100)
    reference = list(range(90, 100))
    excluded = list(range(0, 10))
    first = energy_matched_random_channels(
        rows, reference, top_k=10, seed=42, excluded=excluded
    )
    second = energy_matched_random_channels(
        rows, reference, top_k=10, seed=42, excluded=excluded
    )
    assert first == second
    assert len(first) == len(set(first)) == 10
    assert not set(first).intersection(reference)
    assert not set(first).intersection(excluded)


def test_fast_market_metrics_matches_legacy_evaluator():
    rng = np.random.RandomState(11)
    features = rng.randn(12, 16).astype(np.float32)
    pids = np.asarray([1, 2, 3, 4, 1, 2, 3, 4, 7, 8, 9, 10])
    camids = np.asarray([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
    normalized = features / np.linalg.norm(features, axis=1, keepdims=True)
    qf, gf = normalized[:4], normalized[4:]
    distance = (
        (qf ** 2).sum(1, keepdims=True)
        + (gf ** 2).sum(1)[None, :]
        - 2.0 * qf.dot(gf.T)
    )
    legacy_cmc, legacy_map = eval_func(
        distance, pids[:4], pids[4:], camids[:4], camids[4:], max_rank=8
    )
    fast = market_metrics(
        features, pids, camids, num_query=4,
        device=torch.device('cpu'), query_chunk=2
    )
    np.testing.assert_allclose(fast['market_mAP'], legacy_map, atol=1e-12)
    np.testing.assert_allclose(fast['market_rank1'], legacy_cmc[0], atol=1e-12)
    np.testing.assert_allclose(fast['market_rank5'], legacy_cmc[4], atol=1e-12)


def test_source_energy_matched_random_control_matches_total_energy():
    rng = np.random.RandomState(19)
    source = rng.randn(200, 100).astype(np.float32)
    source *= np.linspace(0.2, 2.0, 100)[None, :]
    rows = _rows(100)
    reference = list(range(85, 95))
    selected = source_energy_matched_random_channels(
        source, rows, reference, top_k=10, seed=42, trials=1000
    )
    energy = np.mean(source ** 2, axis=0)
    ratio = energy[selected].sum() / energy[reference].sum()
    assert abs(ratio - 1.0) < 0.02
    assert not set(selected).intersection(reference)


def test_robustness_ranking_methods_are_explicit():
    rows = _rows(20)
    assert rank_channels(rows, 3, 'ratio_DI') == [19, 18, 17]
    assert rank_channels(rows, 3, 'F_domain') == [19, 18, 17]
    assert rank_channels(rows, 3, 'etaD') == [0, 1, 2]
    assert rank_channels(rows, 3, 'loading') == [0, 1, 2]
