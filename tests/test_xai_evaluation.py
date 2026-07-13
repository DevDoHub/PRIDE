import numpy as np
import torch

from analysis_scripts.evaluate_xai_disentanglement import (
    domain_effect_metrics,
    heldout_pid_split,
    identity_effect_metrics,
    norm_matched_random_removal,
    train_fresh_probe,
)


def synthetic_features():
    rng = np.random.RandomState(50)
    features = []
    domains = []
    pids = []
    for domain in range(3):
        for local_pid in range(12):
            identity = rng.randn(16).astype(np.float32) * 0.2
            for _ in range(3):
                feature = identity + 0.03 * rng.randn(16).astype(np.float32)
                feature[domain] += 2.0
                features.append(feature)
                domains.append(domain)
                pids.append(domain * 100 + local_pid)
    return (
        np.stack(features), np.asarray(domains), np.asarray(pids)
    )


def test_source_metrics_detect_domain_and_identity_structure():
    features, domains, pids = synthetic_features()
    domain_metrics = domain_effect_metrics(features, domains)
    identity_metrics = identity_effect_metrics(features, domains, pids)
    assert domain_metrics['eta_domain_projection'] > 0.8
    assert identity_metrics['eta_identity_trace'] > 0.8


def test_heldout_split_has_disjoint_pids_per_domain():
    _, domains, pids = synthetic_features()
    train_mask, test_mask = heldout_pid_split(domains, pids, 0.7, 42)
    for domain in range(3):
        train_pids = set(pids[train_mask & (domains == domain)].tolist())
        test_pids = set(pids[test_mask & (domains == domain)].tolist())
        assert train_pids
        assert test_pids
        assert train_pids.isdisjoint(test_pids)


def test_random_control_and_fresh_probe_are_operational():
    features, domains, pids = synthetic_features()
    random_variant = norm_matched_random_removal(
        features, rank=4, removal_ratio=0.2, seed=42
    )
    assert random_variant.shape == features.shape
    train_mask, test_mask = heldout_pid_split(domains, pids, 0.7, 42)
    result = train_fresh_probe(
        features, domains, train_mask, test_mask,
        nonlinear=False, epochs=500, device=torch.device('cpu'), seed=42
    )
    assert result['test_accuracy'] > 0.8
