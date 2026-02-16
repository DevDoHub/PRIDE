# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline
from .cdn_baseline import CDNBaseline


def build_model(cfg, num_classes, num_domains=2, domain_num_classes=None):
    if getattr(cfg, 'CDN', None) is not None and cfg.CDN.ENABLED:
        model = CDNBaseline(
            num_classes,
            cfg.MODEL.LAST_STRIDE,
            cfg.MODEL.PRETRAIN_PATH,
            cfg.MODEL.NECK,
            cfg.TEST.NECK_FEAT,
            cfg.MODEL.NAME,
            cfg.MODEL.PRETRAIN_CHOICE,
            num_domains=num_domains,
            domain_dim=cfg.CDN.DOMAIN_DIM,
            hidden_dim=cfg.CDN.HIDDEN_DIM,
            domain_num_classes=domain_num_classes,
            style_dim=getattr(cfg.CDN, 'STYLE_DIM', 64),
        )
        return model

    model = Baseline(
        num_classes,
        cfg.MODEL.LAST_STRIDE,
        cfg.MODEL.PRETRAIN_PATH,
        cfg.MODEL.NECK,
        cfg.TEST.NECK_FEAT,
        cfg.MODEL.NAME,
        cfg.MODEL.PRETRAIN_CHOICE,
        num_domains=num_domains,
        domain_num_classes=domain_num_classes,
    )
    
    # Hook up Residual Aggregation config
    model.residual_enabled = getattr(cfg.MODEL, 'RESIDUAL_ENABLED', False)
    if model.residual_enabled:
        hidden_dim = getattr(cfg.MODEL, 'RESIDUAL_HIDDEN_DIM', 256)
        model.residual_aggregator = model.residual_aggregator.__class__(
            num_emd_features=53 * 3,
            feat_dim=2048,
            hidden_dim=hidden_dim,
        )
    
    # Hook up Cross-Expert Alignment config
    model.align_enabled = getattr(cfg.MODEL, 'ALIGN_ENABLED', False)
    model.align_weight = getattr(cfg.MODEL, 'ALIGN_WEIGHT', 0.1)
    model.align_tau = getattr(cfg.MODEL, 'ALIGN_TAU', 0.1)
    
    return model
