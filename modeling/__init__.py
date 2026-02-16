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
    return model
