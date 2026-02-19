# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline


def build_model(cfg, num_classes, num_domains=2, domain_num_classes=None):
    # if cfg.MODEL.NAME == 'resnet50':
    #     model = Baseline(num_classes, cfg.MODEL.LAST_STRIDE, cfg.MODEL.PRETRAIN_PATH, cfg.MODEL.NECK, cfg.TEST.NECK_FEAT)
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
        adapter_enabled=cfg.MODEL.ADAPTER_ENABLED,
        adapter_rank=cfg.MODEL.ADAPTER_RANK,
        adapter_layers=cfg.MODEL.ADAPTER_LAYERS,
    )
    return model
