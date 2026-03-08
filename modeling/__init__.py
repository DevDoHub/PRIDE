# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline


def build_model(cfg, num_classes, num_domains=2, domain_num_classes=None):
    if cfg.MODEL.NAME.startswith('vit'):
        from .baseline_vit import BaselineViT
        model = BaselineViT(
            num_classes,
            cfg.MODEL.PRETRAIN_PATH,
            cfg.MODEL.NECK,
            cfg.TEST.NECK_FEAT,
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
        )
    else:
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
