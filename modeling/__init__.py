# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline


def build_model(cfg, num_classes, num_domains=2, domain_num_classes=None):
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
        cgea_hidden_dim=cfg.SOLVER.CGEA_HIDDEN_DIM,
        cgea_warmup_iters=cfg.SOLVER.CGEA_WARMUP_ITERS,
        cgea_k3_prob=cfg.SOLVER.CGEA_K3_PROB,
        cdves_enabled=cfg.SOLVER.CDVES_ENABLED,
    )
    return model
