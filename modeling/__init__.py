# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline
from .baseline_v2 import BaselineV2
from .baseline_v2_dch import BaselineV2_DCH
from .baseline_v3 import BaselineV3


def build_model(cfg, num_classes, num_domains=2, domain_num_classes=None):
    architecture = getattr(cfg.MODEL, 'ARCHITECTURE', 'v1')

    if architecture == 'v2':
        adapter_dim = getattr(cfg.MODEL, 'ADAPTER_DIM', 512)
        model = BaselineV2(
            num_classes,
            cfg.MODEL.LAST_STRIDE,
            cfg.MODEL.PRETRAIN_PATH,
            cfg.MODEL.NECK,
            cfg.TEST.NECK_FEAT,
            cfg.MODEL.NAME,
            cfg.MODEL.PRETRAIN_CHOICE,
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            adapter_hidden_dim=adapter_dim,
        )
    elif architecture in ('v2_dch', 'v2_dch_plus', 'v2_didn'):
        use_in_layer4 = getattr(cfg.MODEL, 'USE_IN_LAYER4', False)
        in_layer4_mode = getattr(cfg.MODEL, 'IN_LAYER4_MODE', 'none')
        gate_hidden = getattr(cfg.MODEL, 'DIDN_GATE_HIDDEN', 128)
        eta2_stats_dir = getattr(cfg.MODEL, 'ETA2_STATS_DIR', None) or None
        eta_gate_enabled = getattr(cfg.MODEL, 'ETA_GATE_ENABLED', True)
        model = BaselineV2_DCH(
            num_classes,
            cfg.MODEL.LAST_STRIDE,
            cfg.MODEL.PRETRAIN_PATH,
            cfg.MODEL.NECK,
            cfg.TEST.NECK_FEAT,
            cfg.MODEL.NAME,
            cfg.MODEL.PRETRAIN_CHOICE,
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            use_in_layer4=use_in_layer4,
            in_layer4_mode=in_layer4_mode,
            gate_hidden=gate_hidden,
            eta2_stats_dir=eta2_stats_dir,
            eta_gate_enabled=eta_gate_enabled,
        )
    elif architecture == 'v3':
        model = BaselineV3(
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
