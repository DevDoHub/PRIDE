# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .baseline import Baseline
from .baseline_v2 import BaselineV2
from .baseline_v2_dch import BaselineV2_DCH
from .baseline_v3 import BaselineV3
from .baseline_meta_didn import BaselineMetaDIDN
from .baseline_vit_didn import BaselineViTDIDN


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
        )
    elif architecture == 'v2_meta_didn':
        gate_hidden = getattr(cfg.MODEL, 'DIDN_GATE_HIDDEN', 128)
        emd_hidden = getattr(cfg.MODEL, 'EMD_HIDDEN', 256)
        model = BaselineMetaDIDN(
            num_classes,
            cfg.MODEL.LAST_STRIDE,
            cfg.MODEL.PRETRAIN_PATH,
            cfg.MODEL.NECK,
            cfg.TEST.NECK_FEAT,
            cfg.MODEL.NAME,
            cfg.MODEL.PRETRAIN_CHOICE,
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            gate_hidden=gate_hidden,
            emd_hidden=emd_hidden,
        )
    elif architecture in ('v2_vit_didn', 'vit_baseline'):
        is_pure_base = (architecture == 'vit_baseline')
        vit_stride = getattr(cfg.MODEL, 'VIT_STRIDE', 16)
        use_mixstyle = False if is_pure_base else getattr(cfg.MODEL, 'USE_MIXSTYLE', True)
        in_layer4_mode = 'none' if is_pure_base else getattr(cfg.MODEL, 'IN_LAYER4_MODE', 'didn')
        use_expert_heads = False if is_pure_base else getattr(cfg.MODEL, 'USE_EXPERT_HEADS', True)
        gate_hidden = getattr(cfg.MODEL, 'DIDN_GATE_HIDDEN', 128)
        model = BaselineViTDIDN(
            num_classes,
            cfg.MODEL.PRETRAIN_PATH,
            neck=cfg.MODEL.NECK,
            neck_feat=cfg.TEST.NECK_FEAT,
            pretrain_choice=cfg.MODEL.PRETRAIN_CHOICE,
            num_domains=num_domains,
            domain_num_classes=domain_num_classes,
            stride_size=vit_stride,
            use_mixstyle=use_mixstyle,
            in_layer4_mode=in_layer4_mode,
            gate_hidden=gate_hidden,
            use_expert_heads=use_expert_heads,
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