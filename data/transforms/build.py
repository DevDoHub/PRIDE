# encoding: utf-8
"""
@author:  liaoxingyu
@contact: liaoxingyu2@jd.com
"""

import torchvision.transforms as T

from .transforms import RandomErasing


def build_transforms(cfg, is_train=True):
    normalize_transform = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    if is_train:
        transform_list = [
            T.Resize(cfg.INPUT.SIZE_TRAIN),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
        ]
        
        # ⭐ META原始: Color Jitter 数据增强 ⭐
        cj_enabled = getattr(cfg.INPUT, 'CJ_ENABLED', False)
        if cj_enabled:
            cj_prob = getattr(cfg.INPUT, 'CJ_PROB', 0.5)
            cj_brightness = getattr(cfg.INPUT, 'CJ_BRIGHTNESS', 0.15)
            cj_contrast = getattr(cfg.INPUT, 'CJ_CONTRAST', 0.1)
            cj_saturation = getattr(cfg.INPUT, 'CJ_SATURATION', 0.0)
            cj_hue = getattr(cfg.INPUT, 'CJ_HUE', 0.0)
            transform_list.append(
                T.RandomApply([
                    T.ColorJitter(
                        brightness=cj_brightness,
                        contrast=cj_contrast,
                        saturation=cj_saturation,
                        hue=cj_hue
                    )
                ], p=cj_prob)
            )
        
        transform_list.extend([
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            normalize_transform,
            RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])
        transform = T.Compose(transform_list)
    else:
        transform = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            normalize_transform
        ])

    return transform
