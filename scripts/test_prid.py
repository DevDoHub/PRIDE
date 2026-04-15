"""
PRID2011 独立测试脚本（10-Trial 协议）
======================================
用法:
  python scripts/test_prid.py \
      --model_path logs/v2_didn-all-20260414-1857/resnet50_model_60.pth \
      --data_dir  data \
      --trials    10

每次 trial 从 200 个重叠行人中随机选 100 人作为 query（cam_a），
gallery 为 cam_b 全部 749 人，统计 CMC Rank-1/5/10 和 mAP，最后报告均值±std。
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import glob
import re
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from modeling.baseline_v2_dch import BaselineV2_DCH


# ── 预处理 ─────────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
transform = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


def load_batch(paths, batch_size=64, device='cpu'):
    """分批加载图片，返回特征 tensor 列表"""
    tensors = [transform(Image.open(p).convert('RGB')) for p in paths]
    feats = []
    model_ref = None   # 由调用方注入
    return tensors


# ── 模型加载 ───────────────────────────────────────────────────────────────
def build_model(model_path, num_classes=16719, num_domains=4):
    ckpt = torch.load(model_path, map_location='cpu')
    if isinstance(ckpt, torch.nn.Module):
        print(f'loaded full model object from {model_path}')
        ckpt.eval()
        return ckpt
    model = BaselineV2_DCH(
        num_classes=num_classes, last_stride=1, model_path='',
        neck='bnneck', neck_feat='after', model_name='resnet50',
        pretrain_choice='', num_domains=num_domains,
        domain_num_classes=None, in_layer4_mode='didn',
    )
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'loaded state_dict  missing={len(missing)}  unexpected={len(unexpected)}')
    model.eval()
    return model


@torch.no_grad()
def extract_features(model, img_paths, batch_size=64, device='cpu', tta=False):
    """提取归一化特征向量，返回 (N, D) numpy
    tta=True: 原图+水平翻转取平均
    """
    feats = []
    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i:i + batch_size]
        imgs = torch.stack([
            transform(Image.open(p).convert('RGB')) for p in batch_paths
        ]).to(device)
        out = model(imgs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = F.normalize(out.float(), dim=1)
        if tta:
            imgs_flip = torch.flip(imgs, dims=[3])  # 水平翻转
            out_flip = model(imgs_flip)
            if isinstance(out_flip, (tuple, list)):
                out_flip = out_flip[0]
            out_flip = F.normalize(out_flip.float(), dim=1)
            out = F.normalize(out + out_flip, dim=1)  # 平均后再归一化
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


# ── CMC / mAP 计算 ─────────────────────────────────────────────────────────
def compute_cmc_map(query_feats, query_pids, gallery_feats, gallery_pids,
                    gallery_camids, max_rank=10):
    """
    纯 numpy 实现，适合 PRID2011 单镜头（每个 query 在 gallery 中恰好一个匹配）。
    """
    num_q = query_feats.shape[0]
    # 余弦相似度（特征已 L2 归一化）
    distmat = -np.dot(query_feats, gallery_feats.T)   # (Q, G)，越小越相似

    all_cmc = []
    all_ap  = []

    for q_idx in range(num_q):
        q_pid = query_pids[q_idx]
        # 按距离排序
        order = np.argsort(distmat[q_idx])
        sorted_pids    = gallery_pids[order]
        sorted_camids  = gallery_camids[order]

        # 计算 matches：pid 相同且 camid 不同（跨摄像头）
        matches = (sorted_pids == q_pid).astype(np.int32)

        # CMC
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])

        # AP
        num_rel = matches.sum()
        if num_rel == 0:
            continue
        tmp_cmc = matches.cumsum().astype(float)
        tmp_cmc = tmp_cmc / (np.arange(len(matches)) + 1)  # precision at k
        ap = (tmp_cmc * matches).sum() / num_rel
        all_ap.append(ap)

    all_cmc  = np.array(all_cmc).astype(float).mean(axis=0)  # (max_rank,)
    mAP      = np.mean(all_ap)
    return all_cmc, mAP


# ── PRID2011 数据加载 ──────────────────────────────────────────────────────
def load_prid_paths(data_dir):
    cam_a_dir = os.path.join(data_dir, 'prid_2011', 'single_shot', 'cam_a')
    cam_b_dir = os.path.join(data_dir, 'prid_2011', 'single_shot', 'cam_b')
    pattern = re.compile(r'person_(\d+)')

    def parse(paths, camid):
        result = []
        for p in sorted(paths):
            m = pattern.search(os.path.basename(p))
            pid = int(m.group(1))
            result.append((p, pid, camid))
        return result

    cam_a = parse(glob.glob(os.path.join(cam_a_dir, '*.png')), camid=0)
    cam_b = parse(glob.glob(os.path.join(cam_b_dir, '*.png')), camid=1)
    return cam_a, cam_b


def get_trial_split(cam_a, cam_b, trial_id=0, seed=0):
    """
    从前 200 个重叠行人里随机选 100 人做 query。
    query   = 这 100 人的 cam_a 图片（100 张）
    gallery = 这 100 人的 cam_b 图片 + cam_b 中 pid>200 的全部图片（549 张）= 649 张
    """
    rng = np.random.RandomState(seed * 100 + trial_id)
    chosen_pids = set(rng.choice(200, 100, replace=False) + 1)  # pid 1-200 中选100

    query   = [(p, pid, cam) for p, pid, cam in cam_a if pid in chosen_pids]
    gallery = [(p, pid, cam) for p, pid, cam in cam_b
               if pid in chosen_pids or pid > 200]
    return query, gallery


# ── main ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path',   required=True)
    p.add_argument('--data_dir',     default='data')
    p.add_argument('--trials',       type=int, default=10)
    p.add_argument('--seed',         type=int, default=42)
    p.add_argument('--batch_size',   type=int, default=64)
    p.add_argument('--num_classes',  type=int, default=16719)
    p.add_argument('--num_domains',  type=int, default=4)
    p.add_argument('--device',       default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--tta',          action='store_true', help='水平翻转 TTA')
    return p.parse_args()


def main():
    args = parse_args()
    print(f'device: {args.device}')

    print('loading model ...')
    model = build_model(args.model_path, args.num_classes, args.num_domains)
    model.to(args.device)
    model.eval()

    print('loading PRID2011 paths ...')
    cam_a, cam_b = load_prid_paths(args.data_dir)
    print(f'  cam_a: {len(cam_a)} persons  cam_b: {len(cam_b)} persons')

    # 10-Trial 评测
    rank1_list, rank5_list, rank10_list, map_list = [], [], [], []

    for t in range(args.trials):
        query, gallery = get_trial_split(cam_a, cam_b, trial_id=t, seed=args.seed)

        query_paths  = [p for p, _, _ in query]
        query_pids   = np.array([pid for _, pid, _ in query])
        query_camids = np.array([cam for _, _, cam in query])

        gallery_paths  = [p for p, _, _ in gallery]
        gallery_pids   = np.array([pid for _, pid, _ in gallery])
        gallery_camids = np.array([cam for _, _, cam in gallery])

        query_feats   = extract_features(model, query_paths,
                                          args.batch_size, args.device, args.tta)
        gallery_feats = extract_features(model, gallery_paths,
                                          args.batch_size, args.device, args.tta)

        cmc, mAP = compute_cmc_map(query_feats, query_pids,
                                    gallery_feats, gallery_pids, gallery_camids)

        rank1_list.append(cmc[0] * 100)
        rank5_list.append(cmc[4] * 100)
        rank10_list.append(cmc[9] * 100)
        map_list.append(mAP * 100)

        print(f'  Trial {t+1:2d}: query={len(query)}  gallery={len(gallery)}  '
              f'Rank-1={cmc[0]*100:.1f}%  Rank-5={cmc[4]*100:.1f}%  '
              f'Rank-10={cmc[9]*100:.1f}%  mAP={mAP*100:.1f}%')

    print()
    print('=' * 60)
    print(f'  {args.trials}-Trial Mean ± Std  (model: {os.path.basename(args.model_path)})')
    print('=' * 60)
    print(f'  Rank-1  : {np.mean(rank1_list):.2f}% ± {np.std(rank1_list):.2f}%')
    print(f'  Rank-5  : {np.mean(rank5_list):.2f}% ± {np.std(rank5_list):.2f}%')
    print(f'  Rank-10 : {np.mean(rank10_list):.2f}% ± {np.std(rank10_list):.2f}%')
    print(f'  mAP     : {np.mean(map_list):.2f}% ± {np.std(map_list):.2f}%')
    print('=' * 60)


if __name__ == '__main__':
    main()
