"""
i-LIDS Pedestrian 独立测试脚本
================================
协议: 从 119 人中随机选 60 人测试 (half split)，
     每人取 1 张 probe + 1 张 gallery，重复 10 次
query=60, gallery=60

用法:
  python3 scripts/test_ilids.py \
      --model_path logs/v2_didn-all-20260414-1857/resnet50_model_110.pth \
      --seed 42
"""

import argparse, os, sys, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from modeling.baseline_v2_dch import BaselineV2_DCH

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
transform = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])


def build_model(model_path, num_classes=16719, num_domains=4):
    ckpt = torch.load(model_path, map_location='cpu')
    if isinstance(ckpt, torch.nn.Module):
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
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def extract_features(model, img_paths, batch_size=64, device='cpu', tta=False):
    feats = []
    for i in range(0, len(img_paths), batch_size):
        batch = img_paths[i:i+batch_size]
        imgs = torch.stack([transform(Image.open(p).convert('RGB')) for p in batch]).to(device)
        out = model(imgs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = F.normalize(out.float(), dim=1)
        if tta:
            out_f = model(torch.flip(imgs, dims=[3]))
            if isinstance(out_f, (tuple, list)):
                out_f = out_f[0]
            out = F.normalize(out + F.normalize(out_f.float(), dim=1), dim=1)
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_cmc_map(qf, qpids, gf, gpids, max_rank=10):
    distmat = -np.dot(qf, gf.T)
    all_cmc, all_ap = [], []
    for q in range(len(qpids)):
        order = np.argsort(distmat[q])
        matches = (gpids[order] == qpids[q]).astype(np.int32)
        cmc = matches.cumsum(); cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        num_rel = matches.sum()
        if num_rel == 0: continue
        tmp = matches.cumsum().astype(float) / (np.arange(len(matches)) + 1)
        all_ap.append((tmp * matches).sum() / num_rel)
    return np.array(all_cmc).astype(float).mean(0), np.mean(all_ap)


def load_ilids(data_dir):
    """解析 iLIDs 文件名，返回 {pid: [paths]}"""
    folder = os.path.join(data_dir, 'i-LIDS_Pedestrian', 'Persons')
    persons = {}
    for p in sorted(glob.glob(os.path.join(folder, '*.jpg'))):
        name = os.path.basename(p)      # e.g. 0001001.jpg
        pid  = int(name[:4])            # 1-119
        persons.setdefault(pid, []).append(p)
    return persons


def run_ilids(model, persons, n_test, seed, trials, batch_size, device, tta):
    all_pids = sorted(persons.keys())
    n_total  = len(all_pids)

    rank1_list, rank5_list, rank10_list, map_list = [], [], [], []

    for t in range(trials):
        rng = np.random.RandomState(seed * 100 + t)
        test_pids = rng.choice(n_total, n_test, replace=False)
        test_pids = [all_pids[i] for i in sorted(test_pids)]

        q_paths, g_paths, qpids_list, gpids_list = [], [], [], []
        for pid in test_pids:
            imgs = persons[pid].copy()
            rng.shuffle(imgs)
            q_paths.append(imgs[0]); qpids_list.append(pid)
            g_paths.append(imgs[1]); gpids_list.append(pid)

        qf = extract_features(model, q_paths, batch_size, device, tta)
        gf = extract_features(model, g_paths, batch_size, device, tta)
        qpids = np.array(qpids_list)
        gpids = np.array(gpids_list)

        cmc, mAP = compute_cmc_map(qf, qpids, gf, gpids)
        rank1_list.append(cmc[0]*100)
        rank5_list.append(cmc[4]*100)
        rank10_list.append(cmc[9]*100)
        map_list.append(mAP*100)

        print(f'  Trial {t+1:2d}: query={len(q_paths)} gallery={len(g_paths)}'
              f'  Rank-1={cmc[0]*100:.1f}%  Rank-5={cmc[4]*100:.1f}%'
              f'  Rank-10={cmc[9]*100:.1f}%  mAP={mAP*100:.1f}%')

    return rank1_list, rank5_list, rank10_list, map_list


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--data_dir',   default='data')
    p.add_argument('--n_test',     type=int, default=60)
    p.add_argument('--trials',     type=int, default=10)
    p.add_argument('--seed',       type=int, default=0)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_classes',type=int, default=16719)
    p.add_argument('--num_domains',type=int, default=4)
    p.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--tta',        action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    print(f'device: {args.device}  tta: {args.tta}')
    model = build_model(args.model_path, args.num_classes, args.num_domains)
    model.to(args.device).eval()

    persons = load_ilids(args.data_dir)
    print(f'i-LIDS: {len(persons)} persons, {sum(len(v) for v in persons.values())} images')

    r1, r5, r10, mp = run_ilids(model, persons, args.n_test,
                                  args.seed, args.trials,
                                  args.batch_size, args.device, args.tta)

    n = len(r1)
    print()
    print('=' * 60)
    print(f'  {n}-Trial Mean ± Std  (model: {os.path.basename(args.model_path)})')
    print('=' * 60)
    print(f'  Rank-1  : {np.mean(r1):.2f}% ± {np.std(r1):.2f}%')
    print(f'  Rank-5  : {np.mean(r5):.2f}% ± {np.std(r5):.2f}%')
    print(f'  Rank-10 : {np.mean(r10):.2f}% ± {np.std(r10):.2f}%')
    print(f'  mAP     : {np.mean(mp):.2f}% ± {np.std(mp):.2f}%')
    print('=' * 60)


if __name__ == '__main__':
    main()
