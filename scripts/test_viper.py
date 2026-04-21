"""
VIPeR 独立测试脚本
==================
协议: 5 次随机 train/test split (各 316 人) + swap (cam_a↔cam_b) = 10 次评测，取均值±std
query=316, gallery=316

用法:
  python3 scripts/test_viper.py \
      --model_path logs/v2_didn-all-20260414-1857/resnet50_model_110.pth \
      --seed 0
"""

import argparse, os, sys, re, glob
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


def compute_cmc_map(qf, qpids, gf, gpids, gcamids, max_rank=10):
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


def load_viper(data_dir):
    """返回 cam_a, cam_b: list of (path, pid, camid)"""
    pattern = re.compile(r'(\d+)_')
    def parse(folder, camid):
        result = []
        for p in sorted(glob.glob(os.path.join(folder, '*.bmp'))):
            m = pattern.match(os.path.basename(p))
            result.append((p, int(m.group(1)), camid))
        return result
    cam_a = parse(os.path.join(data_dir, 'VIPeR', 'cam_a'), camid=0)
    cam_b = parse(os.path.join(data_dir, 'VIPeR', 'cam_b'), camid=1)
    return cam_a, cam_b


def run_viper(model, cam_a, cam_b, seed, trials, batch_size, device, tta):
    unique_pids = np.array(sorted(set(pid for _, pid, _ in cam_a)))
    n = len(unique_pids)   # 632
    half = n // 2          # 316

    rank1_list, rank5_list, rank10_list, map_list = [], [], [], []

    for t in range(trials):
        rng = np.random.RandomState(seed * 1000 + t)
        idx = rng.choice(n, half, replace=False)
        test_pids = set(unique_pids[idx].tolist())

        for swap in [False, True]:
            src_cam, tgt_cam = (cam_a, cam_b) if not swap else (cam_b, cam_a)
            q = [(p, pid, cam) for p, pid, cam in src_cam if pid in test_pids]
            g = [(p, pid, cam) for p, pid, cam in tgt_cam if pid in test_pids]

            qf = extract_features(model, [p for p,_,_ in q], batch_size, device, tta)
            gf = extract_features(model, [p for p,_,_ in g], batch_size, device, tta)
            qpids = np.array([pid for _,pid,_ in q])
            gpids = np.array([pid for _,pid,_ in g])
            gcams = np.array([c for _,_,c in g])

            cmc, mAP = compute_cmc_map(qf, qpids, gf, gpids, gcams)
            rank1_list.append(cmc[0]*100)
            rank5_list.append(cmc[4]*100)
            rank10_list.append(cmc[9]*100)
            map_list.append(mAP*100)

            lbl = 'swap' if swap else 'fwd '
            print(f'  Trial {t+1:2d} {lbl}: query={len(q)} gallery={len(g)}'
                  f'  Rank-1={cmc[0]*100:.1f}%  Rank-5={cmc[4]*100:.1f}%'
                  f'  Rank-10={cmc[9]*100:.1f}%  mAP={mAP*100:.1f}%')

    return rank1_list, rank5_list, rank10_list, map_list


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--data_dir',   default='data')
    p.add_argument('--trials',     type=int, default=5)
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

    cam_a, cam_b = load_viper(args.data_dir)
    print(f'VIPeR: cam_a={len(cam_a)}  cam_b={len(cam_b)}')

    r1, r5, r10, mp = run_viper(model, cam_a, cam_b,
                                 args.seed, args.trials,
                                 args.batch_size, args.device, args.tta)

    n = len(r1)
    print()
    print('=' * 60)
    print(f'  {n}-Eval Mean ± Std  (model: {os.path.basename(args.model_path)})')
    print('=' * 60)
    print(f'  Rank-1  : {np.mean(r1):.2f}% ± {np.std(r1):.2f}%')
    print(f'  Rank-5  : {np.mean(r5):.2f}% ± {np.std(r5):.2f}%')
    print(f'  Rank-10 : {np.mean(r10):.2f}% ± {np.std(r10):.2f}%')
    print(f'  mAP     : {np.mean(mp):.2f}% ± {np.std(mp):.2f}%')
    print('=' * 60)


if __name__ == '__main__':
    main()
