"""
GRID (Underground ReID) 独立测试脚本
======================================
协议: 使用 .mat 文件中预置的 10 个标准 split
     每个 split: query=125, gallery=900 (125 matched + 775 distractors)

文件名格式: {pid:04d}_...jpeg
  probe/   : 250 files, PID 1-250
  gallery/ : 1025 files (250 matched PID 1-250 + 775 distractors PID 0)

ftrset (1275×D) 的行序:
  奇数行 2k-1 (k=1..250) : gallery matched[k-1]
  偶数行 2k   (k=1..250) : probe[k-1]
  行 501-1275            : gallery distractors

用法:
  python3 scripts/test_grid.py \
      --model_path logs/v2_didn-all-20260414-1857/resnet50_model_90.pth
"""

import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import scipy.io as sio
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
        if num_rel == 0:
            continue
        tmp = matches.cumsum().astype(float) / (np.arange(len(matches)) + 1)
        all_ap.append((tmp * matches).sum() / num_rel)
    return np.array(all_cmc).astype(float).mean(0), np.mean(all_ap)


def build_combined_list(data_dir):
    """
    构建 1275 条目的合并列表，与 ftrset 行号（1-based）一一对应。
    combined[i] = (abs_path, pid)
    """
    probe_dir   = os.path.join(data_dir, 'underground_reid', 'probe')
    gallery_dir = os.path.join(data_dir, 'underground_reid', 'gallery')

    probe_sorted    = sorted(os.listdir(probe_dir))
    gal_matched     = sorted([f for f in os.listdir(gallery_dir) if not f.startswith('0000')])
    gal_distract    = sorted([f for f in os.listdir(gallery_dir) if f.startswith('0000')])

    combined = []
    for k in range(len(probe_sorted)):
        gm = gal_matched[k]
        pb = probe_sorted[k]
        combined.append((os.path.join(gallery_dir, gm), int(gm[:4])))
        combined.append((os.path.join(probe_dir,   pb), int(pb[:4])))
    for f in gal_distract:
        combined.append((os.path.join(gallery_dir, f), int(f[:4])))
    return combined


def run_grid(model, combined, mat_path, batch_size, device, tta):
    mat = sio.loadmat(mat_path)
    n_splits = mat['testIdxAll'].shape[1]

    rank1_list, rank5_list, rank10_list, map_list = [], [], [], []

    for t in range(n_splits):
        split   = mat['testIdxAll'][0, t]
        p_idx   = split['probeImIdx'][0, 0].flatten() - 1   # 0-based
        g_idx   = split['galleryImIdx'][0, 0].flatten() - 1
        p_pids  = split['personIdx'][0, 0].flatten()

        q_paths  = [combined[i][0] for i in p_idx]
        g_paths  = [combined[i][0] for i in g_idx]
        qpids    = p_pids.astype(int)
        gpids    = np.array([combined[i][1] for i in g_idx])

        qf = extract_features(model, q_paths, batch_size, device, tta)
        gf = extract_features(model, g_paths, batch_size, device, tta)

        cmc, mAP = compute_cmc_map(qf, qpids, gf, gpids)
        rank1_list.append(cmc[0] * 100)
        rank5_list.append(cmc[4] * 100)
        rank10_list.append(cmc[9] * 100)
        map_list.append(mAP * 100)

        print(f'  Split {t+1:2d}: query={len(q_paths)} gallery={len(g_paths)}'
              f'  Rank-1={cmc[0]*100:.1f}%  Rank-5={cmc[4]*100:.1f}%'
              f'  Rank-10={cmc[9]*100:.1f}%  mAP={mAP*100:.1f}%')

    return rank1_list, rank5_list, rank10_list, map_list


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path',  required=True)
    p.add_argument('--data_dir',    default='data')
    p.add_argument('--batch_size',  type=int, default=64)
    p.add_argument('--num_classes', type=int, default=16719)
    p.add_argument('--num_domains', type=int, default=4)
    p.add_argument('--device',      default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--tta',         action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    print(f'device: {args.device}  tta: {args.tta}')
    model = build_model(args.model_path, args.num_classes, args.num_domains)
    model.to(args.device).eval()

    combined = build_combined_list(args.data_dir)
    print(f'GRID: combined list = {len(combined)} images')

    mat_path = os.path.join(args.data_dir, 'underground_reid', 'features_and_partitions.mat')
    r1, r5, r10, mp = run_grid(model, combined, mat_path, args.batch_size, args.device, args.tta)

    n = len(r1)
    print()
    print('=' * 60)
    print(f'  {n}-Split Mean ± Std  (model: {os.path.basename(args.model_path)})')
    print('=' * 60)
    print(f'  Rank-1  : {np.mean(r1):.2f}% ± {np.std(r1):.2f}%')
    print(f'  Rank-5  : {np.mean(r5):.2f}% ± {np.std(r5):.2f}%')
    print(f'  Rank-10 : {np.mean(r10):.2f}% ± {np.std(r10):.2f}%')
    print(f'  mAP     : {np.mean(mp):.2f}% ± {np.std(mp):.2f}%')
    print('=' * 60)


if __name__ == '__main__':
    main()
