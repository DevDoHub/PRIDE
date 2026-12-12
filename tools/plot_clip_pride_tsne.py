#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from data.datasets.market1501 import Market1501
from data.datasets.cuhk03 import CUHK03
from data.datasets.msmt17 import MSMT17
from data.datasets.cuhksysu import CUHKSYSU
from modeling.clip_pride import CLIPPRIDEModel


class PathDataset(Dataset):
    def __init__(self, paths, doms, tf):
        self.paths = paths
        self.doms = doms
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tf(img), self.doms[idx]


def collect_5000_per_domain(root="./data", n_per_dom=5000, seed=42):
    rng = random.Random(seed)
    m = Market1501(root=root)
    c3 = CUHK03(root=root)
    cs = CUHKSYSU(root=root)
    ms = MSMT17(root=root)

    pools = {
        "Market-1501": [x[0] for x in (m.train + m.query + [g for g in m.gallery if g[1] >= 0])],
        "CUHK03":      [x[0] for x in (c3.train + c3.query + c3.gallery)],
        "CUHK-SYSU":   [x[0] for x in cs.train],
        "MSMT17":      [x[0] for x in (ms.train + ms.query + ms.gallery)],
    }

    all_paths, all_doms = [], []
    dom_names = ["Market-1501", "CUHK03", "CUHK-SYSU", "MSMT17"]
    for d_idx, name in enumerate(dom_names):
        pool = sorted(list(set(pools[name])))
        chosen = rng.sample(pool, min(n_per_dom, len(pool)))
        print(f"[Sampled] {name:12s}: {len(chosen)} / {len(pool)} images")
        all_paths.extend(chosen)
        all_doms.extend([d_idx] * len(chosen))
    return all_paths, np.array(all_doms, dtype=np.int64), dom_names


@torch.no_grad()
def extract_features(ckpt_path, use_didn, loader):
    sd = torch.load(ckpt_path, map_location="cpu")
    num_cls = sd["classifier.weight"].shape[0]
    model = CLIPPRIDEModel(
        num_classes=num_cls,
        pretrain_path="/root/.cache/clip/openai_clip_vit_b16.bin",
        use_didn=use_didn,
        didn_mode="didn_ln",
        use_mixstyle=False,
        neck_feat="after",
    ).cuda().eval()
    model.load_state_dict(sd, strict=True)

    feats = []
    for imgs, _ in loader:
        f = F.normalize(model(imgs.cuda(non_blocking=True)).float(), p=2, dim=1)
        feats.append(f.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def compute_hull_ratios(coords_2d, doms, dom_names):
    inlier_masks = {}
    all_inliers = []
    for d_idx, name in enumerate(dom_names):
        pts = coords_2d[doms == d_idx]
        nbrs = NearestNeighbors(n_neighbors=11, metric="euclidean").fit(pts)
        dists, _ = nbrs.kneighbors(pts)
        mean_knn = dists[:, 1:].mean(axis=1)  # exclude self (col 0)
        thr = np.percentile(mean_knn, 95.0)
        keep = mean_knn <= thr
        inlier_masks[d_idx] = keep
        all_inliers.append(pts[keep])

    global_pts = np.concatenate(all_inliers, axis=0)
    global_area = ConvexHull(global_pts).volume  # in 2D, .volume == polygon area

    ratios = {}
    for d_idx, name in enumerate(dom_names):
        pts_in = coords_2d[doms == d_idx][inlier_masks[d_idx]]
        area_d = ConvexHull(pts_in).volume
        ratios[name] = 100.0 * area_d / global_area
    std_val = float(np.std([ratios[n] for n in dom_names], ddof=0))
    return ratios, std_val


def plot_single_panel(ax, coords_2d, doms, dom_names, ratios, title=None):
    colors = {
        "Market-1501": "#E16A7A",
        "CUHK03":      "#3D9152",
        "MSMT17":      "#4176F5",
        "CUHK-SYSU":   "#D5C97B",
    }
    # Interleave draw order randomly so no domain artificially covers others
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(doms))
    c_arr = np.array([colors[dom_names[d]] for d in doms])
    ax.scatter(coords_2d[perm, 0], coords_2d[perm, 1], c=c_arr[perm], s=4.5, alpha=0.58, linewidths=0)

    # Legend matching user paper style
    for name in ["Market-1501", "CUHK03", "MSMT17", "CUHK-SYSU"]:
        ax.scatter([], [], c=colors[name], s=45, alpha=0.65, label=f"{name}  ({ratios[name]:.1f}%)")
    ax.legend(
        title="Dataset  (convex hull %)",
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=10.5,
        title_fontsize=10.5,
        handletextpad=0.3,
    )
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.axis("off")


def main():
    out_dir = "./logs/tsne_clip_pride"
    os.makedirs(out_dir, exist_ok=True)
    paths, doms, dom_names = collect_5000_per_domain("./data", n_per_dom=5000, seed=42)

    tf = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    loader = DataLoader(PathDataset(paths, doms, tf), batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    stages = [
        ("baseline", "1. Baseline (54.40% Avg mAP)", "/hy-tmp/ablation_12ep_no_didn_no_js/p2_to_market1501/clip_pride_best.pth", False),
        ("dual_js",  "2. + Dual-JS (55.88% Avg mAP)", "/hy-tmp/ablation_12ep_no_didn/p2_to_market1501/clip_pride_best.pth", False),
        ("pride",    "3. + DIDNLayerNorm & GRL (56.52% Avg mAP)", "/hy-tmp/ablation_didn_ln/p2_to_market1501/clip_pride_best.pth", True),
    ]

    results = []
    for tag, title, ckpt, use_didn in stages:
        print(f"\n=== Extracting & running t-SNE for {title} ===")
        feats = extract_features(ckpt, use_didn, loader)
        tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42, n_jobs=-1)
        coords = tsne.fit_transform(feats)
        ratios, std_val = compute_hull_ratios(coords, doms, dom_names)
        print(f"[{tag}] Ratios: " + ", ".join(f"{k}={v:.1f}%" for k, v in ratios.items()) + f" | Std={std_val:.1f}%")
        results.append((tag, title, coords, ratios, std_val))

        fig, ax = plt.subplots(figsize=(7.5, 7.2), dpi=220)
        plot_single_panel(ax, coords, doms, dom_names, ratios, title=None)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"tsne_clip_{tag}.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 7.2), dpi=200)
    for ax, (tag, title, coords, ratios, std_val) in zip(axes, results):
        plot_single_panel(ax, coords, doms, dom_names, ratios, title=f"{title}\n(Hull Std: {std_val:.1f}%)")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "tsne_clip_3stage_compare.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nALL t-SNE PLOTS SAVED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
