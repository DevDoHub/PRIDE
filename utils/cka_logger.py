# encoding: utf-8
"""
Feature CKA Logger
===================
使用 Centered Kernel Alignment 测量不同 Expert 输出的特征子空间相似度。

**重要注意（Kornblith et al. 2019）：**
  Linear CKA 在 p >> n 时（特征维度 >> 样本数）天然趋向 1，
  即使对完全随机的特征也如此。因此本实现：
    1. 使用 n×n gram matrix 方法（与 feature-product 数学等价但更清晰）
    2. 额外记录 mean pairwise cosine（更稳定、直觉更强的指标）
    3. 默认 n_probe_batches=20 → n≈2560 > p=2048（使 CKA 有意义）

**两个指标的含义：**
  - mean_cosine：同一样本在不同 Expert 下输出特征的平均余弦→ 越高=越 collapse
  - CKA：特征子空间结构相似度（需 n > p 才有效）→ 越高=越 collapse

**探针机制：**
  取 val_loader 前 n_probe_batches 个 batch 作为固定探针（同一批图像，跨 Expert 可比）；
  每次 compute_and_log 时，把这批图像分别用 domain=0/1/2 过一遍，
  提取 feat_expert_before_bn，计算 pairwise CKA + mean cosine。
"""

import logging
import json
import os
import torch
import torch.nn.functional as F

logger = logging.getLogger("reid_baseline.cka")


def _center_gram(K: torch.Tensor) -> torch.Tensor:
    """K_c = H K H = K - row_means - col_means + grand_mean"""
    row_mean = K.mean(dim=1, keepdim=True)
    col_mean = K.mean(dim=0, keepdim=True)
    grand_mean = K.mean()
    return K - row_mean - col_mean + grand_mean


def gram_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Gram-matrix based linear CKA.
    
    K = XX^T (n×n), centered → K_c
    L = YY^T (n×n), centered → L_c
    CKA = tr(K_c L_c) / sqrt(tr(K_c^2) * tr(L_c^2))
    
    Valid when n > p (probe_size > feature_dim).
    
    Args:
        X: (n, d1) features from Expert i
        Y: (n, d2) features from Expert j
    Returns:
        float in [0, 1]; 1.0 = identical subspace, 0.0 = orthogonal
    """
    X = X.float()
    Y = Y.float()
    n = X.size(0)
    if n < 4:
        return float('nan')

    K = X @ X.t()   # (n, n)
    L = Y @ Y.t()   # (n, n)
    K_c = _center_gram(K)
    L_c = _center_gram(L)

    hsic_kl = (K_c * L_c).sum() / (n - 1) ** 2
    hsic_kk = (K_c * K_c).sum() / (n - 1) ** 2
    hsic_ll = (L_c * L_c).sum() / (n - 1) ** 2

    denom = (hsic_kk * hsic_ll).sqrt()
    if denom < 1e-10:
        return float('nan')

    cka = (hsic_kl / denom).item()
    return float(max(0.0, min(1.0, cka)))


def mean_pairwise_cosine(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Per-sample cosine similarity between Expert i and Expert j features,
    averaged over all probe samples.

    1.0 = feature collapse (same direction for every sample)
    0.0 = orthogonal experts
    """
    X = F.normalize(X.float(), dim=1)
    Y = F.normalize(Y.float(), dim=1)
    return (X * Y).sum(dim=1).mean().item()


class CKALogger:
    """
    在每个 Eval epoch 结束时，测量 Expert 特征子空间的 pairwise CKA
    和 mean cosine，作为 Expert collapse 的直接证据。

    Args:
        model:            Baseline 模型实例
        val_loader:       验证集 DataLoader
        num_experts (int): Expert 数量（默认 3）
        device (str):     'cuda' or 'cpu'
        n_probe_batches (int): val_loader 前 N 个 batch 作为探针
                               val_loader batch_size=128, 20批→2560>2048 ✓
    """

    def __init__(self, model, val_loader, num_experts=3, device='cuda',
                 n_probe_batches=20):
        self._model = model
        self._val_loader = val_loader
        self.num_experts = num_experts
        self.device = device
        self.n_probe_batches = n_probe_batches
        self._probe_imgs = None
        self.history = []

        self._prepare_probe()
        n = self._probe_imgs.size(0)
        logger.info(
            f"[CKALogger] Initialized: num_experts={num_experts}, "
            f"probe_size={n} "
            f"({'valid' if n >= 2048 else 'WARNING: n<2048, CKA may be inflated'} for linear CKA)"
        )

    def _prepare_probe(self):
        imgs_list = []
        for i, batch in enumerate(self._val_loader):
            if i >= self.n_probe_batches:
                break
            imgs, _, _ = batch
            imgs_list.append(imgs)
        self._probe_imgs = torch.cat(imgs_list, dim=0).to(self.device)
        logger.info(f"[CKALogger] Probe: {self._probe_imgs.size(0)} images")

    @torch.no_grad()
    def _get_expert_features(self, domain_id: int) -> torch.Tensor:
        """探针图像用指定 Expert 路径前向，返回 feat_expert_before_bn。"""
        actual_model = self._model.module if hasattr(self._model, 'module') else self._model
        actual_model.eval()

        imgs = self._probe_imgs
        domain = torch.full((imgs.size(0),), domain_id,
                            dtype=torch.long, device=self.device)
        output = actual_model(imgs, domain, is_train=True)
        return output['feat_expert_before_bn'].cpu()   # (n, 2048)

    def compute_and_log(self, epoch: int, mAP: float = None) -> dict:
        """
        计算所有 Expert 对的 pairwise CKA + mean cosine。

        Args:
            epoch: 当前 epoch
            mAP:   当前 mAP（可选，用于记录）
        Returns:
            dict with keys 'cka', 'cosine', 'avg_cka', 'avg_cosine'
        """
        feats = {eid: self._get_expert_features(eid) for eid in range(self.num_experts)}

        # 还原 train 模式
        actual_model = self._model.module if hasattr(self._model, 'module') else self._model
        actual_model.train()

        cka_res, cos_res = {}, {}
        for i in range(self.num_experts):
            for j in range(i + 1, self.num_experts):
                key = f'e{i+1}_e{j+1}'
                cka_res[key] = gram_linear_cka(feats[i], feats[j])
                cos_res[key] = mean_pairwise_cosine(feats[i], feats[j])

        avg_cka = sum(v for v in cka_res.values() if v == v) / len(cka_res)
        avg_cos = sum(cos_res.values()) / len(cos_res)

        map_str = f" | mAP={mAP:.4f}" if mAP is not None else ""
        logger.info(
            f"[CKALogger] Epoch {epoch} CKA:    avg={avg_cka:.4f} | "
            + " ".join(f"{k}={v:.4f}" for k, v in cka_res.items())
            + map_str
            + f"  [random_baseline≈0.44 in n≈p regime]"
        )
        logger.info(
            f"[CKALogger] Epoch {epoch} Cosine: avg={avg_cos:.4f} | "
            + " ".join(f"{k}={v:.4f}" for k, v in cos_res.items())
            + f" | {'COLLAPSED (>0.9)' if avg_cos > 0.9 else 'diverse (<0.9)'}"
        )

        record = dict(epoch=epoch, cka=cka_res, avg_cka=avg_cka,
                      cosine=cos_res, avg_cosine=avg_cos, mAP=mAP)
        self.history.append(record)
        return record

    def save(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'feature_cka.json')
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"[CKALogger] Saved → {path}")
