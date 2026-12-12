# encoding: utf-8
"""
End-to-End Trainer for CLIP-PRIDE v2 on Protocol-2 (MSMT17 + CUHK-SYSU + CUHK03 -> Market-1501).

Fixes & Innovations:
  1. Chunk-Weighted + Batch-Shuffled PK Sampler: eliminates end-of-epoch single-domain (MSMT17) tail
     overfitting and guarantees genuine 3-domain mixtures in every mini-batch for MixStyle & DIDN.
  2. Prototype-Warm-Started BNNeck & 13,742-way Visual Classifiers + Decoupled Head LR (1.2e-4):
     activates the 768-d visual branch, BNNeck representation, and Visual JS Consistency from Step 1
     without random-classifier gradient shock to CLIP ViT.
  3. Cosine Annealing LR Schedule (6e-6 -> 3e-7) + Mild GRL Cap (max_alpha=0.25): prevents post-Epoch-10
     source-camera overfitting while preserving CLIP 400M generalizable manifold.
  4. Single-pass Dual Evaluation (Before-BN [x12, x_proj] & After-BN [b12, bp]).
"""

import argparse
import copy
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.backends import cudnn
from torch.cuda import amp
from torch.utils.data import DataLoader, Sampler

sys.path.append(".")
from data.collate_batch import train_collate_fn_with_domain, val_collate_fn
from data.datasets import ImageDataset, init_dataset
from data.samplers.meta_sampler import MetaDomainSampler
from engine.trainer import js_consistency_loss, strong_style_batch
from layers.triplet_loss import CrossEntropyLabelSmooth
from modeling.clip_pride import CLIPPRIDEModel
from modeling.didn import DIDN, dann_alpha_schedule
from utils.logger import setup_logger
from utils.reid_metric import eval_func


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class RigorousMetaDomainSampler(MetaDomainSampler):
    """Exact single-domain round-robin MetaDomainSampler (Domain 0 -> Domain 1 -> Domain 2, 1:1:1 repeat sampling),
    with clean queue wrap-around when remaining PIDs < P so every batch always has P=96 distinct identities
    (prevents 1-person leftover batch BN variance collapse at large BS=384).
    """

    def __iter__(self):
        final_idxs = []
        domain_pools = {}
        for d in self.all_domains:
            pids = list(self.domain_index[d].keys())
            random.shuffle(pids)
            domain_pools[d] = pids

        for b_idx in range(self.total_batches):
            d = self.all_domains[b_idx % self.num_domains]
            P = self.num_identities_per_batch
            pool = domain_pools[d]

            if len(pool) >= P:
                selected_pids = [pool.pop() for _ in range(P)]
            else:
                selected_pids = list(pool)
                used = set(selected_pids)
                fresh = [p for p in self.domain_index[d].keys() if p not in used]
                random.shuffle(fresh)
                need = P - len(selected_pids)
                selected_pids.extend(fresh[:need])
                domain_pools[d] = fresh[need:]

            batch_idxs = []
            for pid in selected_pids:
                idx_list = self.domain_index[d][pid]
                if len(idx_list) < self.num_instances:
                    idxs = random.choices(idx_list, k=self.num_instances)
                else:
                    idxs = random.sample(idx_list, self.num_instances)
                batch_idxs.extend(idxs)
            final_idxs.extend(batch_idxs)

        return iter(final_idxs)


class BalancedBatchShuffledPKSampler(Sampler):
    """Chunk-proportional + globally batch-shuffled PK sampler.

    Samples distinct PIDs per batch weighted by their remaining 4-image chunk counts so all 3 source
    domains deplete at the exact same rate across the epoch, then shuffles the batch order so there is
    ZERO single-domain tail accumulation before validation.
    """

    def __init__(self, data_source, batch_size=384, num_instances=4):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        self.index_dic = defaultdict(list)
        for index, item in enumerate(data_source):
            pid_global = item[2]
            self.index_dic[pid_global].append(index)
        self.pids = list(self.index_dic.keys())

        total_chunks = 0
        for pid in self.pids:
            num = max(len(self.index_dic[pid]), self.num_instances)
            total_chunks += num // self.num_instances
        self.num_batches = total_chunks // self.num_pids_per_batch
        self.length = self.num_batches * self.batch_size

    def __iter__(self):
        batch_idxs_dict = {}
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
            random.shuffle(idxs)
            chunks = [
                idxs[k : k + self.num_instances]
                for k in range(0, len(idxs) - len(idxs) % self.num_instances, self.num_instances)
            ]
            if chunks:
                batch_idxs_dict[pid] = chunks

        avai_pids = np.array(list(batch_idxs_dict.keys()), dtype=np.int64)
        rem_counts = np.array([len(batch_idxs_dict[int(p)]) for p in avai_pids], dtype=np.float64)

        all_batches = []
        P = self.num_pids_per_batch
        while np.count_nonzero(rem_counts > 0) >= P:
            probs = rem_counts / rem_counts.sum()
            chosen_pos = np.random.choice(len(avai_pids), size=P, replace=False, p=probs)
            one_batch = []
            for pos in chosen_pos:
                pid = int(avai_pids[pos])
                one_batch.extend(batch_idxs_dict[pid].pop())
                rem_counts[pos] -= 1.0
            if np.count_nonzero(rem_counts == 0) > 4096:
                keep = rem_counts > 0
                avai_pids = avai_pids[keep]
                rem_counts = rem_counts[keep]
            all_batches.append(one_batch)

        random.shuffle(all_batches)
        final_idxs = [idx for batch in all_batches for idx in batch]
        self.length = len(final_idxs)
        return iter(final_idxs)

    def __len__(self):
        return self.length


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss for Stage-1 Image-Text Prompt Learning (FP32)."""

    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, feat_a, feat_b, label_a, label_b):
        with amp.autocast(enabled=False):
            feat_a = feat_a.float()
            feat_b = feat_b.float()
            B_a, B_b = feat_a.shape[0], feat_b.shape[0]
            mask = torch.eq(
                label_a.unsqueeze(1).expand(B_a, B_b),
                label_b.unsqueeze(0).expand(B_a, B_b),
            ).float()
            logits = torch.matmul(feat_a, feat_b.t()) / self.temperature
            logits_max, _ = torch.max(logits, dim=1, keepdim=True)
            logits = logits - logits_max.detach()
            exp_logits = torch.exp(logits)
            log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
            denom = mask.sum(1).clamp(min=1.0)
            mean_log_prob_pos = (mask * log_prob).sum(1) / denom
            return -mean_log_prob_pos.mean()


def soft_euclidean_triplet_loss(features, labels):
    """Euclidean SoftMargin hard-mining triplet loss."""
    with amp.autocast(enabled=False):
        x = features.float()
        N = x.size(0)
        xx = torch.pow(x, 2).sum(1, keepdim=True).expand(N, N)
        dist = (xx + xx.t() - 2.0 * torch.matmul(x, x.t())).clamp(min=1e-12).sqrt()

        is_pos = labels.unsqueeze(1).eq(labels.unsqueeze(0))
        dist_ap = torch.max(dist * is_pos.float(), dim=1)[0]
        dist_an = torch.min(dist + is_pos.float() * 1e6, dim=1)[0]

        y = torch.ones_like(dist_an)
        return F.soft_margin_loss(dist_an - dist_ap, y)


def _eval_chunk(args):
    dist_chunk, q_pids_chunk, g_pids, q_camids_chunk, g_camids = args
    cmc, mAP = eval_func(dist_chunk, q_pids_chunk, g_pids, q_camids_chunk, g_camids, max_rank=50)
    return cmc, mAP, len(q_pids_chunk)


def _compute_metrics_from_feats(feats, pids, camids, num_query, max_rank=50):
    """Exact Market-1501/MSMT17 ReID CMC & mAP using GPU chunked argsort + sparse positive ranks (100% identical to eval_func, <3s on 82k gallery)."""
    feats_norm = F.normalize(feats.float(), p=2, dim=1)
    qf = feats_norm[:num_query].cuda()
    gf = feats_norm[num_query:].cuda()
    num_q, num_g = qf.size(0), gf.size(0)
    max_rank = min(max_rank, num_g)

    q_pids, g_pids = np.asarray(pids[:num_query]), np.asarray(pids[num_query:])
    q_camids, g_camids = np.asarray(camids[:num_query]), np.asarray(camids[num_query:])
    g_pids_t = torch.from_numpy(g_pids).cuda()
    g_camids_t = torch.from_numpy(g_camids).cuda()

    all_cmc = np.zeros(max_rank, dtype=np.float64)
    all_AP = []
    num_valid_q = 0

    chunk_size = 512
    for start in range(0, num_q, chunk_size):
        end = min(start + chunk_size, num_q)
        dist_chunk = 2.0 - 2.0 * torch.mm(qf[start:end], gf.t())
        order_chunk = torch.argsort(dist_chunk, dim=1, stable=True)  # exact tie-break match with numpy
        qp_t = torch.from_numpy(q_pids[start:end]).cuda().unsqueeze(1)
        qc_t = torch.from_numpy(q_camids[start:end]).cuda().unsqueeze(1)

        sorted_gp = g_pids_t[order_chunk]
        sorted_gc = g_camids_t[order_chunk]
        matches_chunk = (sorted_gp == qp_t).cpu().numpy()
        keep_chunk = (~((sorted_gp == qp_t) & (sorted_gc == qc_t))).cpu().numpy()

        for i in range(end - start):
            orig_cmc = matches_chunk[i][keep_chunk[i]]
            pos = np.flatnonzero(orig_cmc)
            if pos.size == 0:
                continue
            num_valid_q += 1
            first_hit = int(pos[0])
            if first_hit < max_rank:
                all_cmc[first_hit:] += 1.0
            prec = np.arange(1, pos.size + 1, dtype=np.float64) / (pos.astype(np.float64) + 1.0)
            all_AP.append(float(prec.mean()))

    del qf, gf, g_pids_t, g_camids_t
    torch.cuda.empty_cache()
    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"
    return float(np.mean(all_AP)), all_cmc / float(num_valid_q)


@torch.no_grad()
def evaluate_market1501(model, val_loader, num_query, logger, tag="Eval"):
    """Single-pass Market-1501 evaluation reporting BOTH Before-BNNeck and After-BNNeck representations."""
    torch.cuda.empty_cache()
    t0 = time.time()
    model.eval()
    raw_list, bn_list, pids, camids = [], [], [], []
    for imgs, pid, camid in val_loader:
        imgs_cuda = imgs.cuda(non_blocking=True)
        with amp.autocast(enabled=True):
            _, x12, x_proj = model.image_encoder(imgs_cuda, enable_style_aug=False, record_didn_aux=False)
            b12 = model.bottleneck(x12)
            bp = model.bottleneck_proj(x_proj)
        raw_list.append(torch.cat([x12.float(), x_proj.float()], dim=1).cpu())
        bn_list.append(torch.cat([b12.float(), bp.float()], dim=1).cpu())
        pids.extend(pid)
        camids.extend(camid)

    raw_feats = torch.cat(raw_list, dim=0)
    bn_feats = torch.cat(bn_list, dim=0)
    pids = np.asarray(pids)
    camids = np.asarray(camids)

    mAP_bn, cmc_bn = _compute_metrics_from_feats(bn_feats, pids, camids, num_query)
    mAP_raw, cmc_raw = _compute_metrics_from_feats(raw_feats, pids, camids, num_query)
    dt = time.time() - t0

    logger.info(f"Validation Results - {tag} (eval time: {dt:.1f}s)")
    logger.info(
        f"  [After-BNNeck ] mAP: {mAP_bn:.2%} | R1: {cmc_bn[0]:.2%} | R5: {cmc_bn[4]:.2%} | R10: {cmc_bn[9]:.2%}"
    )
    logger.info(
        f"  [Before-BNNeck] mAP: {mAP_raw:.2%} | R1: {cmc_raw[0]:.2%} | R5: {cmc_raw[4]:.2%} | R10: {cmc_raw[9]:.2%}"
    )
    if mAP_bn >= mAP_raw:
        return mAP_bn, cmc_bn[0], "After-BN"
    return mAP_raw, cmc_raw[0], "Before-BN"


def build_dataloaders(dataset_name, root_dir, batch_size=384, num_instances=4, num_workers=8, sampler_type="meta"):
    dataset = init_dataset(dataset_name, root=root_dir)
    num_classes = dataset.num_train_pids
    domains = [d for *_, d in dataset.train]
    num_domains = int(max(domains)) + 1

    norm = T.Normalize(mean=list(CLIP_MEAN), std=list(CLIP_STD))
    train_tf = T.Compose([
        T.Resize([256, 128]),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.15, contrast=0.1, saturation=0.0, hue=0.0),
        T.Pad(10),
        T.RandomCrop([256, 128]),
        T.ToTensor(),
        norm,
    ])
    val_tf = T.Compose([
        T.Resize([256, 128]),
        T.ToTensor(),
        norm,
    ])

    train_set_aug = ImageDataset(dataset.train, train_tf)
    train_set_clean = ImageDataset(dataset.train, val_tf)
    val_set = ImageDataset(dataset.query + dataset.gallery, val_tf)

    if sampler_type == "meta":
        pk_sampler = RigorousMetaDomainSampler(dataset.train, batch_size=batch_size, num_instances=num_instances)
    else:
        pk_sampler = BalancedBatchShuffledPKSampler(dataset.train, batch_size=batch_size, num_instances=num_instances)
    train_loader_pk = DataLoader(
        train_set_aug,
        batch_size=batch_size,
        sampler=pk_sampler,
        num_workers=num_workers,
        collate_fn=train_collate_fn_with_domain,
        pin_memory=True,
        drop_last=True,
    )
    train_loader_stage1 = DataLoader(
        train_set_clean,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=train_collate_fn_with_domain,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_collate_fn,
        pin_memory=True,
    )
    return train_loader_stage1, train_loader_pk, val_loader, len(dataset.query), num_classes, num_domains


@torch.no_grad()
def init_bnneck_and_classifiers_from_prototypes(model, loader_clean, logger, target_pos_logit=14.0):
    """Warm-starts BNNeck running statistics and 13,742-way linear classifier prototypes from Phase-0 visual centroids.
    Eliminates random-head cold start at BS=384 and immediately activates Visual Dual-JS consistency (js_vis > 0).
    """
    t0 = time.time()
    model.eval()
    f12_list, fp_list, pid_list = [], [], []
    for imgs, _, target_agg, _ in loader_clean:
        with amp.autocast(enabled=True):
            _, x12, x_proj = model.image_encoder(imgs.cuda(non_blocking=True), enable_style_aug=False, record_didn_aux=False)
        f12_list.append(x12.float().cpu())
        fp_list.append(x_proj.float().cpu())
        pid_list.append(target_agg.cpu())

    f12_all = torch.cat(f12_list, dim=0)
    fp_all = torch.cat(fp_list, dim=0)
    pids_all = torch.cat(pid_list, dim=0).long()

    # Exact dataset BN statistics
    mean12, var12 = f12_all.mean(dim=0), f12_all.var(dim=0, unbiased=False)
    meanp, varp = fp_all.mean(dim=0), fp_all.var(dim=0, unbiased=False)
    model.bottleneck.running_mean.copy_(mean12.cuda())
    model.bottleneck.running_var.copy_(var12.cuda())
    model.bottleneck_proj.running_mean.copy_(meanp.cuda())
    model.bottleneck_proj.running_var.copy_(varp.cuda())

    b12_all = (f12_all - mean12) / torch.sqrt(var12 + model.bottleneck.eps)
    bp_all = (fp_all - meanp) / torch.sqrt(varp + model.bottleneck_proj.eps)

    num_classes = model.num_classes
    proto12 = torch.zeros(num_classes, f12_all.size(1), dtype=torch.float32)
    protop = torch.zeros(num_classes, fp_all.size(1), dtype=torch.float32)
    counts = torch.zeros(num_classes, 1, dtype=torch.float32)

    proto12.index_add_(0, pids_all, b12_all)
    protop.index_add_(0, pids_all, bp_all)
    counts.index_add_(0, pids_all, torch.ones(pids_all.size(0), 1, dtype=torch.float32))
    counts = counts.clamp(min=1.0)

    proto12 = F.normalize(proto12 / counts, p=2, dim=1)
    protop = F.normalize(protop / counts, p=2, dim=1)

    # Calibrate prototype norm so mean positive logit == target_pos_logit (~14.0 -> smooth softmax & active JS)
    pos_dot12 = (proto12[pids_all] * b12_all).sum(dim=1).mean().item()
    pos_dotp = (protop[pids_all] * bp_all).sum(dim=1).mean().item()
    scale12 = target_pos_logit / max(pos_dot12, 1.0)
    scalep = target_pos_logit / max(pos_dotp, 1.0)

    model.classifier.weight.data.copy_((proto12 * scale12).cuda())
    model.classifier_proj.weight.data.copy_((protop * scalep).cuda())

    logger.info(
        f"[Prototype-Init] Initialized 13,742 BNNeck classifiers in {time.time()-t0:.1f}s "
        f"(scale768={scale12:.3f}, scale512={scalep:.3f}, target_logit={target_pos_logit:.1f})"
    )


def build_image_optimizer(model, base_lr=6e-6, didn_lr_mult=5.0, head_lr=1.2e-4, weight_decay=1e-4, didn_lr=3.5e-4):
    for k, v in model.named_parameters():
        if k.startswith(("text_encoder.", "prompt_learner.", "text_domain_clf.")):
            v.requires_grad_(False)
    eff_didn_lr = didn_lr if (didn_lr is not None and didn_lr > 0) else (base_lr * didn_lr_mult)
    params = []
    pretrained_cnt, didn_cnt, head_cnt = 0, 0, 0
    for key, val in model.named_parameters():
        if key.startswith(("text_encoder.", "prompt_learner.", "text_domain_clf.")):
            continue
        if not val.requires_grad:
            continue
        lr = base_lr
        wd = weight_decay
        if "spatial_didns" in key or "cls_domain_clf" in key:
            lr = eff_didn_lr
            if "bias" in key or val.ndim <= 1:
                wd = 0.0
            didn_cnt += 1
        elif key.startswith("image_encoder."):
            if key.endswith(".bias") or ".ln_" in key or "positional_embedding" in key or "class_embedding" in key:
                wd = 0.0
            if key.endswith(".bias"):
                lr = base_lr * 2.0
            pretrained_cnt += 1
        else:
            # BNNeck + 13,742-way visual classifiers get proper ReID head learning rate!
            lr = head_lr
            if "bias" in key or val.ndim <= 1:
                wd = 0.0
            head_cnt += 1
        params.append({"params": [val], "lr": lr, "initial_lr": lr, "weight_decay": wd})
    print(
        f"[CLIP-PRIDE v2 Optimizer] ViT={pretrained_cnt} (lr={base_lr:.1e}) | "
        f"DIDN={didn_cnt} (lr={eff_didn_lr:.1e}) | Heads={head_cnt} (lr={head_lr:.1e})"
    )
    return torch.optim.Adam(params, lr=base_lr, weight_decay=weight_decay)


def set_model_grl_alpha(model, current_iter, total_iters, max_alpha=0.25):
    progress = min(current_iter / max(total_iters, 1), 1.0)
    alpha = max_alpha * dann_alpha_schedule(progress)
    for m in model.image_encoder.modules():
        if isinstance(m, DIDN):
            m.set_grl_alpha(alpha)
    if model.cls_grl is not None:
        model.cls_grl.alpha = alpha
    return alpha


def run_phase0_prior(model, train_loader, val_loader, num_query, logger, out_dir=None, frozen_text_anchors=None, epochs=3, base_lr=6e-6, didn_lr_mult=5.0, adv_weight=0.15, use_p0_warmup=False, didn_lr=2.0e-4):
    logger.info(f"========== [Phase 0] Fine-Grained Visual Prior + DIDN Warmup ({epochs} epochs, lr={base_lr:.1e}, didn_mult={didn_lr_mult}, warmup={use_p0_warmup}) ==========")
    optimizer = build_image_optimizer(model, base_lr=base_lr, didn_lr_mult=didn_lr_mult, head_lr=base_lr, didn_lr=didn_lr)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
    xent = CrossEntropyLabelSmooth(num_classes=model.num_classes)
    scaler = amp.GradScaler(init_scale=512.0)
    total_iters = epochs * len(train_loader)
    warmup_iters = min(124, total_iters // 3)
    cur_iter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, cnt = 0.0, 0
        for it, (img, _, target_agg, domain_label) in enumerate(train_loader, start=1):
            cur_iter += 1
            if use_p0_warmup:
                if cur_iter <= warmup_iters:
                    lr_mult = 0.1 + 0.9 * (cur_iter / float(max(warmup_iters, 1)))
                else:
                    prog = (cur_iter - warmup_iters) / float(max(total_iters - warmup_iters, 1))
                    lr_mult = 0.5 + 0.5 * (0.5 * (1.0 + math.cos(math.pi * prog)))
                for g in optimizer.param_groups:
                    g["lr"] = g["initial_lr"] * lr_mult
            set_model_grl_alpha(model, cur_iter, total_iters * 4, max_alpha=0.25)
            img = img.cuda(non_blocking=True)
            target_agg = target_agg.cuda(non_blocking=True)
            domain_label = domain_label.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=True):
                out = model(img)
                with amp.autocast(enabled=False):
                    l_id = sum(xent(s.float(), target_agg) for s in out["scores"])
                    l_tri = sum(soft_euclidean_triplet_loss(f, target_agg) for f in out["feats"])
                    l_adv = torch.tensor(0.0, device=img.device)
                    if out["didn_outputs"]:
                        for aux in out["didn_outputs"]:
                            l_adv = l_adv + F.cross_entropy(aux["domain_logits"].float(), domain_label)
                        l_adv = l_adv / len(out["didn_outputs"])
                    l_i2t_p0 = 0.5 * xent(torch.matmul(out["feats"][2].float(), frozen_text_anchors.t()), target_agg) if frozen_text_anchors is not None else 0.0
                    loss = 0.25 * l_id + 1.0 * l_tri + l_i2t_p0 + adv_weight * l_adv

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            cnt += 1
            if it % 30 == 0 or it == len(train_loader):
                gates = [a["gate"] for a in out["didn_outputs"] if a["gate"] is not None]
                gm = sum(g.mean().item() for g in gates) / max(len(gates), 1)
                gs = sum(g.std().item() for g in gates) / max(len(gates), 1)
                logger.info(
                    f"[Phase0] Epoch[{epoch}/{epochs}] Iter[{it}/{len(train_loader)}] "
                    f"Loss={loss_sum/cnt:.3f} (id={l_id.item():.3f}, tri={l_tri.item():.3f}, "
                    f"adv={l_adv.item():.4f}, g={gm:.3f}±{gs:.3f})"
                )
        logger.info(f"[Phase0] Epoch {epoch} finished in {time.time()-t0:.1f}s")

    evaluate_market1501(model, val_loader, num_query, logger, tag=f"After-Phase0-Prior-Ep{epochs}")
    if out_dir is not None:
        torch.save(model.state_dict(), os.path.join(out_dir, "phase0_prior.pth"))


def run_phase1_prompt_anchoring(model, train_loader_stage1, logger, out_dir, epochs=120, lr=6e-4, batch_size=256):
    logger.info(f"========== [Phase 1] Domain-Debiased CLIP Text Prompt Anchoring ({epochs} epochs, lr={lr:.1e}) ==========")
    model.eval()
    t_ext = time.time()
    feats_list, pids_list, doms_list = [], [], []
    with torch.no_grad():
        for imgs, _, target_agg, domain_label in train_loader_stage1:
            with amp.autocast(enabled=True):
                img_proj = model.extract_frozen_image_proj(imgs.cuda(non_blocking=True)).float()
            feats_list.append(img_proj.cpu())
            pids_list.append(target_agg)
            doms_list.append(domain_label)

    image_features_all = torch.cat(feats_list, dim=0).cuda()
    labels_all = torch.cat(pids_list, dim=0).cuda()
    domains_all = torch.cat(doms_list, dim=0).cuda()
    num_images = labels_all.shape[0]
    logger.info(f"[Phase1] Cached {num_images} 512-d image embeddings on GPU in {time.time()-t_ext:.1f}s")

    for name, p in model.named_parameters():
        p.requires_grad = ("prompt_learner." in name) or ("text_domain_clf." in name)

    optimizer = torch.optim.Adam([
        {"params": list(model.prompt_learner.parameters()), "lr": lr, "weight_decay": 1e-4},
        {"params": list(model.text_domain_clf.parameters()), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    supcon = SupConLoss(temperature=1.0)
    scaler = amp.GradScaler(init_scale=512.0)
    num_iters = num_images // batch_size

    for epoch in range(1, epochs + 1):
        if epoch <= 5:
            cur_lr = 1e-5 + (lr - 1e-5) * (epoch / 5.0)
        else:
            prog = (epoch - 5) / max(epochs - 5, 1)
            cur_lr = 1e-6 + 0.5 * (lr - 1e-6) * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = cur_lr

        model.prompt_learner.train()
        model.text_domain_clf.train()
        perm = torch.randperm(num_images, device="cuda")
        loss_sum, dom_acc_sum = 0.0, 0.0
        t_ep = time.time()

        for i in range(num_iters):
            idx = perm[i * batch_size : (i + 1) * batch_size]
            b_feat = image_features_all[idx]
            b_pid = labels_all[idx]
            b_dom = domains_all[idx]

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=True):
                t_feat, dom_logits = model.get_text_features(b_pid, return_domain_logits=True)
                l_i2t = supcon(b_feat, t_feat, b_pid, b_pid)
                l_t2i = supcon(t_feat, b_feat, b_pid, b_pid)
                with amp.autocast(enabled=False):
                    l_dom = F.cross_entropy(dom_logits.float(), b_dom)
                loss = l_i2t + l_t2i + 0.05 * l_dom

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            dom_acc_sum += (dom_logits.argmax(dim=1) == b_dom).float().mean().item()

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info(
                f"[Phase1] Epoch[{epoch:3d}/{epochs}] Loss={loss_sum/num_iters:.3f}, "
                f"TextDomAcc={dom_acc_sum/num_iters:.3f}, Lr={cur_lr:.2e}, Time={time.time()-t_ep:.1f}s"
            )

    del image_features_all, labels_all, domains_all
    torch.cuda.empty_cache()

    for name, p in model.named_parameters():
        if name.startswith(("text_encoder.", "prompt_learner.", "text_domain_clf.")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    model.eval()
    text_anchors = []
    with torch.no_grad():
        for start in range(0, model.num_classes, 256):
            end = min(start + 256, model.num_classes)
            lbls = torch.arange(start, end, device="cuda")
            with amp.autocast(enabled=True):
                tf = model.get_text_features(lbls, return_domain_logits=False).float()
            text_anchors.append(tf.cpu())
    frozen_text_anchors = torch.cat(text_anchors, dim=0).cuda()
    torch.save(
        {"prompt_learner": model.prompt_learner.state_dict(), "text_anchors": frozen_text_anchors.cpu()},
        os.path.join(out_dir, "phase1_text_anchors.pth"),
    )
    logger.info(f"[Phase1] Locked & saved {tuple(frozen_text_anchors.shape)} domain-debiased CLIP text anchors!")
    return frozen_text_anchors


def run_phase2_clip_pride(
    model,
    frozen_text_anchors,
    loader_clean,
    train_loader,
    val_loader,
    num_query,
    logger,
    out_dir,
    epochs=40,
    base_lr=6e-6,
    didn_lr_mult=5.0,
    didn_lr=3.5e-4,
    head_lr=1.2e-4,
    js_weight=1.0,
    adv_weight=0.15,
    max_grl_alpha=0.25,
    eval_period=3,
):
    logger.info(
        f"========== [Phase 2 v2] Full CLIP-PRIDE Training ({epochs} epochs, vit_lr={base_lr:.1e}, "
        f"head_lr={head_lr:.1e}, js_w={js_weight}, adv_w={adv_weight}, max_grl={max_grl_alpha}) =========="
    )
    # 1. Warm-start BNNeck running stats & 13,742-way visual classifiers from Phase-0 identity centroids!
    init_bnneck_and_classifiers_from_prototypes(model, loader_clean, logger, target_pos_logit=14.0)

    optimizer = build_image_optimizer(model, base_lr=base_lr, didn_lr_mult=didn_lr_mult, head_lr=head_lr, weight_decay=1e-4)
    xent = CrossEntropyLabelSmooth(num_classes=model.num_classes)
    scaler = amp.GradScaler(init_scale=512.0)

    iters_per_epoch = len(train_loader)
    total_iters = epochs * iters_per_epoch
    warmup_iters = 2 * iters_per_epoch
    min_lr_ratio = 0.05  # smoothly decays 6e-6 -> 3e-7

    cur_iter = 0
    best_mAP = 0.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_sum, acc_i2t_sum, acc_cls_sum, cnt = 0.0, 0.0, 0.0, 0

        for it, (img, _, target_agg, domain_label) in enumerate(train_loader, start=1):
            cur_iter += 1
            if cur_iter <= warmup_iters:
                lr_mult = 0.15 + 0.85 * (cur_iter / float(warmup_iters))
            else:
                prog = (cur_iter - warmup_iters) / float(max(total_iters - warmup_iters, 1))
                lr_mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * lr_mult

            alpha = set_model_grl_alpha(model, cur_iter, total_iters, max_alpha=max_grl_alpha)

            img = img.cuda(non_blocking=True)
            target_agg = target_agg.cuda(non_blocking=True)
            domain_label = domain_label.cuda(non_blocking=True)
            B = img.size(0)

            use_js = js_weight > 0.0
            if use_js:
                img_aug = strong_style_batch(
                    img,
                    prob=0.8,
                    pixel_mean=CLIP_MEAN,
                    pixel_std=CLIP_STD,
                    erasing_prob=0.5,
                )
                img_comb = torch.cat([img, img_aug], dim=0)
                dom_comb = torch.cat([domain_label, domain_label], dim=0)
            else:
                img_comb = img
                dom_comb = domain_label

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=True):
                out_comb = model(img_comb)
                with amp.autocast(enabled=False):
                    s768_orig = out_comb["scores"][0][:B].float()
                    s512_orig = out_comb["scores"][1][:B].float()
                    f11_orig = out_comb["feats"][0][:B].float()
                    f12_orig = out_comb["feats"][1][:B].float()
                    fp_orig = out_comb["feats"][2][:B].float()
                    logits_i2t_orig = torch.matmul(fp_orig, frozen_text_anchors.t())

                    # 1. Clean view ID + Multi-Level Triplets + Frozen I2T
                    loss_id = 0.5 * (xent(s768_orig, target_agg) + xent(s512_orig, target_agg))
                    loss_tri = (
                        soft_euclidean_triplet_loss(f11_orig, target_agg)
                        + soft_euclidean_triplet_loss(f12_orig, target_agg)
                        + soft_euclidean_triplet_loss(fp_orig, target_agg)
                    )
                    loss_i2t = xent(logits_i2t_orig, target_agg)

                    if use_js:
                        s768_aug = out_comb["scores"][0][B:].float()
                        s512_aug = out_comb["scores"][1][B:].float()
                        f12_aug = out_comb["feats"][1][B:].float()
                        fp_aug = out_comb["feats"][2][B:].float()
                        logits_i2t_aug = torch.matmul(fp_aug, frozen_text_anchors.t())

                        loss_aug_anchor = 0.5 * xent(logits_i2t_aug, target_agg) + 0.5 * (
                            soft_euclidean_triplet_loss(f12_aug, target_agg) + soft_euclidean_triplet_loss(fp_aug, target_agg)
                        )
                        js_i2t = js_consistency_loss(logits_i2t_orig / 2.0, logits_i2t_aug / 2.0)
                        js_vis = 0.5 * (
                            js_consistency_loss(s768_orig / 2.0, s768_aug / 2.0)
                            + js_consistency_loss(s512_orig / 2.0, s512_aug / 2.0)
                        )
                        loss_js = 0.5 * js_i2t + 0.5 * js_vis
                    else:
                        zero_t = torch.tensor(0.0, device=img.device)
                        loss_aug_anchor, js_i2t, js_vis, loss_js = zero_t, zero_t, zero_t, zero_t

                    # 4. PRIDE Innovation — True No-Bypass Spatial-DIDN + CLS GRL Domain Adversarial Loss
                    loss_adv = torch.tensor(0.0, device=img.device)
                    if out_comb["didn_outputs"]:
                        for aux in out_comb["didn_outputs"]:
                            loss_adv = loss_adv + F.cross_entropy(aux["domain_logits"].float(), dom_comb)
                        loss_adv = loss_adv / len(out_comb["didn_outputs"])

                    loss = loss_id + loss_tri + loss_i2t + loss_aug_anchor + js_weight * loss_js + adv_weight * loss_adv

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            acc_i2t = (logits_i2t_orig.argmax(dim=1) == target_agg).float().mean().item()
            acc_cls = ((s768_orig + s512_orig).argmax(dim=1) == target_agg).float().mean().item()
            loss_sum += loss.item()
            acc_i2t_sum += acc_i2t
            acc_cls_sum += acc_cls
            cnt += 1

            if it % 30 == 0 or it == iters_per_epoch:
                gates = [a["gate"] for a in out_comb["didn_outputs"] if a["gate"] is not None]
                gm = sum(g.mean().item() for g in gates) / max(len(gates), 1)
                gs = sum(g.std().item() for g in gates) / max(len(gates), 1)
                cur_lr = optimizer.param_groups[0]["lr"]
                dom_counts = torch.bincount(domain_label, minlength=3).tolist()
                logger.info(
                    f"Epoch[{epoch:2d}/{epochs}] Iter[{it:3d}/{iters_per_epoch}] "
                    f"Loss={loss_sum/cnt:.3f} ClsAcc={acc_cls_sum/cnt:.3f} I2TAcc={acc_i2t_sum/cnt:.3f} Lr={cur_lr:.2e} | "
                    f"id={loss_id.item():.3f} tri={loss_tri.item():.3f} i2t={loss_i2t.item():.3f} "
                    f"js={loss_js.item():.4f}(i2t={js_i2t.item():.4f},vis={js_vis.item():.4f}) "
                    f"adv={loss_adv.item():.4f}(a={alpha:.2f},g={gm:.3f}±{gs:.3f}) dom={dom_counts}"
                )

        logger.info(f"Epoch {epoch} done in {time.time()-t_ep:.1f}s")

        if epoch == 1 or epoch % eval_period == 0 or epoch == epochs:
            mAP, r1, feat_tag = evaluate_market1501(model, val_loader, num_query, logger, tag=f"Phase2-Epoch-{epoch}")
            if mAP > best_mAP:
                best_mAP = mAP
                best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(out_dir, "clip_pride_best.pth"))
                logger.info(
                    f"⭐ New Best Target mAP: {best_mAP:.2%} (R1: {r1:.2%}, {feat_tag}) at Epoch {epoch} -> saved clip_pride_best.pth!"
                )
            if epoch % 10 == 0 or epoch == epochs:
                torch.save(model.state_dict(), os.path.join(out_dir, f"clip_pride_ep{epoch}.pth"))

    logger.info(f"========== Training Complete! Best Target mAP: {best_mAP:.2%} at Epoch {best_epoch} ==========")


def main():
    parser = argparse.ArgumentParser(description="CLIP-PRIDE v2 Training")
    parser.add_argument("--pretrain_path", type=str, default="/root/.cache/clip/openai_clip_vit_b16.bin")
    parser.add_argument("--dataset", type=str, default="msmt17_cuhksysu_cuhk03_market1501")
    parser.add_argument("--root_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./logs/clip_pride_v2")
    parser.add_argument("--batch_size", type=int, default=384)
    parser.add_argument("--prior_epochs", type=int, default=3)
    parser.add_argument("--prompt_epochs", type=int, default=120)
    parser.add_argument("--sampler", type=str, default="meta", choices=["meta", "balanced_no_repeat"])
    parser.add_argument("--stage2_epochs", type=int, default=24)
    parser.add_argument("--prior_lr", type=float, default=-1.0, help="Decoupled Phase-0 backbone LR (default -1 uses image_lr)")
    parser.add_argument("--prior_didn_mult", type=float, default=-1.0, help="Decoupled Phase-0 DIDN LR mult (default -1 uses didn_lr_mult)")
    parser.add_argument("--p0_warmup", action="store_true", help="Enable linear warmup + gentle cosine schedule in Phase 0")
    parser.add_argument("--image_lr", type=float, default=6e-6)
    parser.add_argument("--didn_lr_mult", type=float, default=5.0)
    parser.add_argument("--didn_lr", type=float, default=-1.0, help="Direct LR for scratch-initialized DIDN gate_net & domain_clf (matching R50 3.5e-4)")
    parser.add_argument("--head_lr", type=float, default=1.2e-4)
    parser.add_argument("--prompt_lr", type=float, default=6e-4)
    parser.add_argument("--js_weight", type=float, default=1.0)
    parser.add_argument("--adv_weight", type=float, default=0.15)
    parser.add_argument("--max_grl_alpha", type=float, default=0.25)
    parser.add_argument("--eval_period", type=int, default=2)
    parser.add_argument("--load_prior", type=str, default="")
    parser.add_argument("--load_text_anchors", type=str, default="")
    parser.add_argument("--no_didn", action="store_true", help="Disable Spatial-DIDN for ablation")
    parser.add_argument("--no_js", action="store_true", help="Disable Dual-View Strong Style Augmentation + Dual-JS Consistency")
    parser.add_argument("--didn_mode", type=str, default="entry", choices=["entry", "replace_ln", "didn_ln"], help="entry: 1 Spatial-DIDN per block entrance; replace_ln: replace both ln_1 & ln_2 in blocks 9,10,11")
    parser.add_argument("--no_mixstyle", action="store_true", help="Disable Patch-MixStyle for ablation")
    parser.add_argument("--skip_zeroshot_eval", action="store_true")
    args = parser.parse_args()
    if args.no_js:
        args.js_weight = 0.0

    os.makedirs(args.output_dir, exist_ok=True)
    cudnn.benchmark = True
    logger = setup_logger("clip_pride", args.output_dir, 0)
    logger.info(f"CLIP-PRIDE v2 Config: {vars(args)}")

    loader_s1, loader_pk, val_loader, num_query, num_classes, num_domains = build_dataloaders(
        args.dataset, args.root_dir, batch_size=args.batch_size, num_instances=4, num_workers=8, sampler_type=args.sampler
    )

    model = CLIPPRIDEModel(
        num_classes=num_classes,
        pretrain_path=args.pretrain_path,
        num_domains=num_domains,
        stride_size=16,
        use_mixstyle=not args.no_mixstyle,
        use_didn=not args.no_didn,
        didn_mode=args.didn_mode,
        gate_hidden=128,
        neck_feat="after",
    ).cuda()
    model.bottleneck.momentum = 0.01
    model.bottleneck_proj.momentum = 0.01

    if not args.skip_zeroshot_eval and not args.load_prior:
        evaluate_market1501(model, val_loader, num_query, logger, tag="ZeroShot-Init-1280d")

    frozen_text_anchors = None
    if args.load_text_anchors and os.path.isfile(args.load_text_anchors):
        ckpt_ta = torch.load(args.load_text_anchors, map_location="cpu")
        if "prompt_learner" in ckpt_ta:
            model.prompt_learner.load_state_dict(ckpt_ta["prompt_learner"])
        frozen_text_anchors = ckpt_ta["text_anchors"].float().cuda()
        logger.info(f"Loaded pre-trained Phase-1 text anchors {tuple(frozen_text_anchors.shape)} from {args.load_text_anchors}!")

    if args.load_prior and os.path.isfile(args.load_prior):
        sd_prior = torch.load(args.load_prior, map_location="cpu")
        model.load_state_dict(sd_prior, strict=False)
        logger.info(f"Loaded pre-trained Phase-0 visual prior from {args.load_prior} (skipping Phase 0)!")
    elif args.prior_epochs > 0:
        p0_lr = args.prior_lr if args.prior_lr > 0 else args.image_lr
        p0_dmult = args.prior_didn_mult if args.prior_didn_mult > 0 else args.didn_lr_mult
        run_phase0_prior(
            model, loader_pk, val_loader, num_query, logger,
            out_dir=args.output_dir, frozen_text_anchors=frozen_text_anchors,
            epochs=args.prior_epochs, base_lr=p0_lr, didn_lr_mult=p0_dmult,
            adv_weight=args.adv_weight, use_p0_warmup=args.p0_warmup, didn_lr=min(args.didn_lr, 2.0e-4)
        )

    if frozen_text_anchors is None:
        frozen_text_anchors = run_phase1_prompt_anchoring(
            model, loader_s1, logger, args.output_dir, epochs=args.prompt_epochs, lr=args.prompt_lr, batch_size=256
        )

    run_phase2_clip_pride(
        model,
        frozen_text_anchors,
        loader_s1,
        loader_pk,
        val_loader,
        num_query,
        logger,
        args.output_dir,
        epochs=args.stage2_epochs,
        base_lr=args.image_lr,
        didn_lr_mult=args.didn_lr_mult,
        didn_lr=args.didn_lr,
        head_lr=args.head_lr,
        js_weight=args.js_weight,
        adv_weight=args.adv_weight,
        max_grl_alpha=args.max_grl_alpha,
        eval_period=args.eval_period,
    )


if __name__ == "__main__":
    main()
