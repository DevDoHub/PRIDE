# encoding: utf-8
"""
ConflictLogger: 度量训练过程中跨域梯度冲突动态

核心问题: multi-domain DG 的成功来自 "conflict resolution" 还是 "persistent conflict"?

测量对象:
  - 每个 domain batch backward 后 snapshot backbone 梯度
  - 每 N 个 domain cycle 计算 pairwise inter-domain cosine similarity
  - 记录 epoch trajectory: cosine vs epoch，与 mAP 时间对齐后分析

使用方式:
  1. 在 backward 后（unscale 后、optimizer.step 前）调用 logger.after_backward(domain_id, epoch)
  2. 每个 eval epoch 调用 logger.after_eval(epoch, mAP) 记录 mAP
  3. 训练结束后调用 logger.save(path) 保存数据；logger.print_summary(epoch) 打印当前状态

注意:
  - 只 snapshot backbone (base + base_agg) 的梯度，不包含 head/BN
  - backbone 被冻结的前 500 iter 期间，grad=None，自动跳过
  - MetaDomainSampler 是 round-robin，domain 顺序稳定: 0,1,2,0,1,2,...
"""

import logging
import os
import json
from collections import defaultdict

import torch
import torch.nn.functional as F

logger = logging.getLogger("reid_baseline.conflict")


class ConflictLogger:
    def __init__(self, model, num_domains=3, log_every_n_cycles=30, backbone_keywords=None):
        """
        Args:
            model: 训练中的 nn.Module
            num_domains: 域数量（MetaDomainSampler 的 num_domains）
            log_every_n_cycles: 每 N 个完整 domain cycle 计算一次 cosine 并记录
                                3 domains, 每个 epoch ~85 cycles (255 batches / 3)
                                log_every_n_cycles=30 → 每 epoch 约记录 2~3 次
            backbone_keywords: 用于筛选 backbone 参数的名称关键词列表
                               默认: ['base.', 'base_agg.']
        """
        self.model = model
        self.num_domains = num_domains
        self.log_every_n_cycles = log_every_n_cycles
        self.backbone_keywords = backbone_keywords or ['base.', 'base_agg.']

        # 每个 domain 的最新梯度向量
        self.domain_grads = {}  # domain_id (int) -> 1D Tensor

        # 当前 cycle 中已记录过的 domain 集合
        self.current_cycle_domains = set()

        # 全局 cycle 计数
        self.cycle_count = 0

        # 历史记录列表，每条: dict
        self.conflict_history = []   # {epoch, cycle, iter_in_epoch, cosines, mean_cos, conflict_level}
        self.eval_history = []       # {epoch, mAP}

        # 统计: 跳过次数 (backbone frozen 阶段)
        self._skipped = 0
        self._total_calls = 0

    # ------------------------------------------------------------------ #
    # 核心 API                                                             #
    # ------------------------------------------------------------------ #

    def after_backward(self, domain_id: int, epoch: int, iter_in_epoch: int = 0):
        """
        在 backward 后（FP16 unscale 后）、optimizer.step() 前调用。

        Args:
            domain_id: 当前 batch 的域 ID（取 domain_label[0].item()）
            epoch: 当前 epoch（1-indexed）
            iter_in_epoch: 当前 epoch 内的 iteration（用于精细对齐）
        """
        self._total_calls += 1

        # 1. Snapshot backbone gradient
        g = self._get_backbone_grad_vector()
        if g is None:
            # backbone 被冻结 or 没有梯度，跳过
            self._skipped += 1
            return

        self.domain_grads[domain_id] = g

        # 2. 检测是否完成一个 domain cycle
        self.current_cycle_domains.add(domain_id)
        if len(self.current_cycle_domains) == self.num_domains:
            self.cycle_count += 1
            self.current_cycle_domains = set()

            # 3. 每 N 个 cycle 计算并记录
            if self.cycle_count % self.log_every_n_cycles == 0:
                self._compute_and_record(epoch, iter_in_epoch)

    def after_eval(self, epoch: int, mAP: float):
        """每次 validation 后记录 mAP，用于与 conflict 曲线时间对齐"""
        self.eval_history.append({'epoch': epoch, 'mAP': mAP})
        logger.info(
            f"[ConflictLogger] Epoch {epoch} mAP={mAP:.4f} | "
            f"cycles={self.cycle_count} | "
            f"skipped_iters={self._skipped}/{self._total_calls}"
        )
        if self.conflict_history:
            recent = [h for h in self.conflict_history if h['epoch'] == epoch]
            if recent:
                mc = sum(h['mean_cos'] for h in recent) / len(recent)
                logger.info(
                    f"[ConflictLogger] Epoch {epoch} mean_inter_domain_cosine={mc:.4f} "
                    f"(avg over {len(recent)} records this epoch)"
                )

    def print_summary(self, epoch: int):
        """打印当前 conflict 状态（供每 epoch 结束时调用）"""
        epoch_records = [h for h in self.conflict_history if h['epoch'] == epoch]
        if not epoch_records:
            return
        mean_cos_values = [h['mean_cos'] for h in epoch_records]
        avg = sum(mean_cos_values) / len(mean_cos_values)
        mn = min(mean_cos_values)
        mx = max(mean_cos_values)
        # conflict = -cosine: 负 cosine 表示梯度方向相反（强冲突）
        conflict = -avg
        logger.info(
            f"[ConflictLogger] Epoch {epoch} "
            f"inter-domain cosine: avg={avg:.4f} min={mn:.4f} max={mx:.4f} | "
            f"conflict_level={conflict:.4f}"
        )
        # 打印各 pair 的平均 cosine
        pair_sums = defaultdict(list)
        for h in epoch_records:
            for pair, cos in h['cosines'].items():
                pair_sums[pair].append(cos)
        for pair, vals in sorted(pair_sums.items()):
            logger.info(f"  {pair}: avg_cos={sum(vals)/len(vals):.4f}")

    def save(self, output_dir: str):
        """保存所有历史数据为 JSON"""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'conflict_dynamics.json')
        data = {
            'conflict_history': self.conflict_history,
            'eval_history': self.eval_history,
            'num_domains': self.num_domains,
            'log_every_n_cycles': self.log_every_n_cycles,
            'total_cycles': self.cycle_count,
            'skipped_iters': self._skipped,
            'total_backward_calls': self._total_calls,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"[ConflictLogger] Saved conflict dynamics to {path}")
        return path

    # ------------------------------------------------------------------ #
    # 内部方法                                                             #
    # ------------------------------------------------------------------ #

    def _get_backbone_grad_vector(self):
        """
        收集 backbone 参数梯度为一个 flat float32 向量。
        只取 backbone（base/base_agg）中 grad 不为 None 的参数。
        返回 None 如果所有 backbone grad 都是 None（冻结阶段）。
        """
        actual_model = self.model.module if hasattr(self.model, 'module') else self.model
        grads = []
        for name, param in actual_model.named_parameters():
            # 只要 backbone 参数
            if not any(kw in name for kw in self.backbone_keywords):
                continue
            if param.grad is None:
                continue
            # 转 float32（防止 FP16 grad 溢出），flatten
            grads.append(param.grad.data.float().view(-1).detach().clone())

        if not grads:
            return None
        return torch.cat(grads)  # shape: (D,)

    def _compute_and_record(self, epoch: int, iter_in_epoch: int):
        """计算所有 domain pair 的梯度 cosine 相似度并记录"""
        domains = sorted(self.domain_grads.keys())
        if len(domains) < 2:
            return

        cosines = {}
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                d_i, d_j = domains[i], domains[j]
                g_i = self.domain_grads[d_i]
                g_j = self.domain_grads[d_j]
                # cosine similarity: 范围 [-1, 1]
                # 正值 → 梯度方向相似（无冲突）
                # 负值 → 梯度方向相反（强冲突）
                cos = F.cosine_similarity(
                    g_i.unsqueeze(0), g_j.unsqueeze(0)
                ).item()
                cosines[f'd{d_i}_d{d_j}'] = round(cos, 6)

        mean_cos = sum(cosines.values()) / len(cosines)
        conflict_level = -mean_cos  # 方便理解：conflict 越强越大

        record = {
            'epoch': epoch,
            'cycle': self.cycle_count,
            'iter_in_epoch': iter_in_epoch,
            'cosines': cosines,
            'mean_cos': round(mean_cos, 6),
            'conflict_level': round(conflict_level, 6),
        }
        self.conflict_history.append(record)

        # 简短 log（每次记录都打印，量不多）
        pairs_str = " | ".join(f"{k}={v:.4f}" for k, v in cosines.items())
        logger.info(
            f"[Conflict] ep={epoch} cycle={self.cycle_count} "
            f"mean_cos={mean_cos:.4f} conflict={conflict_level:.4f} | {pairs_str}"
        )
