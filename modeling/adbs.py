# encoding: utf-8
"""
Domain Suppression Modules
===========================

AdaptiveDomainBiasStripper (ADBS v1)  ← 用于 block 输出之后 (layer4[0/1])
  减去域条件 EMA 均值，需要 domain_labels (训练时)。
  适合 layer4[0/1] 输出处: 域信号尚未在最终 block 被 ReLU 集中。

ChannelIN (ADBS v2 / CIN)  ← 用于 block 内部 BN→ReLU 之间
  通道选择性 IN 混合，无需 domain_labels，train/test 行为一致。
  适合两个关键插入点:
    ① bn1 → relu1: conv1 把 etaD 从 0.35 推到 0.69，这批"暗通道"正是 relu1 要清零的；
                    IN 先剥离域方差，relu1 就只门控真正低信号通道，不误杀 ID 激活。
    ② A  → final_relu: 残差对消后 etaD_m 降到 0.22，是 block 内域信号最低点；
                    IN 混合在这里再压一次，让 final_relu 进一步把 MX→IR 转换。

  公式:
    g  = sigmoid(gate_logit)         ∈ (0,1)^K   [初始 sigmoid(-6)≈0.0025]
    x_clean_c = (1-g_c)*x_c + g_c*IN(x_c)
  其中 IN 对空间 H×W 做归一化，去掉 per-instance per-channel 的空间偏置，
  保留空间相对结构 (ID 的位置/形状信息不被破坏)。

  优势:
  ✓ 无需域标签，推理时和训练时完全一致
  ✓ 无 EMA 原型噪声
  ✓ gate=0 → 完全等价于原始 BN，不破坏预训练性能
  ✓ ID loss 梯度自动驱动 gate 开放 (只有域信号损害 ID 时 gate 才被迫打开)
  ✓ 可叠加在 ADBS v1 之上，互不干扰

inject_cin_to_block(block, ...)  ← 工具函数，向已有 Bottleneck 注入 ChannelIN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveDomainBiasStripper(nn.Module):
    """
    域偏置自适应剥离器 (ADBS)

    Args:
        mixed_ch_indices: Mixed 通道下标列表（按 F_dom 降序）
        num_domains:      域数 (默认 3)
        momentum:         EMA 动量，控制原型更新速度 (默认 0.01)
    """

    def __init__(
        self,
        mixed_ch_indices: list,
        num_domains: int = 3,
        momentum: float = 0.01,
    ):
        super().__init__()
        K = len(mixed_ch_indices)
        self.K = K
        self.num_domains = num_domains
        self.momentum = momentum

        # ── Buffers ──────────────────────────────────────────────────────────
        self.register_buffer(
            'ch_indices', torch.tensor(mixed_ch_indices, dtype=torch.long)
        )
        # 各域 EMA 原型 μ_d: (D, K)，非可训练，通过 EMA 更新
        self.register_buffer('domain_prototypes', torch.zeros(num_domains, K))
        # 初始化计数（0 = 未初始化，不做减除）
        self.register_buffer('domain_counts', torch.zeros(num_domains))

        # ── 可学习参数 ────────────────────────────────────────────────────────
        # gate_logit: sigmoid(gate_logit) ∈ (0,1)^K
        # 初始化为 -3 → sigmoid(-3) ≈ 0.047 ≈ 近零，几乎不减除
        # 随训练逐步被 ID loss 梯度驱动到更大值
        self.gate_logit = nn.Parameter(torch.full((K,), -3.0))

    # ── 原型更新 ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _update_prototypes(self, ch_gap: torch.Tensor, domain_labels: torch.Tensor):
        """
        用当前 batch 的 GAP 特征做 EMA 更新域原型（不参与梯度计算）

        Args:
            ch_gap:        (B, K) Mixed 通道的 GAP 特征
            domain_labels: (B,) 域标签 (int, 0..D-1)
        """
        for d in range(self.num_domains):
            mask = (domain_labels == d)
            if mask.sum() >= 1:
                d_mean = ch_gap[mask].float().mean(dim=0)  # (K,)
                if self.domain_counts[d] == 0:
                    self.domain_prototypes[d].copy_(d_mean)
                else:
                    self.domain_prototypes[d].mul_(1 - self.momentum).add_(
                        d_mean * self.momentum
                    )
                self.domain_counts[d] += 1

    # ── 前向传播 ──────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor, domain_labels=None) -> torch.Tensor:
        """
        Args:
            x:             (B, C, H, W) block 输出 feature map
            domain_labels: (B,) 训练时传入，推理时为 None

        Returns:
            out: (B, C, H, W)，Mixed 通道已减去域偏置
        """
        ch_idx = self.ch_indices                          # (K,)
        ch_feats = x[:, ch_idx, :, :]                    # (B, K, H, W)
        ch_gap = ch_feats.mean(dim=(2, 3))               # (B, K) GAP

        gate = torch.sigmoid(self.gate_logit).to(x.dtype)  # 匹配输入 dtype（支持 FP16）

        # 检查原型是否已初始化
        proto_ready = (self.domain_counts.min() > 0)

        if not proto_ready:
            # 原型未初始化（前几个 batch），先积累后再减
            if self.training and domain_labels is not None:
                self._update_prototypes(ch_gap.detach(), domain_labels)
            return x  # 不做修改

        if self.training and domain_labels is not None:
            # ── 训练: 用已知 domain_labels 取精确原型 ────────────────────────
            # 先用旧原型减除，再更新（避免 self-feeding）
            domain_mean = self.domain_prototypes[domain_labels].to(x.dtype)  # (B, K)
            # 更新 EMA 原型（用未减除的原始 GAP）
            self._update_prototypes(ch_gap.detach(), domain_labels)
        else:
            # ── 推理: 软最近邻分配 ────────────────────────────────────────────
            P = self.domain_prototypes.to(x.dtype)  # (D, K)
            # L2 距离: (B, D)
            ch_f = ch_gap.float()
            P_f = P.float()
            ch_norm = (ch_f ** 2).sum(dim=1, keepdim=True)    # (B, 1)
            P_norm = (P_f ** 2).sum(dim=1).unsqueeze(0)       # (1, D)
            cross = ch_f @ P_f.T                               # (B, D)
            dists = (ch_norm + P_norm - 2 * cross).clamp(min=0)  # (B, D)
            # 温度 = sqrt(K) 使得软分配不过于尖锐
            soft = F.softmax(-dists / (self.K ** 0.5), dim=1).to(x.dtype)  # (B, D)
            domain_mean = soft @ P  # (B, K)

        # ── 减去门控域均值 ─────────────────────────────────────────────────────
        strip = gate.unsqueeze(0) * domain_mean  # (B, K)
        out = x.clone()
        out[:, ch_idx, :, :] = ch_feats - strip.unsqueeze(-1).unsqueeze(-1)
        return out

    def extra_repr(self) -> str:
        gate_mean = torch.sigmoid(self.gate_logit).mean().item()
        return (
            f'K={self.K}, num_domains={self.num_domains}, '
            f'momentum={self.momentum}, gate_mean={gate_mean:.3f}'
        )


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def load_mixed_channel_indices(csv_path: str, n_top: int = 256) -> list:
    """从分析 CSV 中加载 top-n Mixed 通道下标（按 F_dom 降序）"""
    import pandas as pd
    df = pd.read_csv(csv_path)
    mixed = df[df['quadrant'] == 'Mixed'].nlargest(n_top, 'F_dom')
    return mixed['ch'].tolist()


# ════════════════════════════════════════════════════════════════════════════
# ADBS v2: ChannelIN — 通道选择性 IN 混合
# ════════════════════════════════════════════════════════════════════════════

class ChannelIN(nn.Module):
    """
    通道选择性 InstanceNorm 混合 (Channel-Selective IN Blending)

    对指定"域通道" (MX 通道, 按 F_dom 排序选 top-K) 执行:
        g    = sigmoid(gate_logit)                  ∈ (0,1)^K
        x_c_clean = (1 - g_c) * x_c + g_c * IN(x_c)
    其余通道原样通过。

    IN 含义:
      F.instance_norm 对每个 (batch, channel) 独立在 H×W 上做零均值单位方差归一化,
      再用可学习 γ_c/β_c 重新缩放。这会去掉每张图在该通道上的空间偏置
      (domain-correlated mean/std)，但空间相对结构 (身份的轮廓/纹理模式) 保留。

    插入位置 (见 inject_cin_to_block):
      ① 'bn1' → relu1: conv1 把 etaD 从 0.35 推到 0.69,
            relu1 本要清零这批域暗通道; IN 先让通道归 0 域偏, relu1 只门控真低值.
      ② 'A'  → final_relu: 残差对消后 etaD_m=0.22 (最低点),
            IN 在此再抑制一次, final_relu 进一步将 MX 转 IR.

    Args:
        ch_indices : MX 通道下标列表 (在当前空间 C 的下标)
        gate_init  : gate_logit 初始值; sigmoid(-6)≈0.0025 → 近恒等
    """

    def __init__(self, ch_indices: list, gate_init: float = -6.0):
        super().__init__()
        K = len(ch_indices)
        self.K = K
        self.register_buffer('ch_indices', torch.tensor(ch_indices, dtype=torch.long))
        # IN affine: 每个选中通道一组 (γ_c, β_c), 初始为 (1, 0)
        self.in_weight = nn.Parameter(torch.ones(K))
        self.in_bias   = nn.Parameter(torch.zeros(K))
        # gate: sigmoid(-6) ≈ 0.0025 → 几乎不改变激活, 由 ID loss 梯度驱动
        self.gate_logit = nn.Parameter(torch.full((K,), gate_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)  — BN 输出 (插在 BN 与 ReLU 之间)
        Returns:
            out: (B, C, H, W)  — 选中通道已做 IN 混合, 其余不变
        """
        idx = self.ch_indices                      # (K,)
        xc  = x[:, idx, :, :]                     # (B, K, H, W)

        # IN: 对每个 (b, k) 在 H×W 上独立归一化, 再用 in_weight/in_bias 缩放
        w = self.in_weight.to(x.dtype)             # (K,)
        b = self.in_bias.to(x.dtype)               # (K,)
        # F.instance_norm(input=(B,K,H,W), weight=(K,), bias=(K,))
        # → 每个 (b, k) 独立用其 H×W 均值/方差归一化, 然后 * w[k] + b[k]
        xc_in = F.instance_norm(xc, weight=w, bias=b, eps=1e-5)  # (B, K, H, W)

        # 可学习混合门控
        gate = torch.sigmoid(self.gate_logit).to(x.dtype).view(1, self.K, 1, 1)
        xc_blended = (1.0 - gate) * xc + gate * xc_in

        # 写回 (clone 保持原始 tensor 不变, 避免 inplace 影响 autograd)
        out = x.clone()
        out[:, idx, :, :] = xc_blended
        return out

    def extra_repr(self) -> str:
        gate_mean = torch.sigmoid(self.gate_logit).mean().item()
        return f'K={self.K}, gate_mean={gate_mean:.4f}'


def inject_cin_to_block(
    block,
    bn1_indices=None,
    A_indices=None,
    gate_init: float = -6.0,
):
    """
    向已有 Bottleneck block 注入 ChannelIN 模块。
    调用后 block.forward 会在指定点调用对应的 ChannelIN。

    Args:
        block        : Bottleneck 实例 (baseline_v2_dch.Bottleneck)
        bn1_indices  : 在 bn1→relu1 处插入的通道下标列表 (512-ch 空间)
        A_indices    : 在 A→final_relu 处插入的通道下标列表 (2048-ch 空间)
        gate_init    : gate_logit 初始值

    注意: Bottleneck.forward 需要在 bn1 后和 residual add 后各插入一个 getattr 检查.
    见 baseline_v2_dch.Bottleneck.forward 中对 'cin_bn1' / 'cin_A' 的处理.
    """
    if bn1_indices is not None and len(bn1_indices) > 0:
        block.add_module('cin_bn1', ChannelIN(bn1_indices, gate_init=gate_init))
    if A_indices is not None and len(A_indices) > 0:
        block.add_module('cin_A', ChannelIN(A_indices, gate_init=gate_init))


# =====================================================================
# DomainSubspaceProjector (DSP)
# =====================================================================
# Between-sample 域子空间投影器
#
# 诊断结论 (见 analysis_data/norm_disc_cin_l4b3):
#   - 域 = 低秩 (≤4维) between-sample 子空间 (域均值差方向 span{μ_d - μ})
#   - ID = 高秩, 与域子空间几乎正交
#   - IN/ChannelIN 是 within-sample 操作, 够不到 between-sample 域子空间
#   - post-hoc 投影伤 mAP (下游依赖 bn1 的域相关方差), 必须端到端训练
#
# 设计:
#   1. 对 bn1 输出 (B,C,H,W) 做 GAP → (B,C) 逐图特征向量
#   2. 估计 batch 内的域方向: 用可训练基矩阵 Q (C, rank) 参数化
#      Q 通过 between-sample 对比学习自动对齐到域子空间
#   3. 投影: x_proj = x - x @ Q @ Q^T  (正交补投影)
#   4. gate 控制投影强度: out = (1-g)*x + g*x_proj
#      gate 初始 ≈ 0 (不破坏预训练), 由梯度推动
#   5. 通道选择性: 只对域信号强的 top-K 通道做投影
#
# Label-free 策略:
#   Q 不用域标签. 它通过 batch 内 between-sample 结构自动学习:
#   - 域是少簇(4), ID 是多簇(上千) → 域方向在 batch 均值差中系统性出现
#   - Q 的学习信号来自 ID loss: 投影掉域方向后 ID 检索应更好
#   - 辅助正则: batch 内协方差的主成分应被 Q 捕获 (域是低秩主成分)

class DomainSubspaceProjector(nn.Module):
    """
    域子空间投影器 v3 (在线 SVD + 通道自适应门控)

    两个互补机制:

    机制 A — 在线 SVD 域方向投影 loss:
      1. batch GAP → f (B,C)
      2. 域均值差 diff = μ_d - μ  (D, C)  → SVD → Q (C, rank)  [stop_grad]
      3. Q 的每列是一个域主方向; |Q[c,k]| 大 = 通道 c 对域方向 k 贡献大
      4. proj = f @ Q  (B, rank)  ← 特征在域方向上的投影
      5. loss_proj = |proj|.mean()  ← 推动特征偏离域子空间 (可微, 梯度过 f 反传)

    机制 B — MLP 门控 (预计算 eta_dom/eta_id + per-channel mean/std):
      1. 预热阶段: 用大量数据 (每域 6000 张) 计算 per-channel eta_dom, eta_id, mean, std
         存为 buffer (不随 batch 抖动)
      2. 门控输入: [mean_c, std_c, eta_dom_c, eta_id_c] (4 维 per channel)
      3. gate = MLP(4 → 16 → 1) → sigmoid  (可学习, 由 ID loss 驱动)
      4. out = x * gate  (逐通道门控)
    """

    def __init__(self, num_features, rank=4, gate_init=-3.0, gate2_init=-4.0, top_k=0,
                 num_domains=4, grl_alpha=1.0, svd_momentum=0.999, gate_temp=4.0,
                 svd_update_interval=50):
        super().__init__()
        self.C = num_features
        self.rank = min(rank, num_features)
        self.top_k = top_k
        self.num_domains = num_domains
        self.svd_momentum = svd_momentum
        self.svd_update_interval = svd_update_interval  # 每 N 个 batch 才更新一次 SVD
        self.gate_temp = gate_temp  # sigmoid 温度, 越大越尖锐

        # ── 机制 A: 在线 SVD 域方向 ──────────────────────────────────
        # Q 不是可训练参数, 而是从数据在线 SVD 估计 (stop_gradient)
        # 用 EMA 平滑 Q 的方向, 防止 batch 间抖动
        Q_init = torch.randn(num_features, self.rank) * 0.01
        Q_orth, _ = torch.linalg.qr(Q_init)
        self.register_buffer('Q_ema', Q_orth)          # (C, rank) 在线域方向
        self.register_buffer('svd_update_count', torch.tensor(0, dtype=torch.long))
        # 奇异值: 各域主方向的强度, 用于加权投影 loss (强方向多抑制)
        self.register_buffer('Q_singular', torch.ones(self.rank))
        # forward 计数器: 控制在线 SVD 更新频率
        self.register_buffer('forward_count', torch.tensor(0, dtype=torch.long))

        # ── 机制 B: 逐样本逐通道统计量 + 预计算绝对信号 + MLP 门控 ───
        # 类似 DIDN: 每个样本的 per-channel mu/var 作为门控输入 (动态)
        # + 预计算的 sigma_b_dom / sigma_b_id (绝对信号, GAP 单位) 作为门控输入 (静态)
        #
        # sigma_b_dom = sqrt(SS_between_domain / (K-1))   ← 绝对域信号 (GAP 单位)
        # sigma_b_id  = sqrt(SS_between_pid / df_b_id)     ← 绝对 ID 信号 (去单图PID)
        #
        # 门控输入 (per-sample per-channel): [mu, var, sigma_b_dom, sigma_b_id] (B, C, 4)
        # 门控输出: w = sigmoid(MLP(input)) (B, C, 1, 1) -> out = x * w
        self.eta_momentum = 0.999  # EMA 动量
        self.register_buffer('ema_ss_between', torch.zeros(num_features))   # (C,) 域间 SS (raw, for sigma_b_dom)
        self.register_buffer('ema_ss_within',  torch.zeros(num_features))   # (C,) 域内 SS (raw, for monitoring)
        self.register_buffer('sigma_b_dom_buf', torch.zeros(num_features))  # (C,) 预计算/EMA 绝对域信号
        self.register_buffer('sigma_b_id_buf',  torch.zeros(num_features))  # (C,) 预计算/EMA 绝对 ID 信号
        self.register_buffer('sigma_ready',     torch.tensor(0, dtype=torch.long))  # 0=未初始化

        # MLP 门控: 输入 [mu, var, sigma_b_dom, sigma_b_id] (4维 per channel) -> 16 -> 1 -> sigmoid
        # 逐通道共享 MLP: 每个通道独立看自己的 4 维统计量, 输出 1 个门控值
        # 初始化最后一层 bias=0 -> sigmoid(0)=0.5 (中性起点)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].bias)
        nn.init.normal_(self.gate_mlp[-1].weight, mean=0.0, std=0.01)

        # 通道贡献度: 从 Q_ema 计算, 用于日志
        self.register_buffer('ch_contrib', torch.ones(num_features))

        self._aux = None
        self._bypass = False   # 预热时设 True: forward 直接返回 x, 不做门控/投影

    @torch.no_grad()
    def warmup_eta(self, feats, domain_labels, pids=None, num_per_domain=6000):
        """用大量数据预计算 per-channel sigma_b_dom / sigma_b_id (绝对信号, GAP 单位).

        与 run_all_blocks.py 口径一致:
          sigma_b_dom = sqrt(SS_between_domain / (K-1))   ← 绝对域信号
          sigma_b_id  = sqrt(SS_between_pid / df_b_id)     ← 绝对 ID 信号 (去单图PID)

        每域等量采样 (最多 num_per_domain 张), 避免大域偏差.
        调用后 sigma_ready=1, 后续 forward 会继续 EMA 在线更新 sigma_b_dom.

        Args:
            feats:            (N, C) GAP 特征 (CPU 或 GPU)
            domain_labels:    (N,) 域标签
            pids:             (N,) 行人ID (用于 sigma_b_id 计算)
            num_per_domain:   每域最多采样数 (默认 6000)
        """
        feats = feats.float()
        N, C = feats.shape
        unique_doms = domain_labels.unique()
        K = len(unique_doms)
        if K < 2:
            return

        # ── 按域等量采样 (避免大域偏差) ──────────────────────────────
        domain_feats = {}
        domain_pids = {}
        for d in unique_doms:
            mask = (domain_labels == d)
            n_d = mask.sum()
            if n_d < 2:
                continue
            feats_d = feats[mask]
            pids_d = pids[mask] if pids is not None else None
            if n_d > num_per_domain:
                perm = torch.randperm(n_d)[:num_per_domain]
                feats_d = feats_d[perm]
                if pids_d is not None:
                    pids_d = pids_d[perm]
                n_d = num_per_domain
            domain_feats[d] = feats_d
            if pids_d is not None:
                domain_pids[d] = pids_d

        # 拼接平衡后的全部特征
        balanced_feats = torch.cat(list(domain_feats.values()), dim=0)
        N_bal = balanced_feats.shape[0]

        # ── sigma_b_dom: sqrt(SS_between_domain / (K-1)) ────────────
        global_mu = balanced_feats.mean(0)  # (C,) 等量采样全局均值
        ss_between = torch.zeros(C, device=feats.device, dtype=feats.dtype)
        ss_within  = torch.zeros(C, device=feats.device, dtype=feats.dtype)
        for d, feats_d in domain_feats.items():
            n_d = feats_d.shape[0]
            mu_d = feats_d.mean(0)
            ss_between += n_d * (mu_d - global_mu) ** 2
            ss_within  += ((feats_d - mu_d) ** 2).sum(0)

        sigma_b_dom = torch.sqrt(torch.clamp(ss_between / max(K - 1, 1), min=0.0))

        # ── sigma_b_id: sqrt(SS_between_pid / df_b_id), 去单图PID ────
        if pids is not None and len(domain_pids) > 0:
            total_ss_b_id = torch.zeros(C, device=feats.device, dtype=feats.dtype)
            total_df_b_id = 0
            for d in domain_feats:
                feats_d = domain_feats[d]
                pids_d = domain_pids.get(d)
                if pids_d is None:
                    continue
                uniq, cnt = pids_d.unique(return_counts=True)
                valid = uniq[cnt >= 2]  # 去单图PID
                if len(valid) < 2:
                    continue
                keep = torch.isin(pids_d, valid)
                fd2, pd2 = feats_d[keep], pids_d[keep]
                grand_d = fd2.mean(0)
                ss_b_id = torch.zeros(C, device=feats.device, dtype=feats.dtype)
                for c in valid:
                    cm = (pd2 == c)
                    gm = fd2[cm].mean(0)
                    ss_b_id += cm.sum() * (gm - grand_d) ** 2
                total_ss_b_id += ss_b_id
                total_df_b_id += len(valid) - 1
            if total_df_b_id > 0:
                sigma_b_id = torch.sqrt(torch.clamp(total_ss_b_id / total_df_b_id, min=0.0))
            else:
                sigma_b_id = torch.zeros(C, device=feats.device)
        else:
            sigma_b_id = torch.zeros(C, device=feats.device)

        # ── 写入 buffer (直接覆盖, 作为初始值) ───────────────────────
        self.ema_ss_between.copy_(ss_between.to(self.ema_ss_between.dtype))
        self.ema_ss_within.copy_(ss_within.to(self.ema_ss_within.dtype))
        self.sigma_b_dom_buf.copy_(sigma_b_dom.to(self.sigma_b_dom_buf.dtype))
        self.sigma_b_id_buf.copy_(sigma_b_id.to(self.sigma_b_id_buf.dtype))
        self.sigma_ready.fill_(1)

        print(f"  sigma_b_dom: mean={sigma_b_dom.mean():.4f}, max={sigma_b_dom.max():.4f}")
        print(f"  sigma_b_id:  mean={sigma_b_id.mean():.4f}, max={sigma_b_id.max():.4f}")
        print(f"  等量采样/域={min(f.shape[0] for f in domain_feats.values())}, "
              f"平衡总数={N_bal}")

    @torch.no_grad()
    def _update_eta_online(self, f, domain_labels):
        """每个 batch 用 EMA 累积 SS_between/SS_within, 更新 sigma_b_dom / sigma_b_id.

        与 warmup_eta 口径一致, 但用当前 batch 的 (B, C) 特征增量更新 EMA.
        sigma_b_dom 从 EMA 累积的 SS_between 实时计算.
        sigma_b_id 用 PID 标签算 (去单图PID), EMA 更新.

        Args:
            f:             (B, C) GAP 特征 (已 detach)
            domain_labels: (B,) 域标签
        """
        B, C = f.shape
        unique_doms = domain_labels.unique()
        K = len(unique_doms)
        if K < 2:
            return

        # ── 当前 batch 的 SS_between / SS_within (域) ────────────────
        global_mu = f.mean(0)  # (C,)
        ss_b = torch.zeros(C, device=f.device, dtype=f.dtype)
        ss_w = torch.zeros(C, device=f.device, dtype=f.dtype)
        for d in unique_doms:
            mask = (domain_labels == d)
            n_d = mask.sum()
            if n_d < 2:
                continue
            mu_d = f[mask].mean(0)
            ss_b += n_d * (mu_d - global_mu) ** 2
            ss_w += ((f[mask] - mu_d) ** 2).sum(0)

        # ── EMA 累积 (域统计量) ──────────────────────────────────────
        m = self.eta_momentum
        if self.sigma_ready > 0:
            self.ema_ss_between.mul_(m).add_(ss_b.to(self.ema_ss_between.dtype) * (1 - m))
            self.ema_ss_within.mul_(m).add_(ss_w.to(self.ema_ss_within.dtype) * (1 - m))
            # 从 EMA SS 实时计算 sigma_b_dom
            sigma_b_dom_new = torch.sqrt(
                torch.clamp(self.ema_ss_between / max(K - 1, 1), min=0.0)
            )
            self.sigma_b_dom_buf.copy_(sigma_b_dom_new.to(self.sigma_b_dom_buf.dtype))
        else:
            self.ema_ss_between.copy_(ss_b)
            self.ema_ss_within.copy_(ss_w)
            sigma_b_dom_new = torch.sqrt(torch.clamp(ss_b / max(K - 1, 1), min=0.0))
            self.sigma_b_dom_buf.copy_(sigma_b_dom_new.to(self.sigma_b_dom_buf.dtype))
            self.sigma_ready.fill_(1)

        # ── sigma_b_id: 用 PID 标签算 (去单图PID), EMA 更新 ──────────
        pids = getattr(self, '_pids', None)
        if pids is not None and pids.shape[0] == f.shape[0]:
            total_ss_b_id = torch.zeros(C, device=f.device, dtype=f.dtype)
            total_df_b_id = 0
            for d in unique_doms:
                mask = (domain_labels == d)
                fd, pd = f[mask], pids[mask]
                uniq, cnt = pd.unique(return_counts=True)
                valid = uniq[cnt >= 2]  # 去单图PID
                if len(valid) < 2:
                    continue
                keep = torch.isin(pd, valid)
                fd2, pd2 = fd[keep], pd[keep]
                grand_d = fd2.mean(0)
                ss_b_id = torch.zeros(C, device=f.device, dtype=f.dtype)
                for c in valid:
                    cm = (pd2 == c)
                    gm = fd2[cm].mean(0)
                    ss_b_id += cm.sum() * (gm - grand_d) ** 2
                total_ss_b_id += ss_b_id
                total_df_b_id += len(valid) - 1
            if total_df_b_id > 0:
                sigma_b_id_batch = torch.sqrt(
                    torch.clamp(total_ss_b_id / total_df_b_id, min=0.0)
                )
                if self.sigma_ready > 0:
                    self.sigma_b_id_buf.mul_(m).add_(
                        sigma_b_id_batch.to(self.sigma_b_id_buf.dtype) * (1 - m)
                    )
                else:
                    self.sigma_b_id_buf.copy_(sigma_b_id_batch)

    def set_channel_mask(self, mask):
        """兼容接口 (v3 不用 ch_mask, 但保留兼容)"""
        pass

    @torch.no_grad()
    def _update_svd_direction(self, f):
        """从 batch GAP 特征在线估计域方向 (需要 domain_labels).

        Args:
            f: (B, C) GAP 特征
        注: domain_labels 通过 self._domain_labels 传入 (forward 前设置)
        """
        domain_labels = getattr(self, '_domain_labels', None)
        if domain_labels is None:
            return

        unique_doms = domain_labels.unique()
        D = len(unique_doms)
        if D < 2:
            return

        C = f.shape[1]
        domain_means = torch.zeros(D, C, device=f.device, dtype=f.dtype)
        for i, d in enumerate(unique_doms):
            mask = (domain_labels == d)
            if mask.sum() >= 1:
                domain_means[i] = f[mask].mean(0)

        global_mean = f.mean(0)
        diff = domain_means - global_mean  # (D, C)

        # SVD: diff = U @ S @ Vt, 取 Vt[:rank] 的转置作为域方向
        try:
            U, S, Vt = torch.linalg.svd(diff, full_matrices=False)
        except Exception:
            return

        rank = min(self.rank, D - 1, C)
        if rank < 1:
            return
        Q_new = Vt[:rank].t()  # (C, rank)

        # 补齐到 self.rank 列 (如果 D-1 < rank)
        if Q_new.shape[1] < self.rank:
            pad = torch.zeros(C, self.rank - Q_new.shape[1],
                              device=f.device, dtype=f.dtype)
            Q_new = torch.cat([Q_new, pad], dim=1)

        # EMA 更新 Q_ema 方向
        Q_new_orth = self._orthogonalize(Q_new)
        # 余弦相似度对齐符号 (防止 EMA 方向翻转)
        cos_sim = (self.Q_ema * Q_new_orth).sum(0, keepdim=True)
        Q_new_orth = torch.where(cos_sim < 0, -Q_new_orth, Q_new_orth)

        momentum = self.svd_momentum
        Q_blend = momentum * self.Q_ema + (1 - momentum) * Q_new_orth
        self.Q_ema.copy_(self._orthogonalize(Q_blend))
        self.svd_update_count += 1

        # 更新通道贡献度: |Q_ema[c, :]| 的 L2 范数
        self.ch_contrib.copy_(self.Q_ema.norm(dim=1))
        # 更新奇异值: 归一化到均值=1, 用于加权投影 loss
        s_clamped = S[:rank].clamp(min=1e-8)
        s_norm = s_clamped / s_clamped.mean()
        if s_norm.shape[0] < self.rank:
            pad = torch.ones(self.rank - s_norm.shape[0],
                             device=s_norm.device, dtype=s_norm.dtype)
            s_norm = torch.cat([s_norm, pad])
        self.Q_singular.copy_(s_norm.to(self.Q_singular.dtype))

    def forward(self, x):
        # 预热 bypass: 直接返回原始输入 (pre_hook 仍会触发收集特征)
        if self._bypass:
            return x

        B, C, H, W = x.shape
        input_dtype = x.dtype
        x = x.float()

        # ═══ GAP 特征 ═══
        f = x.mean(dim=[2, 3])  # (B, C)

        # ═══ 机制 A: 在线 SVD 域方向估计 ═══
        if self.training:
            self.forward_count += 1
            if self.svd_update_interval <= 1 or \
               self.forward_count.item() % self.svd_update_interval == 0:
                self._update_svd_direction(f.detach())

        # ═══ 机制 B: 逐样本逐通道统计量 + 预计算绝对信号 + MLP 门控 ═══
        # 训练时用 domain_labels 在线 EMA 更新 sigma_b_dom / sigma_b_id
        domain_labels = getattr(self, '_domain_labels', None)
        if self.training and domain_labels is not None and domain_labels.shape[0] == f.shape[0]:
            self._update_eta_online(f.detach(), domain_labels)

        if self.sigma_ready > 0:
            # ── 逐样本逐通道统计量 (类似 DIDN) ──────────────────────
            mu  = x.mean(dim=[2, 3])                          # (B, C) per-sample per-channel 均值
            var = x.var(dim=[2, 3], unbiased=False)            # (B, C) per-sample per-channel 方差

            # ── 预计算绝对信号 (per-channel, 广播到 per-sample) ─────
            sigma_b_dom = self.sigma_b_dom_buf.to(x.dtype)    # (C,)
            sigma_b_id  = self.sigma_b_id_buf.to(x.dtype)     # (C,)

            # ── 逐特征 z-score 归一化 (消除量纲差异) ──────────────────
            # mu ~ O(1~10), var ~ O(1~10), sigma_b_dom ~ O(0.1), sigma_b_id ~ O(0.03)
            # 不归一化的话 MLP 输出被 mu/var 主导, sigma 信号被淹没
            def _norm(t):
                # 对 (B, C) 或 (C,) 做逐特征 z-score: (t - mean) / (std + eps)
                return (t - t.mean()) / (t.std() + 1e-6)

            mu_n  = _norm(mu)                                          # (B, C)
            var_n = _norm(var)                                         # (B, C)
            sdom_n = _norm(sigma_b_dom).unsqueeze(0).expand(B, -1)     # (B, C)
            sid_n  = _norm(sigma_b_id).unsqueeze(0).expand(B, -1)      # (B, C)

            # ── 门控输入: [mu_n, var_n, sdom_n, sid_n] (B, C, 4) ──
            gate_input = torch.stack([mu_n, var_n, sdom_n, sid_n], dim=2)  # (B, C, 4)

            gate_logit = self.gate_mlp(gate_input).squeeze(-1)  # (B, C)
            w = torch.sigmoid(gate_logit).view(B, C, 1, 1)      # (B, C, 1, 1)
        else:
            # 未预热: 不门控 (w=1, 全部通过)
            w = torch.ones(B, C, 1, 1, device=x.device, dtype=x.dtype)
            mu = x.mean(dim=[2, 3])
            var = x.var(dim=[2, 3], unbiased=False)
            sigma_b_dom = torch.zeros(C, device=x.device, dtype=x.dtype)
            sigma_b_id  = torch.zeros(C, device=x.device, dtype=x.dtype)

        # ═══ 门控: stop-gradient 主路径 + 辅助 loss 路径 ═══
        # 核心问题: out = x * w 时, ID loss 对 w 的梯度 (∂L_id/∂out * x) 量级 ~3.5,
        # loss_proj 对 w 的梯度量级 ~0.003, 比例 1000:1, w 被 ID loss 推向均匀.
        #
        # 解决方案: 主特征流用 w.detach() (阻断 ID loss -> w 的梯度),
        #           loss_proj 用单独的可微路径计算 (只经 w 不经 w.detach())
        #
        # 主路径: out = x * w.detach()  -> ID loss 梯度只到 x (backbone), 不到 w (MLP)
        # 辅助路径: f_aux = (x * w).mean([2,3]) @ Q  -> loss_proj 梯度到 w (MLP)
        out = x * w.detach()

        # ═══ 机制 A: 从门控后的可微路径计算 loss_proj ═══
        # 单独计算门控后的 GAP, 这里 w 保留梯度, 只供 loss_proj 使用
        f_gated = (x * w).mean(dim=[2, 3])  # (B, C) 可微: 梯度 -> w (MLP)
        Q = self.Q_ema.detach()  # (C, rank)
        proj = f_gated @ Q          # (B, rank)
        s = self.Q_singular.detach().to(proj.dtype)   # (rank,)
        loss_proj = (proj.abs() * s.view(1, -1)).mean()

        # ═══ 统计输出 ═══
        if self.training:
            self._aux = {
                'loss_proj': loss_proj,                           # 可微, 从门控后输出计算
                'Q_norm': self.Q_ema.norm().detach(),
                'svd_updates': self.svd_update_count.detach().float(),
                'proj_mean': proj.abs().mean().detach(),
                'sigma_b_dom': sigma_b_dom.detach(),               # (C,) 绝对域信号
                'sigma_b_id': sigma_b_id.detach(),                 # (C,) 绝对 ID 信号
                'w_mean': w.mean().detach(),
                'w_std': w.std().detach(),                          # 门控分化程度
                'ch_contrib_top10': self.ch_contrib.topk(min(10, C)).values.detach(),
            }
        else:
            self._aux = None

        out = out.to(input_dtype)
        return out

    def _orthogonalize(self, Q):
        """QR 正交化 (与之前一致)"""
        try:
            Q_orth, R = torch.linalg.qr(Q, mode='reduced')
            diag_sign = torch.sign(torch.diagonal(R))
            Q_orth = Q_orth * diag_sign.unsqueeze(0)
            return Q_orth
        except Exception:
            Q_t = Q.clone()
            for i in range(1, Q_t.shape[1]):
                for j in range(i):
                    Q_t[:, i] -= (Q_t[:, i] @ Q_t[:, j]) * Q_t[:, j]
                norm = Q_t[:, i].norm()
                if norm > 1e-8:
                    Q_t[:, i] = Q_t[:, i] / norm
            return Q_t

    def extra_repr(self):
        return (f'C={self.C}, rank={self.rank}, '
                f'online-SVD + eta_gate (temp={self.gate_temp}), '
                f'svd_mom={self.svd_momentum}, svd_interval={self.svd_update_interval}')

    def set_grl_alpha(self, alpha):
        """兼容接口 (无 GRL, 空操作)"""
        pass


def inject_dsp_to_block(block, num_features, rank=4, gate_init=-3.0, gate2_init=-4.0,
                        top_k=0, num_domains=4, insert_point='bn1',
                        svd_momentum=0.999, svd_update_interval=50):
    """
    向 BottleneckDIDN 注入 DomainSubspaceProjector.

    Args:
        block:       BottleneckDIDN 实例 (layer4[2])
        num_features: bn1 输出通道数 (如 512)
        rank:        域子空间维度
        gate_init:   Level-1 gate 初始值 (GAP 子空间投影)
        gate2_init:  Level-2 gate 初始值 (通道级域抑制)
        top_k:       通道选择数 (0=全部通道)
        num_domains: 域数 (GRL 对抗分类器的类别数)
        insert_point: 'bn1' = bn1→relu1 之间 (推荐, 域最浓 29%)
        svd_momentum:       EMA 动量 (0.999 = 新数据仅占 0.1%)
        svd_update_interval: 每 N 个 batch 才更新一次在线 SVD
    """
    dsp = DomainSubspaceProjector(num_features, rank=rank,
                                  gate_init=gate_init, gate2_init=gate2_init,
                                  top_k=top_k, num_domains=num_domains,
                                  svd_momentum=svd_momentum,
                  svd_update_interval=svd_update_interval)
    attr_name = f'dsp_{insert_point}'
    block.add_module(attr_name, dsp)
    return dsp
