

 好，我分 4 部分输出。以下是 **第 1 部分：项目背景与目标**

---

```
## 第1部分：项目背景与目标

### 研究目标
- 研究方向：Domain Generalization (DG) for Person Re-identification (ReID)
- DG 本质难点：不是"怎么让训练更好"，而是"怎么让模型在从未见过的域上也工作"
- 评估协议：Protocol-2，MS+CS+C3 → Market1501（3个源域训练，Market1501作为unseen目标域测试）
- 性能目标：mAP 73-76%（从当前 68.4% 提升 4-8%），配合清晰理论贡献和全面实验达到顶刊水平
- 论文目标：CVPR/ECCV/ICCV 级别，需要3个创新点，其中至少1个框架级/高创新性

### 工作环境
- 代码库：/root/reid-strong-baseline（简称 rsb）
- Python 环境：conda activate rsb
- GPU：单卡训练
- 基础框架：rsb 上迁移了 META (CVPR 2023) 的多专家架构
- META 原始代码参考：/root/reid-strong-baseline/META/
- META 论文：/root/reid-strong-baseline/mate-lunwen.md

### 当前 Baseline 性能
- 最佳结果：68.4% mAP, 84.0% Rank-1（logs/meta_multi_expert-20260202-0206）
- 这个 baseline 已包含：META 多专家架构 + MBC（动量缓冲清除，+0.9%）
- 比 META 论文报告的 ~67% 高约 1.4%

### 关键规则（用户明确要求）
1. 不创建 README/说明文档，除非明确要求
2. 遇到问题要解决根因，不随意修改代码消除报错
3. 每次改代码后必须手动模拟执行流程（逻辑推演，非运行测试）
4. 任务复杂可分阶段完成
5. META 相关代码在 /root/reid-strong-baseline/META
6. 代码注释可能与实际实现不一致，以代码行为为准
7. rsb 与原始 META 可能有差异
8. 论文不提 META，定位为独立新方法（"Following common practice of domain-specific BN for DG"）
```

---

**第 2 部分：技术架构与代码结构**

```
## 第2部分：技术架构与代码结构

### 模型架构概述
- Backbone: ResNet50（共享权重）
- 4个分支：Expert1, Expert2, Expert3（域特定BN）+ Aggregation（InstanceNorm, base_agg layer4）
- ids=1,2,3 对应3个Expert，ids=4 对应 Aggregation
- 每个 Expert 只有 BN 层不同（域特定 running_mean/var）
- 推理输出：cat(BN(F_exp), BN(f_agg)) → 4096维特征

### 训练流程
- 3个源域轮流训练（每个epoch内3个域各跑一遍）
- 每次只有当前域的 Expert 的 BN 层在 train mode，其他2个 eval mode
- SGD lr=0.08, CosineAnnealingLR, 120 epochs, batch=128, FP16
- backbone 前 500 iters 冻结
- 每 10 epoch 在 Market1501 上评估

### Baseline 的 F_final 聚合方式（499b6c2 commit，68.4%版本）
- 训练时（K=2）：
  - 当前 Expert=i 有梯度，另外2个 Expert=j,k 的特征 detach
  - EMD距离 → affine网络（53→512→1）→ 标量权重 → softmax → 加权聚合 feature map
  - 加权在 feature map 级别（2048×H×W），然后 GAP
- 推理时（K=3）：
  - 所有3个 Expert 前向
  - EMD距离直接 .sum(-1) 作为标量权重（不用 affine 网络！）
  - softmax → 加权聚合

### 关键代码文件
- modeling/baseline.py（~1055行）：模型核心，forward pass（训练+推理）
- layers/__init__.py（~487行）：loss 函数定义
- engine/trainer.py：训练循环，调用 loss
- config/defaults.py：默认配置
- configs/meta_multi_expert.yml：实验配置
- data/build.py：数据加载（3源域 + Market1501 test）
- solver/：SGD + CosineAnnealingLR

### Git 历史关键 commit
- 499b6c2 (684分支)：baseline 68.4%，数据增强版
- 9796987 (0211chuangxin-1)：CGEA commit（commit 中是旧版53维MLP）
- 工作树（未提交）：包含 CGEA 所有加固措施（2101维MLP + dropout + warmup + K3 + entropy reg）

### EMD 距离
- 每个 Expert 有 53 个 BN 层的统计量（running_mean, running_var）
- 同时收集当前样本的 IN 统计量（instance mean/var）
- EMD_k = concat of per-layer Wasserstein distance → (N, 53) 向量
- 推理时用于判断样本与各 Expert 域的匹配度

### MBC（动量缓冲清除）
- 已验证有效（+0.9% mAP）
- 在每次切换 Expert 训练时，清除被冻结参数的 SGD momentum buffer
- 防止过时动量在解冻时造成破坏性更新
```

---

**第 3 部分：CGEA 实验与失败分析**

```
## 第3部分：CGEA 实验与失败分析（重要教训）

### CGEA 设计
- 核心思想：用通道级门控向量（2048维）替代 META 的标量权重
- MLP 输入：[EMD距离(53) ; f_agg(2048)] = 2101维
- MLP 架构：2101 → 256 → 2048，每个 Expert 独立 MLP，Dropout(0.3)
- softmax 跨 Expert 在每个通道上归一化
- τ=1.0（fixed register_buffer，修复了之前 learnable τ collapse 到 0.1 的 bug）

### CGEA 加固措施
1. Warmup 500 iters：前 500 iter 不用门控 MLP，用均匀权重
2. K=3 训练概率 0.3：30% 概率聚合全部3个 Expert（缓解 K=2/K=3 不一致）
3. 熵正则化权重 0.1：最大化门控熵防止 one-hot 退化
4. CDVES disabled（配置中关闭）

### CGEA 实验结果
- 运行 2309（中断于 epoch 98）：epoch 90 时 66.8% mAP
- 运行 1111（完整 120 epoch）：epoch 110 时 65.9% mAP
- Baseline 0206：epoch 110 时 68.4% mAP
- **结论：CGEA 比 baseline 差 2.5%**

### 失败根因分析（核心教训）
**根因：熵正则化将门控推到完全均匀，CGEA 从未学到有意义的通道级区分**

证据：
- K=2 时 gate_ent = -0.066（理论最大 -0.0693，饱和度 95.2%）
- K=3 时 gate_ent = -0.105（理论最大 -0.1099，饱和度 95.5%）
- 门控权重几乎完全均匀：K=2 时 (0.50, 0.50)，K=3 时 (0.33, 0.33, 0.33)

深层原因（不只是超参问题）：
1. 门控 MLP 参数量 ~3.2M vs 训练样本 ~73K → 严重数据不足
2. 每个 Expert 每 epoch 只见 ~24K 样本（3域轮流）
3. 2048 维门控输出需要的数据量远超 DG 小数据场景
4. Baseline 的 affine 只输出 1 标量，参数 ~26K，学习难度低几个数量级
5. Dropout(0.3) 给本就不充分的学习信号加了噪声
6. Warmup 500 iter 延迟了学习窗口

### τ collapse bug（已修复但 CGEA 仍失败）
- 原因：nn.Parameter 的 learnable τ 在 SGD 下 100 iter 内从 1.0 降到 0.1
- 修复：改为 register_buffer 固定 τ=1.0
- 教训：小参数被大梯度更新需要特别注意

### Resume 损伤问题
- 从 epoch 90 checkpoint resume 会重触发 warmup、重冻结 backbone、丢失 optimizer 状态
- 导致 resume 后 67.8% < baseline 68.4%

### 两次运行差异（2309 vs 1111）
- 代码和配置 100% 一致（同一工作树）
- 差异原因：没有设置 random seed
- 波动来源：DataLoader shuffle、K=3 随机采样、Dropout mask、数据增强、CUDA 非确定性
- ±1-3% 波动属于正常训练方差
```

---

**第 4 部分：当前计划与技术设计**

```
## 第4部分：当前计划与创新点设计

### 确定的论文结构：三层面组合
1. 架构层面：CECC（Cross-Expert Channel Consensus）— 跨专家通道共识
2. 训练层面：CDE（Continuous Domain Expansion）— 连续域扩展
3. 推理层面：TT-AFC（Test-Time Adaptive Feature Calibration）— 测试时自适应特征校准
4. 辅助贡献：MBC（Momentum Buffer Clearing）— 动量缓冲清除

### ======= 创新点1：CECC（已深入设计，尚未实现）=======

核心思想：不用学习门控，直接观察3个Expert在每个通道上的输出方差作为域敏感性指标
- 高方差通道 = 域敏感 → 用 EMD 最近的 Expert
- 低方差通道 = 域不变 → 取 Expert 平均
- 零额外参数，纯分析方法

计算流程：
Step 1: v_c = Var_k(f_{k,c})  # 每通道跨专家方差 (N, 2048)
Step 2: α_c = sigmoid((v_c - μ_v) / (σ_v + ε))  # 自适应共识度
Step 3: k* = argmin_k Σ_l EMD_l(k)  # EMD最近Expert
Step 4: F_exp_c = α_c · f_{k*,c} + (1-α_c) · f̄_c  # 通道级混合聚合

关键设计决策：
- μ_v, σ_v 用 EMA running statistics（训练时累积，推理时直接用）
- 训练时 K=2 自然适配：v_c = (f_j,c - f_k,c)²/4
- 推理时 K=3 自然扩展
- f_j, f_k 仍然 detach（与 baseline 一致）
- CECC 本身不产生额外梯度信号（纯聚合策略改进）

running statistics 维护：
- register_buffer('running_var_mean', torch.zeros(1))
- register_buffer('running_var_std', torch.ones(1))
- cecc_momentum = 0.1
- 训练时 EMA 更新，推理时固定使用

vs CGEA 的关键优势：
- 零额外参数 vs 3.2M
- 不需要学习 vs 数据不足无法学习
- 显式域敏感性度量 vs 隐式 MLP 黑箱
- 无超参（不需要 entropy weight, dropout, warmup）

预期效果：baseline 68.4% → +2~4%（保守 +1.5~2.5%）

### ======= 创新点2：CDE（概要设计，尚未深入）=======

核心思想：将离散 K 个源域扩展为连续域流形
- Dirichlet 插值：λ ~ Dir(0.5) 混合 BN 统计量创建虚拟域
- 对抗扰动部分建议去掉（与 MixStyle/DSU 重叠太大）
- 只保留 Dirichlet 插值作为虚拟域扩展

虚拟域步骤：
1. 采样 λ ~ Dir(α), α=0.5
2. 虚拟 BN 统计量：μ_v = Σλ_k·μ_k^bn, σ²_v = Σλ_k·σ_k^bn²
3. 计算虚拟 EMD 距离
4. 用聚合模块预测特征，与 target = Σλ_k·f_k(x) 做 MSE loss
5. 梯度只流经聚合模块，不影响 Expert backbone

需要进一步设计的问题：
- BN 统计量线性插值的理论合理性（Wasserstein geodesic 角度）
- 虚拟域步的频率（每N个step一次）
- 与 CECC 的具体集成方式

### ======= 创新点3：TT-AFC（概要设计，尚未深入）=======

核心思想：推理时利用 gallery 信息校准 BN 统计量
- Gallery-Aware BN 校准：根据 gallery IN 统计量与 Expert BN 的 EMD 距离，自适应偏移 BN 统计量
- 公式：α_k = sigmoid(-β · Σ_l EMD_l(k, gallery))
- 零训练成本，利用 ReID gallery 结构先验

TT-AFC 不依赖 CGEA（CGEA 已放弃），回到简单的 BN 统计量校准

### ======= 论文叙事逻辑 =======

"我们在三个层面解决 DG ReID 的关键瓶颈：
1. 架构层面 — 现有 MoE 标量聚合无法区分通道的域敏感性 → CECC
2. 训练层面 — 离散源域无法覆盖目标域分布 → CDE
3. 推理层面 — 训练时统计量与目标域存在 gap → TT-AFC"

三个层面独立且互补，每个对应 DG 问题的一个本质难点。

### ======= 实现优先级 =======
1. 先实现 CECC（架构创新，最重要，设计已完成）
2. 然后 TT-AFC（纯推理时，不影响训练）
3. 最后 CDE（训练时扩展，最复杂）

### ======= 当前代码状态 =======
- 工作树仍有 CGEA 的修改（未提交）
- 需要先回退到 baseline 499b6c2 (684分支) 再开始 CECC 实现
- 或者基于 CGEA commit 修改（删除 CGEA 代码，替换为 CECC）
```

以上 4 部分就是完整的会话总结 prompt。需要我保存到文件吗？