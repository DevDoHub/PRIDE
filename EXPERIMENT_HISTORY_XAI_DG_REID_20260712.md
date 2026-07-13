# XAI-DG-ReID 实验全记录与阶段结论

> 更新时间：2026-07-12  
> 项目目录：`/root/reid-strong-baseline`  
> 研究主题：可解释人工智能（XAI）驱动的域泛化行人重识别（DG-ReID）  
> 本文档是本轮讨论、代码修改、训练结果和诊断结论的统一记录；早期背景可同时参考 `EXPERIMENT_HANDOFF_XAI_DG_REID.md`。

## 1. 当前结论速览

截至 2026-07-12，最重要的结论如下。

1. 原始 DCH 基线在 Market1501 上为 **64.3% mAP / 81.5% Rank-1**。
2. 历史旧 DIDN 在 epoch 3 达到 **66.0% mAP / 85.7% Rank-1**；该历史 checkpoint 实际不含 ETA。
3. Clean-DIDN 在 epoch 10 达到当前最高 **67.6% mAP / 84.9% Rank-1**。
4. Clean-DIDN+ETA 的最高结果为 **67.5% mAP**，没有超过无 ETA 的 Clean-DIDN。
5. Clean-DIDN+ETA 中 ETA 并非没有加载，而是训练后主动变成接近全开的恒等门：三个 layer4 block 的平均门控约为 `0.905 / 0.956 / 0.984`。
6. Clean-DIDN 的性能提升不能解释为“域—身份解耦成功”：其 source-only 域投影和 Domain Trace-F 反而比基线更高。
7. 目前被结果支持的是：**DIDN 作为实例自适应归一化和 layer4 稳定微调方案能改善目标域检索**；尚未被支持的是：**性能提升由域—身份解耦直接导致**。
8. 原 ETA 的固定 channel 语义、自由 sigmoid 乘法门和弱初始化都存在根本问题。下一步应先做因果干预验证，再决定是否设计不可绕过的通道/子空间模块。

## 2. 研究目标与原始设想

原始研究设想是建立以下可解释闭环：

1. 对 ResNet-50 每个 block、每个 channel 计算 domain-ID 耦合程度；
2. 定位域耦合严重的 block/channel；
3. 将分析结果用于 DCH 权重的定向微调；
4. 用 DIDN 和 ETA 抑制域信息、保护身份信息；
5. 再次分析微调后特征，验证域耦合是否下降；
6. 在未见目标域 Market1501 上验证 ReID 泛化性能。

原计划中的两个模块位于 `modeling/didn.py`：

- DIDN：先做 IN，再利用输入相关 gate 选择性恢复均值和方差，并附加 GRL 域分类损失；
- ETA：用离线 `etaD/etaI` 初始化逐通道空间门控，期望抑制域强、ID 弱通道。

DIDN 是上一篇工作的创新点，本研究不能把原 DIDN 结构直接作为新论文的核心创新。可沿用的是“域统计和身份统计不应统一删除”的思想，新贡献应来自 XAI 测量、定向干预和可验证闭环。

## 3. 数据与实验协议

### 3.1 主协议

| 用途 | 数据集 | 训练 domain ID |
| --- | --- | ---: |
| 源域训练 | MSMT17 | 0 |
| 源域训练 | CUHK-SYSU | 1 |
| 源域训练 | CUHK03 | 2 |
| 目标域测试 | Market1501 | 不参与训练 |

组合数据集实现：`data/datasets/msmt17_cuhksysu_cuhk03_market1501.py`。

起始权重：

```text
/root/reid-strong-baseline/resnet50_model_120.pth
```

### 3.2 已发现的协议问题

旧分析目录 `analysis_data/norm_disc_dch_baseline/` 使用了四个域，其中包含 Market1501 query/gallery。它适合复现和事后描述，但不能作为严格 DG 训练的 ETA 先验。

此外，反复查看 Market mAP 并据此修改模型后，Market 实际上已经部分充当验证集。当前数值仍可作为工程比较，但正式论文应：

- 使用三个源域的 leave-one-domain-out 验证选择结构和超参数；
- 模型锁定后再测试目标域；
- 或增加一个未参与迭代的目标数据集，并如实说明 Market 已用于探索。

### 3.3 已修正的 source-only ETA 统计

新增/修正后的分析方式只使用三个源域的训练划分：

```text
analysis_data/norm_disc_dch_source_only/
```

其元数据为：

```text
source_only: true
split_protocol: source_train_only
num_domains: 3
num_samples: 22104
image_size: [256, 128]
blocks: layer4.1, layer4.2, layer4.3
weight: resnet50_model_120.pth
```

## 4. XAI 分析方法

主要脚本：

- `analysis_scripts/analyze_eta_squared_mmcc.py`
- `analysis_scripts/norm_disc_all_block.py`
- `analysis_scripts/evaluate_xai_disentanglement.py`

### 4.1 channel 级指标

每个 block 输出经过 GAP 后，对每个 channel 计算：

- `etaD`：域标签解释的方差比例；
- `etaI`：域内 PID 解释的方差比例；
- `F_domain`：域间均方与域内均方比；
- `F_id`：身份间与身份内信号比；
- `sigma_b_dom`、`sigma_b_id`：域/身份绝对信号；
- `gap_std`、`zero_rate`：识别低能量和近死通道；
- `loading`：channel 对联合域方向的贡献；
- `ratio_DI = F_domain / max(F_id, 1)`：域信号相对身份信号的强度。

`etaI` 已排除域内只有一张图的 PID，避免 singleton 系统性抬高身份效应量。

### 4.2 block 级指标

- `etaD projection`：联合域判别子空间的解释率；
- `Domain Trace-F`：多变量域间/域内比；
- `etaI projection` 或 `eta_identity_trace`：身份联合判别结构；
- `Identity Trace-F`：身份间/身份内比。

单 channel 的 `etaD_mean` 低，不代表整个 block 域信息低。多个 channel 可以联合形成高度可分的低秩域子空间。

### 4.3 source-only 独立诊断

`evaluate_xai_disentanglement.py` 使用三个源域、每域 3000 张、总计 9000 张图，并提供：

- final embedding 的 channel/block 域指标；
- fresh linear/MLP domain probe；
- PID 1-NN；
- 随机 rank-8、20% 范数移除对照；
- backbone hash，检查比较的模型是否真的改变 backbone。

需要注意：三个源数据集的 PID 集合互不重叠，因此 domain label 与 PID 集合天然混杂。域探针很容易通过身份结构判断数据集来源，不能把“域探针未降到随机”单独解释为模型失败，也不能把探针随机单独解释为成功解耦。

## 5. 基线耦合发现

旧四域分析发现，域—身份混合主要集中在 layer3 后半段与整个 layer4。

| block | etaD mean | etaD projection | etaI projection | Mixed channels |
| --- | ---: | ---: | ---: | ---: |
| layer3.3 | 0.2743 | 0.9650 | 0.7348 | 814/1024 |
| layer3.4 | 0.2717 | 0.9475 | 0.7410 | 826/1024 |
| layer3.5 | 0.3008 | 0.9722 | 0.7528 | 848/1024 |
| layer3.6 | 0.2837 | 0.9748 | 0.7656 | 845/1024 |
| layer4.1 | 0.3906 | 0.9618 | 0.8216 | 1935/2048 |
| layer4.2 | 0.3425 | 0.9610 | 0.8816 | 1873/2048 |
| layer4.3 | 0.0743 | 0.9621 | 0.9250 | 485/2048 |

关键发现不是存在大量纯 `DomainSpecific` channel，而是大量 channel 同时属于 `Mixed`：域强、身份也强。因此简单删除高 `etaD` channel 很可能同时破坏身份信息。

修正后的三源域训练集分析为：

| block | etaD mean | etaD projection | etaI mean | etaI projection | Mixed channels |
| --- | ---: | ---: | ---: | ---: | ---: |
| layer4.1 | 0.4069 | 0.9914 | 0.6525 | 0.8994 | 1922/2048 |
| layer4.2 | 0.2948 | 0.9874 | 0.8763 | 0.9687 | 1733/2048 |
| layer4.3 | 0.0190 | 0.9681 | 0.9460 | 0.9936 | 75/2048 |

layer4.3 再次表现出“单 channel 域效应低，但联合域子空间仍高度可分”。

## 6. DIDN 与 ETA 的实际结构

### 6.1 DIDN

对输入特征 `x` 的每个样本、每个 channel 计算空间均值和标准差：

```text
x_norm = (x - mu) / sigma
g = gate_net([mu, sigma])
x_out = x_norm * (gamma + g_sigma * sigma)
        + (beta + g_mu * mu)
```

训练时，使用 `x_out` 的均值和方差进行三域分类，并通过 GRL 反转 backbone/gate 的梯度。

实际含义更接近“输入自适应的 IN—Identity 插值”，而不是已经被证明的域—身份解耦器。

### 6.2 ETA

每个 layer4 block 在残差相加和 ReLU 后执行：

```text
gate(b,c,h,w) = sigmoid(w_c * x(b,c,h,w) + b_c)
out = x * gate
```

原先验：

```text
b_c = 0.5 * etaI[c] - 0.5 * etaD[c]
```

主要缺陷：

1. 先验值域小，sigmoid 后通道差异弱；
2. `w/bias` 完全可学习，身份损失可以把 gate 全部打开；
3. 上游激活和后续权重可补偿乘法衰减；
4. layer4 卷积微调后 channel 基底会旋转，离线 channel 编号的语义不再稳定；
5. Mixed channel 的域与身份方向不能靠一个标量 gate 拆分；
6. 最终 L2 normalization 会抵消接近统一的幅值缩放。

## 7. 实验时间线与结果

### 7.1 DCH 基线

| 模型 | mAP | Rank-1 | Rank-5 | Rank-10 |
| --- | ---: | ---: | ---: | ---: |
| DCH epoch120 | 64.3 | 81.5 | 91.2 | 94.1 |

### 7.2 早期 DIDN/ETA 微调探索

这些运行在开发过程中包含不同修复和参数变化，不是严格单变量消融，仅保留作实验历史。

| 日志 | 代表结果 | 观察 |
| --- | --- | --- |
| `v2_dch_finetune_didn-20260709-2212` | 65.5 → 65.4 mAP | 有小幅提升 |
| `v2_dch_finetune_didn-20260709-2256` | 65.7 → 65.5 | 有小幅提升 |
| `v2_dch_finetune_didn-20260710-0331` | 64.0 → 64.3 | 基本回到基线 |
| `v2_dch_finetune_didn-20260710-0406` | 65.2 → 65.1 | 小幅提升 |
| `v2_dch_finetune_didn-20260710-0556` | epoch10 65.9 / 85.5 | 较稳定旧结果 |
| `v2_dch_finetune_didn-20260710-2135` | epoch3 66.0 / 85.7；epoch10 65.7 / 85.6 | 历史旧 DIDN 主对照 |
| `v2_dch_finetune_didn-20260711-0256` | 64.7 → 59.9 | 新约束明显伤害性能 |
| `v2_dch_finetune_didn-20260711-0329` | 62.0 → 59.4 | 解耦干预不稳定 |
| `v2_dch_finetune_didn-20260711-0427` | 61.5 → 57.7 | 强干预继续恶化 |

这些结果促使实验从继续增强自由 gate，转向检查模块是否被绕过、干预是否破坏身份信息。

### 7.3 v3：固定/低秩 XAI 子空间

入口与实现：

- `main_v3_xai_subspace.py`
- `modeling/xai_subspace.py`
- `configs/multi_domain_dch_finetune_xai_subspace.yml`

结果：

| 运行 | mAP | Rank-1 | 结论 |
| --- | ---: | ---: | --- |
| `v3_xai_subspace-20260711-1814` epoch1-3 | 64.7 | 82.1 | 三轮完全不变，干预近似未改变有效推理路径 |
| `v3_xai_subspace-20260711-1841` | 65.1 | 82.5 | 修改后只有小幅提升 |

过程中修复了 FP16 CUDA SVD 报错：

```text
RuntimeError: svd_cuda_gesvdj not implemented for 'Half'
```

处理方式是在 QR/SVD、主角度和相关矩阵计算前显式转为 FP32。

### 7.4 v4：条件域残差/探针

入口与实现：

- `main_v4_xai_conditional.py`
- `modeling/xai_conditional.py`
- `configs/multi_domain_dch_finetune_xai_conditional.yml`

结果：

| 运行 | mAP | Rank-1 | 结论 |
| --- | ---: | ---: | --- |
| `v4_xai_conditional-20260711-2022` | 61.9 → 62.7 | 81.3 | 条件干预过强，明显伤害性能 |
| `v4_xai_conditional-20260711-2049` | 64.7 → 64.9 | 82.3 → 82.4 | 加入 warmup/约束后回到基线附近 |

过程中修复：

```text
NameError: name 'F' is not defined
```

在 `engine/trainer.py` 中补充 `import torch.nn.functional as F`。

### 7.5 v5：特征反事实/风格扰动

入口与实现：

- `main_v5_xai_counterfactual.py`
- `modeling/xai_counterfactual.py`
- `configs/multi_domain_dch_finetune_xai_counterfactual.yml`

结果：

| 运行 | mAP | Rank-1 | 结论 |
| --- | ---: | ---: | --- |
| `v5_xai_counterfactual-20260711-2117` | 64.7 | 82.0 | 无明确收益 |
| `v5_xai_counterfactual-20260711-2133` | 64.6 | 82.0 | 无明确收益 |

### 7.6 v6：Fourier 反事实

入口与实现：

- `main_v6_xai_fourier.py`
- `modeling/xai_fourier.py`
- `configs/multi_domain_dch_finetune_xai_fourier.yml`

结果：

| 运行 | mAP | Rank-1 | 结论 |
| --- | ---: | ---: | --- |
| `v6_xai_fourier-20260711-2157` | 64.8 | 82.1 | 基本无收益 |
| `v6_xai_fourier-20260711-2211` | 64.3 | 81.9 | 回到基线 |

source-only 诊断显示 Fourier identity 输出使 Domain Trace-F 从 `360.2` 上升到 `569.5`，域耦合变强而不是变弱，因此该路线暂停。

### 7.7 历史旧 DIDN：66.0%

主要 checkpoint：

```text
logs/v2_dch_finetune_didn-20260710-2135/resnet50_model_3.pth
```

性能：

```text
epoch1: 63.6 / 84.2
epoch2: 65.7 / 85.9
epoch3: 66.0 / 85.7
epoch10: 65.7 / 85.6
```

重要事实：这个历史 checkpoint 创建时还没有 ETA gate，因此 **66.0 是 DIDN-only + layer4 微调的结果，不是 ETA 带来的**。

后续 `BottleneckDIDN` 加入 ETA 后，加载旧模型曾报：

```text
AttributeError: 'BottleneckDIDN' object has no attribute 'eta_gate'
```

已通过 `getattr(self, 'eta_gate', None)` 和 `eta_gate_enabled` 兼容旧 checkpoint。

### 7.8 Clean-DIDN：67.6%

入口与配置：

- `main_v2_dch_finetune_didn_clean.py`
- `configs/multi_domain_dch_finetune_didn_clean.yml`

关键做法：

1. 从 `resnet50_model_120.pth` 迁移 layer4 卷积和 BN affine；
2. 将 layer4 BN 替换成 DIDN；
3. 明确关闭 ETA；
4. 冻结 stem、layer1-3 参数；
5. 同时冻结 stem、layer1-3 BN running statistics；
6. 训练 layer4 DIDN/conv、聚合 BNNeck 和 expert BNNeck；
7. 原分类器保持冻结，继续作为固定身份空间监督特征；
8. Adam、10 epoch、DIDN gate/domain classifier 使用 5 倍学习率；
9. 只在 epoch10 测试 Market。

结果：

| mAP | Rank-1 | Rank-5 | Rank-10 |
| ---: | ---: | ---: | ---: |
| **67.6** | 84.9 | 93.2 | 95.9 |

日志：`logs/v2_dch_finetune_didn_clean-20260711-2312/log.txt`。

Clean 与历史旧 DIDN 的主要差异：

- 历史旧 DIDN 只冻结早期参数，但早期 BN buffers 仍随训练更新；
- Clean 版本把早期 BN buffers 一并冻结，避免预训练 DCH 低层统计漂移；
- 历史主要观察 epoch3，Clean 训练到 epoch10；
- 两个实际 checkpoint 均无 ETA。

### 7.9 Clean-DIDN+ETA：67.5%

入口与配置：

- `main_v2_dch_finetune_didn_clean_eta.py`
- `configs/multi_domain_dch_finetune_didn_clean_eta.yml`

改动：

- 保留 Clean-DIDN 的冻结和训练协议；
- 使用 `norm_disc_dch_source_only` 三源域训练集统计初始化 ETA；
- 三个 layer4 block 均开启 ETA；
- 每轮评估 Market。

结果曲线：

| Epoch | mAP | Rank-1 | Rank-5 | Rank-10 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 66.2 | 84.4 | 93.4 | 95.8 |
| 2 | 65.1 | 83.7 | 92.8 | 95.8 |
| 3 | 65.9 | 84.3 | 93.4 | 95.7 |
| 4 | 65.6 | 84.0 | 93.2 | 95.8 |
| 5 | 66.5 | 84.9 | 93.6 | 96.0 |
| 6 | 67.0 | 85.0 | 93.2 | 96.1 |
| 7 | 66.9 | 84.6 | 93.3 | 95.8 |
| 8 | 67.1 | 84.5 | 93.6 | 95.7 |
| 9 | **67.5** | 84.6 | 93.4 | 95.9 |
| 10 | **67.5** | 84.4 | 93.5 | 96.0 |

日志：`logs/v2_dch_finetune_didn_clean_eta-20260712-0123/log.txt`。

#### ETA checkpoint 诊断

初始化时三个 block 的平均先验 gate：

```text
layer4.1: 0.531
layer4.2: 0.572
layer4.3: 0.614
```

epoch10 中由 bias 对应的 gate：

| Block | gate mean | gate median | gate > 0.9 | gate < 0.5 |
| --- | ---: | ---: | ---: | ---: |
| layer4.1 | 0.9048 | 0.9097 | 60.2% | 0.0% |
| layer4.2 | 0.9558 | 0.9604 | 97.7% | 0.0% |
| layer4.3 | 0.9835 | 0.9895 | 99.3% | 0.5% |

epoch10 ETA depthwise weight 均值只有：

```text
layer4.1: 0.001443
layer4.2: 0.001518
layer4.3: 0.000704
```

因此 ETA 退化为接近空间常数且接近 1 的乘法，实质上回到了无 ETA 的 Clean-DIDN。最终特征还会 L2 归一化，近似统一的尺度变化会进一步被消除。

训练日志中的 `g_mean` 是 DIDN 内部恢复 gate，不是 ETA gate。此前只看日志无法发现 ETA 已全开，必须读取 checkpoint 才能确认。

## 8. 统一性能表

| 方法 | 代表 checkpoint/epoch | mAP | Rank-1 | 主要结论 |
| --- | --- | ---: | ---: | --- |
| DCH baseline | epoch120 | 64.3 | 81.5 | 起点 |
| v3 XAI subspace | revised | 65.1 | 82.5 | 小幅提升，未证明解耦 |
| v4 conditional | revised | 64.9 | 82.4 | 回到基线附近 |
| v5 counterfactual | best observed | 64.7 | 82.0 | 无收益 |
| v6 Fourier | best observed | 64.8 | 82.1 | 诊断显示域耦合增强 |
| 历史旧 DIDN | epoch3 | 66.0 | 85.7 | DIDN-only；线性域耦合下降 |
| Clean-DIDN | epoch10 | **67.6** | 84.9 | 当前最高 mAP；无 ETA |
| Clean-DIDN+ETA | epoch9/10 | 67.5 | 84.6/84.4 | ETA 学成全开，无额外收益 |

最高观察 Rank-1 出现在历史旧 DIDN epoch2（85.9%），但对应 mAP 为 65.7%，不能只用 Rank-1 选结论。

## 9. source-only 解耦诊断汇总

### 9.1 Baseline、旧 DIDN、Clean-DIDN

| 模型 | Market mAP | etaD projection | Domain Trace-F | Identity trace eta | Identity Trace-F | PID 1-NN | Linear domain probe | MLP domain probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 64.3 | 0.9695 | 360.2 | 0.9633 | 117.4 | 100.0% | 100.0% | 100.0% |
| 旧 DIDN ep3 | 66.0 | 0.8617 | 186.7 | 0.7677 | 8.48 | 99.1% | 97.2% | 99.8% |
| Clean-DIDN ep10 | **67.6** | **0.9893** | **730.1** | 0.9186 | 36.94 | 99.87% | 100.0% | 100.0% |

解释：

- 旧 DIDN 显著降低了线性域耦合，但非线性 MLP 仍可近乎完美预测域；同时身份 Fisher 结构显著下降；
- Clean-DIDN 的 mAP 更高，但源域联合域可分性更强；
- 因此“源域域可分性越低，Market mAP 越高”在当前结果中不是单调关系；
- Clean-DIDN 的提升不能归因于最终 embedding 的域不可辨认。

### 9.2 随机低秩移除对照

Baseline 随机移除 rank-8、约 20% 特征范数后：

```text
etaD projection: 0.9695 -> 0.9665
Domain Trace-F: 360.2 -> 356.8
PID 1-NN: 100% -> 100%
MLP domain probe: 100% -> 100%
```

说明域信息高度冗余，任意低秩/少量 channel 扰动很难真正消除域信息。

### 9.3 Fourier 诊断

Fourier identity 输出：

```text
Domain Trace-F: 360.2 -> 569.5
etaD projection: 0.9695 -> 0.9711
linear/MLP domain probe: 100%
```

该干预没有形成域不变身份表示，反而增强了源域耦合。

## 10. 为什么 67.6% 与“解耦失败”可以同时成立

DG 性能提升不要求所有源数据集分布在 embedding 中完全重合。Clean-DIDN 可能通过以下机制改善 Market：

1. layer4 不再依赖源域 BN running statistics，而使用每张目标图像自身的 `mu/sigma`；
2. DIDN 在 IN 与统计恢复之间进行输入自适应插值；
3. 早期 DCH 参数和 BN buffers 被固定，避免低层统计漂移；
4. layer4 与 BNNeck 在固定分类空间监督下重新适配身份度量；
5. 这种归一化可能降低目标域统计偏移的危害，即使源数据集本身仍高度可辨。

因此当前最稳妥的表述是：

> Clean-DIDN 通过实例自适应统计归一化和稳定的 layer4 微调，提高了对未见目标域统计偏移的鲁棒性。

目前不能写成：

> Clean-DIDN 已经实现域—身份解耦，并因此提高目标域性能。

## 11. 已修复的关键代码问题

| 问题 | 原因 | 修复 |
| --- | --- | --- |
| `svd_cuda_gesvdj not implemented for Half` | CUDA SVD 不支持 FP16 | 子空间 QR/SVD/主角度计算转 FP32 |
| `NameError: F is not defined` | trainer 条件 probe 使用 `F.cross_entropy` 未导入 | 导入 `torch.nn.functional as F` |
| 旧 checkpoint 无 `eta_gate` | 类定义后来新增字段，旧 pickle 没有属性 | 用 `getattr(..., None)`，增加开关兼容 |
| 冻结参数但 BN 仍漂移 | BN buffers 不受 `requires_grad=False` 控制 | 增加 `freeze_early_backbone_stats(True)` |
| 旧分析包含 Market | 四域分析被用作训练先验会泄漏目标信息 | 新增 `--source-only`、source-train-only 元数据检查 |
| 分析分辨率不一致 | 旧分析默认 384×128，Clean 训练为 256×128 | 增加 `--image-height/--image-width` |
| 为 ETA 分析全部16个 block 过慢 | ETA 只需要 layer4 | 增加 `--layer4-only` |
| 分析脚本参数拼写错误 | `args.weight_pathza` | 修正为 `args.weight_path` |

## 12. 当前得到的研究判断

### 12.1 已被证据支持

- layer3 后半段和 layer4 存在强烈联合域信号；
- layer4.1/4.2 大部分 channel 是 Mixed，而非纯 DomainSpecific；
- DIDN-only 微调能够提高 Market 性能；
- 完全冻结早期 BN 统计后，Clean-DIDN 的 mAP 进一步提高到 67.6%；
- 当前 ETA 自由训练时会主动打开，退出有效推理路径；
- 线性域耦合下降不保证非线性域信息消失，也不保证 mAP 单调提高。

### 12.2 尚未被证据支持

- 高 `etaD` channel 就是可安全删除的域通道；
- 当前 ETA 排名具有因果干预价值；
- DIDN 恢复的一定是身份统计而不是源域捷径；
- 域 probe 接近随机就等于真正解耦；
- Clean-DIDN 的 67.6% 来源于域—身份解耦；
- 强制 ETA 不全开后一定能超过 67.6%。

## 13. 下一步推荐实验顺序

### 13.1 首先拆分 67.6% 的来源

在完全相同冻结、数据和10轮协议下做：

| 实验 | layer4 | 域对抗 | 目的 |
| --- | --- | ---: | --- |
| BN-FT | 原始 BN | 0 | 判断继续微调本身的贡献 |
| IN-FT | 纯 IN | 0 | 判断实例归一化贡献 |
| DIDN-noAdv | DIDN | 0 | 判断选择性恢复贡献 |
| Clean-DIDN | DIDN | 0.1 | 判断域对抗额外贡献 |

判断方式：

- `BN-FT ≈ 67.6`：主要是 layer4 继续微调；
- `IN-FT ≈ 67.6`：主要是 IN/目标域统计鲁棒性；
- `DIDN-noAdv > IN-FT`：选择性恢复有增益；
- `Clean-DIDN > DIDN-noAdv`：域对抗有独立增益。

### 13.2 在重新设计 ETA 前先做推理期因果干预

以 Clean-DIDN epoch10 为固定模型，不重新训练，仅在最后一个 layer4 block 后测试：

```text
score_c = F_domain[c] / max(F_identity[c], 1)
out_c = (1 - lambda * mask_c) * out_c
lambda = 0.0, 0.1, 0.2, 0.3
```

必须比较：

- XAI 选出的域强/ID弱 channel；
- 相同数量、相同能量的随机 channel；
- ID强/域弱 channel 反事实；
- 不干预。

若 XAI 干预不能优于随机干预，则离线 channel 排名不具备足够因果价值，不应继续围绕固定 channel gate 设计主方法。

### 13.3 若 channel 因果验证成功，再设计不可绕过模块

最低要求：

- 干预位于最后 residual addition 之后；
- 高域耦合 gate 不允许自由回到 1；
- 固定 mask，只学习有上下界的全局/分组强度；
- 记录 ETA 实际门控，而不是只记录 DIDN gate；
- 检查上游激活是否放大补偿；
- 添加身份保持约束；
- pre/post 重新计算域与身份指标。

若通道语义不稳定，应升级到低秩域子空间残差化：

```text
z_domain = U_domain U_domain^T z
z_keep   = z - lambda * z_domain
```

并使删除分支能够预测域、保留分支承担身份损失，同时加入正交/去相关和身份保持项。

## 14. 正式论文需要的最小实验集合

| 对照 | 目的 |
| --- | --- |
| DCH baseline | 性能与耦合起点 |
| BN-FT | 排除单纯继续训练的影响 |
| IN-FT | 量化实例归一化贡献 |
| DIDN-noAdv | 量化选择性恢复贡献 |
| Clean-DIDN | 当前强基线 |
| ETA fixed | 验证离线先验本身 |
| ETA learnable | 复现 gate 打开问题 |
| XAI channels vs random channels | 验证解释的因果性 |
| ID-strong channel suppression | 反事实验证 |
| source-only vs four-domain prior | 展示目标泄漏影响，不用于正式训练 |

每组至少报告：

- Market mAP、Rank-1/5/10；
- source-only `etaD projection`、Domain Trace-F；
- Identity Trace-F、PID 1-NN；
- fresh linear/MLP domain probe；
- 实际 gate/投影强度；
- 3 个随机种子的均值与标准差。

## 15. 当前常用命令

### 15.1 Clean-DIDN

```bash
cd /root/reid-strong-baseline
python main_v2_dch_finetune_didn_clean.py
```

### 15.2 生成严格 source-only layer4 ETA 统计

```bash
python analysis_scripts/norm_disc_all_block.py \
  --source-only \
  --layer4-only \
  --image-height 256 \
  --image-width 128 \
  --weight-path /root/reid-strong-baseline/resnet50_model_120.pth \
  --out-dir /root/reid-strong-baseline/analysis_data/norm_disc_dch_source_only
```

### 15.3 Clean-DIDN+ETA

```bash
python main_v2_dch_finetune_didn_clean_eta.py
```

### 15.4 source-only 最终 embedding 诊断

```bash
python analysis_scripts/evaluate_xai_disentanglement.py \
  --model baseline=/root/reid-strong-baseline/resnet50_model_120.pth \
  --model clean_didn_ep10=/root/reid-strong-baseline/logs/v2_dch_finetune_didn_clean-20260711-2312/resnet50_model_10.pth \
  --output-dir /root/reid-strong-baseline/analysis_data/xai_source_only_clean_didn \
  --per-domain 3000 \
  --max-per-pid 4 \
  --probe-epochs 25 \
  --random-rank 8 \
  --random-removal-ratio 0.20
```

## 16. 关键文件索引

| 文件/目录 | 作用 |
| --- | --- |
| `resnet50_model_120.pth` | DCH 起始权重 |
| `main_v2_dch_finetune_didn.py` | 历史 DIDN/ETA 入口；当前代码已不同于历史66.0运行 |
| `main_v2_dch_finetune_didn_clean.py` | 67.6 Clean-DIDN 入口 |
| `main_v2_dch_finetune_didn_clean_eta.py` | 67.5 Clean-DIDN+ETA 入口 |
| `modeling/didn.py` | DIDN、ETA、BottleneckDIDN |
| `modeling/baseline_v2_dch.py` | backbone、冻结 BN 统计、DIDN/嵌入干预接线 |
| `layers/__init__.py` | ReID、DIDN 和 XAI 损失 |
| `engine/trainer.py` | 训练循环、GRL、conditional probe |
| `solver/build.py` | 差分学习率 |
| `analysis_scripts/norm_disc_all_block.py` | channel/block 耦合分析 |
| `analysis_scripts/evaluate_xai_disentanglement.py` | source-only 统一解耦诊断 |
| `analysis_data/norm_disc_dch_baseline/` | 旧四域基线分析，仅复现/描述 |
| `analysis_data/norm_disc_dch_source_only/` | 正式三源域 ETA 统计 |
| `analysis_data/xai_source_only_baseline_didn/` | 基线与旧 DIDN 诊断 |
| `analysis_data/xai_source_only_clean_didn/` | 基线与 Clean-DIDN 诊断 |
| `analysis_data/xai_source_only_baseline_fourier/` | Fourier 诊断 |
| `logs/v2_dch_finetune_didn_clean-20260711-2312/` | 67.6 权重与日志 |
| `logs/v2_dch_finetune_didn_clean_eta-20260712-0123/` | 67.5 权重与日志 |

## 17. 最终阶段判断

当前研究方向本身没有被否定。被否定的是以下过强假设：

```text
高 etaD channel = 可安全删除的域通道
自由 ETA gate = 能持续执行 XAI 抑制
mAP 提升 = 域—身份解耦成功
```

当前最可靠的技术资产有两项：

1. 一套较完整的 source-only block/channel 耦合测量与 probe 诊断；
2. 一个达到 67.6% mAP 的 Clean-DIDN 强基线。

下一阶段应将论文主线收敛为：

```text
source-only XAI 测量
→ 因果干预验证
→ 不可绕过的通道/子空间残差化
→ 身份保持
→ pre/post 解耦复测
→ 未见目标域性能验证
```

只有当 XAI 定向干预相对随机对照显著降低域耦合，同时保持身份指标并提高未见域 ReID，才能正式声称实现了“可解释的域—身份解耦”。
