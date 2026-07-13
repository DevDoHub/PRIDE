# 可解释域泛化行人重识别实验转接文档

> 项目目录：`/root/reid-strong-baseline`  
> 当前研究主题：可解释人工智能（XAI）与域泛化行人重识别（DG-ReID）  
> 文档目的：让接手者能够理解研究动机、复现现有分析与微调实验，并继续完成真正可验证的域—身份解耦方法。

## 1. 一句话概括当前工作

本实验先定量分析 ResNet-50 各个 block、各个 channel 与 `domain ID`、`person ID` 的耦合程度，再利用分析结果对域相关特征进行定向抑制、对身份相关特征进行保护，从而得到兼具可解释性和跨域泛化能力的 ReID 表征。

目前已完成“定位耦合位置”和第一版“分析结果驱动微调”。第一版微调在 `layer4` 中加入了 DIDN 和 η² 引导空间门控，但现有门控缺少不可绕过的约束，网络能够通过打开门控、放大上游激活或使用其他路径补偿抑制。因此虽然部分域耦合指标下降，尚不能证明已经实现真正的域—身份解耦，性能收益也不稳定。

## 2. 实验协议（务必先确认）

当前主实验采用三源域训练、单目标域测试：

| 用途 | 数据集 | 代码中的 domain ID |
| --- | --- | ---: |
| 训练源域 | MSMT17 | 0 |
| 训练源域 | CUHK-SYSU | 1 |
| 训练源域 | CUHK03 | 2 |
| 测试目标域 | Market1501 | 3（仅测试数据结构中使用） |

对应数据集实现为：

`data/datasets/msmt17_cuhksysu_cuhk03_market1501.py`

当前微调入口虽然把数据集名称写成 `('msmt17_cuhksysu_cuhk03_market1501')`，该组合数据集内部实际定义的仍是：

- MSMT17、CUHK-SYSU、CUHK03 进入训练集；
- Market1501 的 query/gallery 仅用于测试；
- 训练域数量为 3。

当前基线权重为：

`/root/reid-strong-baseline/resnet50_model_120.pth`

该权重是基于 **CUHK03 + CUHK-SYSU + MSMT17 训练、Market1501 测试** 的权重。基线日志 `logs/v2_dch-20260322-0230/log.txt` 记录的 Market1501 结果为：

| 模型 | mAP | Rank-1 | Rank-5 | Rank-10 |
| --- | ---: | ---: | ---: | ---: |
| DCH 基线（epoch 120） | 64.3% | 81.5% | 91.2% | 94.1% |

## 3. 研究动机

域泛化 ReID 的关键矛盾是：特征中既包含可泛化的身份信息，也包含相机风格、分辨率、光照、背景、数据集采集方式等域信息；二者往往混合在相同的 channel 和 block 中。

常规的 IN、IBN 或风格扰动方法通常统一处理特征统计量，存在两个问题：

1. 域信息没有均匀分布在全部通道中，统一处理会误伤身份判别通道；
2. 模型性能变化无法说明“到底去除了哪些域信息、保留了哪些身份信息”。

因此，本工作的核心不是简单增加一个归一化模块，而是构建一条可解释闭环：

1. **测量**：找出域耦合严重的 block/channel；
2. **干预**：仅对这些域相关成分施加抑制；
3. **保护**：保留身份相关成分；
4. **复测**：用同一套指标证明域耦合下降且身份信号没有被破坏；
5. **验证**：观察这种结构变化能否带来未见目标域上的 ReID 提升。

最终需要回答的研究问题是：**域信息在 ReID 网络的什么位置形成，哪些域信息与身份信息发生混合，以及能否根据可解释测量结果实施不可绕过、可验证的定向解耦。**

## 4. 当前分析方法

分析代码位于：

- `analysis_scripts/analyze_eta_squared_mmcc.py`
- `analysis_scripts/norm_disc_all_block.py`

分析覆盖 ResNet-50 的 16 个 bottleneck block：`layer1` 的 3 个、`layer2` 的 4 个、`layer3` 的 6 个、`layer4` 的 3 个。通过 forward hook 获取每个 block 输出，对空间维进行 GAP，得到每张图的 channel 向量。

### 4.1 数据平衡

当前分析脚本加载四个域：MSMT17、CUHK03、CUHK-SYSU、Market1501。处理方式为：

1. 每个 `(domain, PID)` 最多保留 10 张图；
2. 再把四个域下采样到共同最小样本量；
3. 固定随机种子 42；
4. 当前汇总结果每个模型共使用 26,912 张图。

这样做用于避免大数据集样本数量直接支配方差统计。

### 4.2 channel 级统计

每个 channel 主要计算以下指标：

- `eta2_domain`：域标签解释的方差比例，越高表示越依赖域；
- `eta2_id`：域内 PID 解释的方差比例，越高表示越包含身份信息；
- `F_domain`：域间均方与域内均方之比；
- `sigma_b_dom`：域间绝对信号强度；
- `sigma_b_id`：域内 PID 间绝对信号强度；
- `gap_std`、`zero_rate`：识别近死通道，防止低能量通道因比例指标虚高而被误判；
- `loading`：channel 对 block 联合域判别方向的贡献；
- `ratio_DI = F_domain / max(F_id, 1)`：域信号相对身份信号的优先程度。

`eta2_id` 已去除域内只有一张图的 PID，避免 singleton 把身份效应量系统性抬高。可靠通道判定条件为：`gap_std >= 1e-3` 且 `zero_rate <= 0.995`。

脚本使用阈值 0.10 将通道分为：

- `DomainSpecific`：域强、ID 弱；
- `IDRelevant`：域弱、ID 强；
- `Mixed`：域强、ID 也强，是当前真正需要解耦的部分；
- `Noise`：域弱、ID 也弱。

### 4.3 block 级统计

单 channel 指标无法发现多个通道组合后形成的域子空间，因此还计算：

- `eta2_dom_proj`：block 的联合域判别子空间 η²；
- `trace_F_dom`：block 级多变量域判别强度；
- `eta2_id_proj`：域内身份联合判别强度；
- `trace_F_id`：block 级身份 trace-F。

判断 block 是否存在严重域耦合时，不能只看 `etaD_mean`，必须同时看 `eta2_dom_proj`。例如最后一个 block 的平均单通道域效应较低，但多个 channel 联合后仍能非常准确地区分域。

## 5. 已得到的耦合结论

基线分析结果位于：

`analysis_data/norm_disc_dch_baseline/`

总表为：

`analysis_data/norm_disc_dch_baseline/summary.txt`

### 5.1 block 级结论

最需要干预的是 `layer3` 后半段和整个 `layer4`，尤其是 `layer4.1`、`layer4.2`：

| block | etaD mean | etaD joint projection | etaI joint projection | Mixed channel | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| layer3.3 | 0.2743 | 0.9650 | 0.7348 | 814/1024 | 域耦合已经很强 |
| layer3.4 | 0.2717 | 0.9475 | 0.7410 | 826/1024 | 持续高耦合 |
| layer3.5 | 0.3008 | 0.9722 | 0.7528 | 848/1024 | layer3 中最严重之一 |
| layer3.6 | 0.2837 | 0.9748 | 0.7656 | 845/1024 | 进入 layer4 前域信息仍很强 |
| layer4.1 | 0.3906 | 0.9618 | 0.8216 | 1935/2048 | 平均域效应最高，94.5% 通道为 Mixed |
| layer4.2 | 0.3425 | 0.9610 | 0.8816 | 1873/2048 | 域和身份高度混合 |
| layer4.3 | 0.0743 | 0.9621 | 0.9250 | 485/2048 | 单通道看似去域，但联合域子空间仍然极强 |

这里最重要的发现是：**问题主要不是存在大量纯 `DomainSpecific` 通道，而是大量通道同时携带域和身份信息。** 当前四象限阈值下，以上 block 的 `DomainSpecific` 数均为 0，而 `Mixed` 数量很大。因此不能粗暴删除所有域相关 channel，必须在 Mixed 特征中分离域方向并保留身份方向。

### 5.2 layer4 的代表性高域耦合 channel

以下 channel 来自基线 CSV 中可靠通道的 `ratio_DI` 高值排序，仅用于快速定位；完整排序以各 block 的 `*_channels.csv` 为准。

| block | 代表性高耦合 channel |
| --- | --- |
| layer4.1 | 624, 1501, 1261, 260, 1839, 476, 1165, 702, 211, 1616 |
| layer4.2 | 260, 1839, 62, 1589, 1337, 182, 1165, 1793, 1475, 1037 |
| layer4.3 | 1117, 1501, 38, 1111, 938, 260, 1839, 646, 113, 640 |

部分 channel 会跨 block 重复出现，例如 260、1501、1839，这说明相应域信号不是某一层的偶然峰值，而可能沿残差网络持续传播。

不要只按 `eta2_domain` 排序后直接抑制。推荐联合使用：可靠性过滤、`F_domain`、`ratio_DI`、`loading` 和身份绝对信号 `sigma_b_id`。否则可能误伤虽然域效应高、但对身份也很重要的 Mixed channel。

## 6. 当前微调方案

微调入口：

`main_v2_dch_finetune_didn.py`

配置文件：

`configs/multi_domain_dch_finetune_didn.yml`

模块实现：

`modeling/didn.py`

接线位置：

- `modeling/baseline_v2_dch.py`：构建 DIDN layer4、读取 η² 统计、收集辅助输出；
- `layers/__init__.py`：计算 DIDN 对抗域分类损失；
- `engine/trainer.py`：更新 GRL 系数、训练与梯度裁剪；
- `solver/build.py`：给 gate、domain classifier 和 η gate 设置独立学习率。

### 6.1 权重迁移与冻结策略

微调从 `/root/reid-strong-baseline/resnet50_model_120.pth` 开始：

- shape 一致的卷积权重直接继承；
- DIDN 的 affine `weight/bias` 继承原 BN 参数；
- DIDN 新增的 `gate_net/domain_clf` 随机初始化；
- 原 BN 的 running mean/variance 被跳过；
- `layer1`—`layer3` 冻结；
- `layer4`、聚合 BNNeck 和 expert BNNeck 可训练；
- 当前训练 10 个 epoch。

### 6.2 模块一：DIDN

DIDN 先执行实例归一化，再利用输入相关门控选择性恢复均值和标准差：

```text
x_norm = (x - mu) / sigma
g = gate_net([mu, sigma])
x_out = x_norm * (gamma + g_sigma * sigma)
        + (beta + g_mu * mu)
```

训练时用 `x_out` 的均值和方差进行域分类，并通过 GRL 反向梯度，试图让输出无法预测训练源域。配置中的对抗损失权重为 0.1，GRL 系数按 DANN 方式从 0 增长到 1。

### 6.3 模块二：η² 引导空间门控（ETA gate）

每个 layer4 block 输出后加入逐通道 depthwise 1×1 gate：

```text
gate(b,c,h,w) = sigmoid(w_c * x(b,c,h,w) + b_c)
out = x * gate
```

其中门控 bias 使用离线分析先验初始化：

```text
b_c = 0.5 * eta2_id[c] - 0.5 * eta2_domain[c]
```

目标是让 ID 强、域弱的 channel 初始更开放，让域强、ID 弱的 channel 初始更受抑制。统计来源为：

`analysis_data/norm_disc_dch_baseline/block_layer4_*_channels.csv`

## 7. 当前进展与效果判断

### 7.1 检索性能

已有多次 DIDN 微调运行，结果存在较大波动。较完整运行的 Market1501 mAP 最好约为 65.9%—66.0%，部分后续尝试下降至约 57%—62%。例如：

| 实验 | Market1501 mAP | Rank-1 | 备注 |
| --- | ---: | ---: | --- |
| DCH 基线 | 64.3% | 81.5% | 原始权重 epoch 120 |
| DIDN 某次完整运行 | 65.9% | 85.5% | `logs/v2_dch_finetune_didn-20260710-0556/`，epoch 10 |
| DIDN 某次最好 epoch | 66.0% | 85.7% | `logs/v2_dch_finetune_didn-20260710-2135/`，epoch 3 |

这些运行未必只改变单一变量，因此不能直接作为正式消融结论，但足以说明：当前 DIDN+ETA 没有表现出稳定、明确地优于简单 IN 的优势。

### 7.2 解耦指标的前后变化

已有 epoch 3 DIDN 权重的复测结果：

`analysis_data/norm_disc_didn_ep3/summary.txt`

与 DCH 基线相比：

| block | etaD mean：基线 → DIDN ep3 | etaD projection：基线 → DIDN ep3 | 观察 |
| --- | --- | --- | --- |
| layer4.1 | 0.3906 → 0.3637 | 0.9618 → 0.9351 | 有下降，但联合域信息仍强 |
| layer4.2 | 0.3425 → 0.2786 | 0.9610 → 0.9169 | 有下降，但尚未解耦 |
| layer4.3 | 0.0743 → 0.0449 | 0.9621 → 0.8250 | 降幅较明显，但域子空间仍可辨 |

同时，`layer3.2`—`layer3.5` 的平均域 η² 反而上升，例如 `layer3.3` 从 0.2743 升至 0.3412。由于 layer3 在该微调中被冻结，这提示后层变化、归一化方式和最终优化目标可能让域信息重新组织或从未干预路径中被利用。不能只报告 layer4 指标下降，必须报告全网络 pre/post coupling profile。

### 7.3 当前方案为什么没有实现真正解耦

当前主要问题不是模块没有运行，而是其干预很容易被网络补偿或绕开：

1. **ETA 只是可学习乘法门，没有显式抑制目标。** η² 只用于初始化 bias，训练后没有损失要求高域 channel 始终关闭，也没有约束门控排序保持与离线先验一致。
2. **初始先验本身很弱。** `0.5*(etaI-etaD)` 的值域较小，经过 sigmoid 后多数 gate 仍接近 0.5，域强 channel 并未被强制压低。
3. **乘法门可被尺度补偿。** 上游卷积可以增大激活，下游层也可以增大权重，从而抵消 `x * gate` 的衰减。
4. **门控可主动打开。** ReID 主任务损失直接推动所有有利于训练集识别的路径，包括域捷径；若域特征能降低源域训练损失，gate 会学习放行。
5. **DIDN 的对抗约束与 ETA 没有形成同一因果闭环。** 域分类器作用在每个 DIDN 的 `x_out`，ETA 则作用在 block 残差相加和 ReLU 之后；当前没有直接损失验证 ETA 输出中的域信息。
6. **Mixed channel 无法靠标量门控真正拆分。** 一个 channel 同时含域与身份信号时，标量缩小会同时削弱二者。真正需要处理的是 channel 联合空间中的域方向，而不只是 channel 开/关。
7. **对抗损失数值不能单独证明成功。** 某些日志中三域交叉熵长期约为 `1.098 ≈ ln(3)`，只能说明当前域分类器接近随机猜测，不能区分“特征真正域不变”和“分类器没有学会”；必须增加冻结 probe 复测。

因此当前最准确的结论是：**第一版方法实现了可解释先验注入，但尚未形成不可绕过、可验证的解耦机制。**

## 8. DIDN 的论文创新边界

DIDN 是上一篇工作的创新点，本工作不能把 DIDN 原结构、公式和叙事直接作为新的核心贡献。可以保留的不是原模块外形，而是以下思想：

- 域统计与身份统计不应被统一删除；
- 解耦应当同时包含“域抑制”和“身份保护”；
- 域预测/对抗信号可以作为训练监督之一。

新工作需要把方法重塑为“**由解释性测量驱动的域子空间干预**”，使贡献从“新的归一化门控”转向：

1. 可解释地定位域—身份耦合；
2. 将定位结果变成结构化、不可绕过的干预；
3. 用干预前后统计和反事实实验验证因果效果。

方法命名、模块结构、核心公式和消融主线都应与原 DIDN 清楚区分。DIDN 可作为前置工作、思想来源或对照组，而不是新方法主体。

## 9. 建议的下一步主线：从 channel gate 改为域子空间干预

### 9.1 首先修正实验协议

当前分析脚本把 Market1501 加入四域统计，而且计算 Market1501 的 PID 效应；随后这些统计又用于 ETA gate 初始化。若该先验参与训练或模型选择，这在严格 DG 协议下属于使用目标域数据，尤其使用目标域 PID 会构成明显信息泄漏。

接手后应保留两套结果：

- **旧四域分析**：仅用于复现现有诊断，目录继续使用 `norm_disc_dch_baseline`；
- **正式 source-only 分析**：只使用 MSMT17、CUHK-SYSU、CUHK03，重新计算统计并写入新的独立目录，所有训练先验只能来自该目录。

Market1501 只能在模型和超参数完全确定后进行最终测试。若需要选超参数，应在三个源域之间采用 leave-one-source-domain-out 验证。

### 9.2 推荐机制

建议在选定 block 的完整输出（残差相加之后）或最终 embedding 前显式估计低秩域子空间 `U_d`，然后执行：

```text
f_domain = U_d U_d^T f
f_invariant = f - lambda * f_domain
```

关键设计要求：

- `U_d` 只能由源域统计学习；
- 干预点放在残差合并后，避免 identity branch 绕过；
- `lambda` 使用固定值、受界参数或强先验约束，不能无约束地退化到 0；
- 域抑制作用于多通道联合方向，可以处理 Mixed channel；
- 同时添加身份保持约束，避免直接删除共享于域和身份的有效方向。

可使用的训练目标为：

```text
L = L_ReID
  + lambda_dom * L_domain_suppression
  + lambda_id  * L_identity_preservation
  + lambda_rank * L_subspace_compactness
```

其中：

- `L_domain_suppression`：抑制投影后特征的源域可分性；
- `L_identity_preservation`：保证投影前后同一 PID 的度量结构或 logits 一致；
- `L_subspace_compactness`：让域子空间低秩、稳定且便于解释。

### 9.3 如果继续使用 ETA gate，最低限度应增加的约束

若短期内不重写子空间方法，建议先做一个“不可自由打开”的门控版本：

1. gate 直接由 source-only 统计生成并冻结，作为固定基线；
2. 或将可学习 gate 限制在先验附近，添加 `L_prior = ||g-g_prior||`；
3. 对高 `ratio_DI` 通道添加显式上界或单调排序约束；
4. 在 ETA 输出之后训练独立域 probe，而不是只监督 DIDN 内部输出；
5. 记录每个 block 的 gate 分布及高耦合通道 gate，确认它们是否真的被压低；
6. 做激活尺度检查，验证上游是否通过放大 `x` 抵消 gate；
7. 至少比较固定 gate、可学习 gate、随机 gate、全 1 gate 四个对照。

固定 gate 虽然可能不是最终方法，但能直接检验“离线分析得到的通道排序是否真的具有干预价值”。

## 10. 推荐实验顺序

接手后建议严格按以下顺序推进，避免多个模块同时变化后无法归因。

### 阶段 A：复现与协议清理

1. 复现 DCH 权重在 Market1501 上的 64.3% mAP / 81.5% Rank-1；
2. 复现现有四域 block/channel 分析；
3. 新建 source-only 分析结果，不读取 Market1501；
4. 对比四域与 source-only 排名的一致性，检查高耦合 channel 是否稳定。

### 阶段 B：验证分析是否可干预

1. 仅在 `layer4.1` 使用固定 channel gate；
2. 扩展到 `layer4.1 + layer4.2`；
3. 比较 channel 随机抑制、按 `etaD` 抑制、按 `ratio_DI` 抑制；
4. 对每种设置同时报告 Market mAP/Rank-1、全 block `etaD projection` 和 `etaI projection`。

### 阶段 C：新方法验证

1. 用低秩域子空间投影替代自由 channel gate；
2. 加入身份保持项；
3. 做 layer3 后半段与 layer4 的位置消融；
4. 用冻结域 probe 验证投影后特征；
5. 最终进行不同训练/测试组合的 DG-ReID 标准评估。

## 11. 必须保留的消融和诊断

正式结果至少需要以下对照：

| 对照 | 用途 |
| --- | --- |
| DCH baseline | 原始性能与耦合基线 |
| DIDN only | 判断旧思想单独效果 |
| ETA only | 判断离线解释先验是否有效 |
| DIDN + ETA | 复现当前方案 |
| Random channels | 排除“任意正则化都有效” |
| ID-strong channels suppression | 反事实验证通道解释是否正确 |
| Fixed gate vs learnable gate | 验证是否存在 gate 绕过 |
| Source-only vs four-domain prior | 检查目标域泄漏带来的虚假收益 |

每次实验除 mAP/CMC 外，还要保存：

- 16 个 block 的 pre/post `etaD_mean`、`etaD_proj`、`etaI_proj`；
- 高耦合 channel 的激活、gate 值和排序变化；
- 冻结 linear/MLP domain probe 的准确率；
- PID probe 或 ReID 指标，确认身份信息未被同时删除；
- 至少 3 个随机种子的均值和标准差。

## 12. 复现入口与常用命令

运行当前 DIDN+ETA 微调：

```bash
cd /root/reid-strong-baseline
python main_v2_dch_finetune_didn.py
```

使用指定权重重新分析全部 block：

```bash
cd /root/reid-strong-baseline
python analysis_scripts/norm_disc_all_block.py \
  --weight-path /path/to/resnet50_model_x.pth \
  --out-dir /root/reid-strong-baseline/analysis_data/new_analysis
```

旧版 η² 图表分析：

```bash
cd /root/reid-strong-baseline
python analysis_scripts/analyze_eta_squared_mmcc.py \
  --weight-path /path/to/model.pth \
  --out-dir /root/reid-strong-baseline/analysis_data/new_eta2
```

注意：在 source-only 分析脚本完成前，上述两个原始脚本默认都会读取 Market1501，不能把其输出直接用于正式 DG 训练。

## 13. 关键文件索引

| 路径 | 作用 |
| --- | --- |
| `main_v2_dch_finetune_didn.py` | 当前微调入口、权重迁移和冻结策略 |
| `configs/multi_domain_dch_finetune_didn.yml` | DIDN 微调配置 |
| `modeling/didn.py` | DIDN、ETA gate、BottleneckDIDN |
| `modeling/baseline_v2_dch.py` | layer4 DIDN 接线与辅助输出收集 |
| `layers/__init__.py` | ReID 主损失与 DIDN 对抗域损失 |
| `engine/trainer.py` | GRL 调度、AMP、梯度裁剪和训练循环 |
| `solver/build.py` | DIDN/gate/conv 的差分学习率 |
| `analysis_scripts/analyze_eta_squared_mmcc.py` | 基础 η² 分析与可视化 |
| `analysis_scripts/norm_disc_all_block.py` | 当前主要的全 block/channel 判别分析 |
| `analysis_data/norm_disc_dch_baseline/` | DCH 基线耦合结果 |
| `analysis_data/norm_disc_didn_ep3/` | DIDN epoch 3 的复测结果 |
| `logs/v2_dch_finetune_didn-*` | 多次 DIDN 微调日志和权重 |

## 14. 交接结论

当前项目最有价值的部分是已经形成了一套较完整的 channel/block 耦合测量方法，并明确发现：

1. 域信息从 `layer3` 后半段开始显著增强；
2. `layer4.1` 和 `layer4.2` 存在最严重的单通道域—身份混合；
3. `layer4.3` 的平均域效应下降，但联合域子空间仍高度可分；
4. 因而问题本质是 Mixed 特征中的方向解耦，而不是删除少量纯域通道。

当前 DIDN+ETA 是一次有价值的探索，但 ETA 只提供初始化，网络可以通过参数学习和尺度补偿绕过抑制；DIDN 又属于上一篇工作的创新，不能直接作为本工作的核心贡献。下一阶段应当把研究主线收敛为：**source-only 可解释统计 → 域子空间定位 → 不可绕过的投影干预 → 身份保持 → 全网络复测和反事实验证**。

只有当干预后域 probe、`etaD_proj` 和域耦合通道显著下降，同时 `etaI_proj`、PID 判别能力和目标域 ReID 性能得到保持或提升，才能声称实现了真正的域—身份解耦。
