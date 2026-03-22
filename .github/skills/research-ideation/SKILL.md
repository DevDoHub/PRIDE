---
name: research-ideation
description: "Systematic research direction design for novel papers. Use for: identifying creative research questions, developing theoretical frameworks, designing mathematical formulations, evaluating novelty and reproducibility, structuring literature positioning. Provides clear constraints and structured reasoning to guide innovation without speculation."
argument-hint: "What research problem or domain are you working in?"
---

# Research Ideation: Systematic Innovation Framework

> 为研究者找到好的研究想法、理论框架、数学公式，产出创新的会议/期刊论文。通过结构化约束和清晰的评估准则，避免AI乱说。

## 核心目标

创意研究方向需要**系统性而非灵感**。本框架通过五层递进式分析，帮助：
1. **发现真实的研究缝隙** (gap) — 文献位置、已解决/未解决的子问题
2. **设计创新的解决方案** — 理论框架、数学形式、关键洞察
3. **评估方案的价值** — 新颖性、可复现性、影响力
4. **规划验证路径** — 实验/理论证明、对标范围

## 使用方式

### 快速启动：研究问题诊断

```
@copilot /research-ideation <你的研究方向或问题描述>

示例：
- "行人重识别中的域泛化"
- "视觉Transformer的稀疏训练"
- "时间序列异常检测的自适应阈值"
```

### 深度工作流：从问题到论文框架

需要逐步完整的研究设计，分别执行这五个步骤。本框架会要求你在每步验证和决策。

## 工作流：五层递进式设计

### 第一层：学术背景与缝隙识别 (Literature & Gap)

**目标**：清晰界定为什么这个问题值得研究

**约束**：
- 每个陈述都需要文献支撑或论文证据
- Gap 必须是**特定的子问题**，而非泛泛而谈
- 区分：已广泛认知的困难 vs. 被忽略的角度

**执行**：
1. **陈述问题域** (学科、应用场景)
2. **列举已有解决方案** (关键方法、算法、数据集)
3. **识别三个**显著的局限/缝隙：
   - L1: 现有方法的理论或经验局限
   - L2: 特定应用场景下的失效案例
   - L3: 获取足够数据或计算资源的困难
4. **选择主攻缝隙** — 哪一个既新颖又有影响力？

**输出示例**：
- Problem: 跨域行人重识别中，不同数据集的域偏移导致特征泛化性差
- SOTA: 对抗学习(DANN)、自适应聚类、元学习
- Gap选择: 现有方法依赖大规模无标签目标域数据，zero-shot泛化效果差

---

### 第二层：核心创意与理论框架 (Innovation & Theory)

**目标**：从缝隙提炼出可执行的创新想法和理论支撑

**约束**：
- 创意必须是**可以用数学形式化**的
- 避免修饰词堆砌 (e.g. "深度学习" ≠ 创意)
- 需要清楚说明：这个想法比现有方案好在哪一条关键原理上

**执行**：
1. **提出核心洞察** (1-2句)
   - "为什么旧方法不行？"
   - "换一个角度会怎样？"
   
2. **选择一个理论视角**，参考 [理论框架库](./references/theory-perspectives.md)
   - 信息论 (Information Bottleneck, 最小充分统计量)
   - 鲁棒性 (稳定性、扰动分析、lipschitz常数)
   - 博弈论/优化 (均衡、纳什、pareto前沿)
   - 微分几何 (流形、测地线)
   - 因果推理 (干预、反事实)

3. **草稿理论主张** 
   - 前置条件 (问题的假设)
   - 主张 (理论命题)
   - 推论 (可验证的后果)

4. **设计关键实验子问题**
   - 该理论的核心启示是什么？
   - 如何用实验证伪它？

**输出示例**：
- Insight: 跨域损失边界大的本质是特征空间中不同域样本的类内分布错位
- Theory: 从信息瓶颈角度，通过在公共编码空间强制类内紧凑，可最小化余弦距离
- Claim: 若采用"域不变聚合+域特定适配器"分解，则适配器梯度应自然吸收域特征，使backbone学到域无关特征
- Falsifiable: 当移除adapter时，性能应严重下降；当冻结adapter令其无法学习时，跨域精度应保持

---

### 第三层：数学形式化 (Mathematical Formulation)

**目标**：将理论转化为可实现的数学形式

**约束**：
- 每个符号都要定义清楚 (不允许重载)
- 损失函数的量纲必须一致 (不能直接加标量和向量)
- 需要指明优化策略 (SGD/Adam, 学习率调度, 梯度流向)

**执行**：参考 [数学建模检查清单](./references/math-checklist.md)

1. **定义问题空间**
   - 输入: $\mathbf{x} \in \mathcal{X}$，标签 $y \in \mathcal{Y}$，域 $d \in \mathcal{D}$
   - 目标：$\min_\theta \mathcal{L}(\theta)$

2. **设计模型架构**
   ```
   描述数据流：input → module1 → module2 → ... → output
   指明每层的参数数量、维数、非线性激活
   ```

3. **设计目标函数**
   - 主损失 (必有)
   - 辅助损失 (正则化、约束项)
   - 加权组合与权重的物理意义

4. **指定优化策略**
   - 优化器选择 (SGD vs Adam) 与原因
   - 学习率、warmup、衰减计划
   - 梯度流向分析 (哪些参数接收哪些梯度)

**输出示例**：
```
特征f_inv ∈ ℝ^2048 = backbone(x)
残差r_k ∈ ℝ^2048 = adapter_k(stopgrad(f_inv)) 
特征f_k = f_inv + r_k
损失L = Σ CE(clf(BN(f_k)), y) + CE(clf_agg(BN(f_inv)), y) 
      + λ_reg · Σ ||r_k||²_2
优化: SGD lr=0.08, backbone和adapter都更新，但adapter的梯度流来自f_k项
```

---

### 第四层：实验设计与对标 (Experimental Validation)

**目标**：制定可复现的验证计划，明确对标的baseline

**约束**：
- Baseline 必须是**相同的backbone和预处理下**的已发论文结果
- 必须指定数据集划分 (train/val/test，是否有重叠)
- 报告指标的**标准差或多次运行的置信区间**

**执行**：参考 [实验清单](./references/experiment-checklist.md)

1. **数据集与协议**
   - 源域和目标域的选择
   - 类数、样本数、划分比例
   - 是否是zero-shot、few-shot、还是full supervised

2. **Baseline 选择**
   - 同backbone的SOTA方法 (文献证据)
   - 简单baseline (无创新的标准流程)
   - 消融实验 (验证设计选择的必要性)

3. **关键实验**
   - 主实验 (验证方法是否有效)
   - 消融实验 (每个模块的贡献)
   - 分析实验 (可视化、鲁棒性、边界案例)

4. **指标与报告**
   - 主指标 (如Rank-1准确率、mAP)
   - 次指标 (如Rank-5, Rank-10)
   - 报告形式 (表格、曲线、混淆矩阵)

**输出示例**：
- Backbone: ResNet-50 (ImageNet预训练)
- Baselines: DANN (ICML'15) mAP=41.2, 本法前驱 (v1) mAP=45.8
- 主实验: v2 在Market-1501 zero-shot上 mAP≥46.5 (±0.3, 3次运行)
- 消融: 移除adapter→mAP=44.1; 移除residual正则→mAP=45.2

---

### 第五层：论文定位与新颖性论证 (Paper Positioning)

**目标**：为论文撰写明确的新颖性主张和价值定位

**约束**：
- 新颖性陈述必须清楚说明：相比哪个工作，在哪个维度有进步
- 成果陈述避免夸大 (如"首次" "最好"仅在明确条件下成立)
- 明确指出该工作的局限和未来方向

**执行**：

1. **设定对比基准**
   - 直接对标的前驱工作
   - 定性和定量的改进点

2. **明确新颖性维度** (选择≥2个)
   - 新的理论视角 (e.g. 信息论角度的编码分解)
   - 新的方法设计 (e.g. 原生的architecture)
   - 新的经验结果 (e.g. 首次在某数据集组合上达到的性能)

3. **撰写核心贡献陈述**
   ```
   C1. 理论贡献：从[框架]角度，我们证明了[主张]
   C2. 方法贡献：提出[设计]，相比[基准]在[指标]上提升X%
   C3. 经验贡献：首次在[数据集/场景]上达到[性能指标]
   ```

4. **声明局限与边界**
   - 方法的假设条件 (什么场景下适用)
   - 已知的失效案例
   - 计算成本 (参数数、FLOPs)

**输出示例**：
- C1: 信息瓶颈框架下的编码分解确保了bone特征域无关性
- C2: 相比V1对抗学习，V2通过stop-gradient adapter和残差正则，显著简化且稳定性更好
- C3: 在零shot跨域行人重识别上首次达到mAP 48.2%，超过现有SOTA 2.3%
- 边界：需要有源域标认训练数据；不适用于极低分辨率或对抗扰动场景

---

## 每层的决策点

| 层 | 关键决策 | 
|----|---------|
| 背景 | 这是真实的研究gap还是伪问题？ |
| 创意 | 理论视角合法吗？能推导出新的方法吗？ |
| 数学 | 形式化能否被实现？梯度流向合理吗？ |
| 实验 | Baseline公平吗？数据集选择足够严格吗？ |
| 定位 | 新颖性说法能经得起审稿压力吗？ |

---

## 反模式与陷阱

❌ **说不出为什么好**：论文方法效果好，但理论解释模糊  
✅ 先从理论洞察出发，再设计方法

❌ **方法堆砌**：加了特征融合、注意力、蒸馏……但毫无关联  
✅ 每个模块都应来自理论框架的推论

❌ **Baseline不公平**：对标的是不同backbone、不同预处理的论文  
✅ 必须控制backbone、超参、数据增强，使对比可控

❌ **实验不充分**：仅运行一次，无置信区间  
✅ 至少3次独立运行，报告均值和标准差

❌ **过度宣传**：声称"首次" "最优"，但条件未说明  
✅ 明确指出数据集、主干网、训练协议的限定条件

---

## 快速参考

- [理论框架库](./references/theory-perspectives.md) — 十种常见理论视角
- [数学建模检查清单](./references/math-checklist.md) — 符号、梯度、量纲检查
- [实验清单](./references/experiment-checklist.md) — Baseline选择、数据集协议、指标报告
- [论文精炼模板](./templates/contribution-statement.md) — 快速生成贡献陈述
