# META Multi-Expert 实现分析报告

## 分析日期
2026-01-28

## 验证通过的部分 ✅

### 1. BN模式管理
- `_set_expert_bn_mode()` 正确实现train/eval模式切换
- 在forward之前调用，符合META原始代码
- 17个BN层（每个expert）的模式切换测试通过

### 2. MetaDomainSampler
- 每个batch只包含一个domain ✓
- Round-robin顺序：0 → 1 → 2 → 0 → 1 → ...  ✓

### 3. IN统计量收集
- 每个expert forward后立即收集 ✓
- 保持了per-sample的(N, C)形状 ✓
- 与META原始代码一致 ✓

### 4. EMD计算
- Wasserstein距离公式正确 ✓
- 形状处理正确 ✓

### 5. Loss计算
- 所有domain都能正常计算loss ✓
- Domain-specific expert classifier正确选择 ✓

## 训练性能

| Epoch | mAP | Rank-1 |
|-------|-----|--------|
| 10 | 22.4% | 44.7% |
| 20 | 30.0% | 54.4% |

预期性能（META原论文）：~35-40% mAP

## 配置差异分析

| 参数 | META原始 | 当前实现 | 影响 |
|------|---------|---------|------|
| Optimizer | SGD | Adam | 可能影响收敛特性 |
| BASE_LR | 0.04 | 0.00035 | 学习率差异~100x |
| WARMUP_ITERS | 500 | 10 | Warmup不足 |
| IMS_PER_BATCH | 64 | 128 | Batch size 2x |
| LR_SCHEDULER | CosineAnnealing | WarmupMultiStepLR | 不同的衰减模式 |
| FREEZE_ITERS | 500 | 0 | 缺少backbone冻结 |
| META_LOSS_WEIGHT | 1.0 (无缩放) | 0.5 | Metric loss权重减半 |

## 建议修复

### 优先级1：配置调整
1. **移除META_LOSS_WEIGHT缩放** - META原始代码中metric loss没有额外权重
2. **增加WARMUP_ITERS** - 从10增加到至少100-500
3. **考虑添加backbone冻结** - META原始代码冻结500 iters

### 优先级2：优化器选择
可以尝试使用SGD + 高学习率（0.04）来更接近META原始配置

### 优先级3：学习率调度
考虑使用CosineAnnealingLR以更好地匹配META训练曲线

## 测试验证

```python
# 验证BN模式设置
model._set_expert_bn_mode(0)  # Expert1 train, Expert2/3 eval
# 结果: Expert1 BN: 17 train, Expert2/3 BN: 17 eval 各 ✓

# 验证数据采样
for batch in train_loader:
    domain = batch[3]
    print(domain.unique())  # 每个batch只有一个unique domain ✓

# 验证loss计算
# Batch 0: domain=0, dominant=0, loss=47.89 ✓
# Batch 1: domain=1, dominant=1, loss=45.15 ✓
# Batch 2: domain=2, dominant=2, loss=42.89 ✓
```

## 结论

代码实现逻辑基本正确，性能差距主要来自配置差异（优化器、学习率、warmup）。
建议首先调整配置参数，特别是移除META_LOSS_WEIGHT的0.5缩放。
