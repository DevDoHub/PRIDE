# 关键发现汇总

## 🔴 Critical Findings

### Finding-001: 凸包限制确认 ✅
**发现时间**: 2026-02-01  
**结论**: Expert融合分支受限于凸包约束，Oracle最优(59.6%) << Agg单分支(68.4%)

**数据支撑**:
- Expert1: 17.4%, Expert2: 59.3%, Expert3: 29.7%
- 最优线性组合 (0, 0.8, 0.2) = 59.6%
- Aggregation单分支: **68.4%**

**根因**: 
- Agg处理全局13742 IDs，信息密度高
- Expert各处理域内ID (1041/11934/767)，难以泛化到Market1501
- F_final知识蒸馏未产生正效果

---

### Finding-002: BN Bug - bottleneck_f_final_test
**发现时间**: 2026-02-02  
**问题**: 推理用的 `bottleneck_f_final_test` BN从未训练，running stats全零

**症状**: feat_final推理 mAP = 0.9%  
**修复**: 训练/推理共用 `bottleneck_f_final`（去掉test分支）  
**结果**: feat_final 0.9% → 30.7% mAP

**代码位置**: `modeling/baseline.py` L211-236

---

### Finding-003: Feature Dropout 过度正则化
**发现时间**: 2026-02-16  
**问题**: 我们添加了 `Dropout(p=0.2)`，但META原始代码没有

**影响**: 可能削弱Expert分类器学习能力  
**修复**: 已移除  
**验证**: 待重新训练确认

---

### Finding-004: Expert2 梯度爆炸
**发现时间**: 2026-02-16 (训练失败案例)  
**触发条件**: 移除 gradient clipping

**症状**:
- Expert2 (CUHK-SYSU, 11934类) classifier梯度爆炸
- `loss_cls_expert` 固定在 ln(11934) = 9.3871
- 10 epoch mAP: 0.4%

**修复**: gradient clipping `max_norm=5.0` (比之前2.0更宽松)

---

### Finding-005: concat推理拖累性能（旧模型）
**发现时间**: 2026-02-16  
**现象**: 旧checkpoint用concat推理反而降20% mAP

| 模式 | mAP | R1 | 耗时 |
|------|-----|-----|------|
| Agg-only 2048d | 68.4% | 84.6% | 25s |
| concat 4096d | 48.2% | 75.2% | 74s |

**根因**: 旧模型的 `bottleneck_f_final` BN质量差（训练时只在部分数据更新），F_final特征是噪声

**解决方案**: 
- 训练阶段快速评估用 `_agg_only_eval=True`
- 新训练的模型再验证concat效果

---

## 🟡 Implementation Differences vs META

### META原始 vs 我们的实现

| 项目 | META原始 | 我们的实现 | 状态 |
|------|----------|-----------|------|
| Feature Dropout | ❌ 无 | ✅ 有 (0.2) | 🔧 已移除 |
| Gradient Clipping | ❌ 无 | ✅ 有 (2.0) | 🔧 改5.0 |
| 推理输出 | concat 4096d | agg-only 2048d | 🔧 双模式 |
| torch.no_grad() | 表面无 | 有 | ✅ 等价 |
| BN mode管理 | ✅ 有 | ✅ 有 | ✅ 相同 |
| Loss结构 | 6-way | 6-way | ✅ 相同 |
| Pool类型 | avgpool | avgpool | ✅ 相同 |

---

## 📊 Performance Summary

### 旧模型 Baseline (resnet50_model_110.pth)
```
配置: WITH Dropout(0.2), Gradient Clip 2.0, 110/120 epochs
数据: MSMT17+CUHK-SYSU+CUHK03 → Market1501

Expert1:   17.4% mAP  (MSMT17,    1041 IDs)
Expert2:   59.3% mAP  (CUHK-SYSU, 11934 IDs) ← 最强Expert
Expert3:   29.7% mAP  (CUHK03,    767 IDs)
Agg:       68.4% mAP  (Global,    13742 IDs) ← Baseline
Oracle:    59.6% mAP  (w=0,0.8,0.2)
concat:    48.2% mAP  (F_final噪声拖累)
```

### 训练失败案例 (logs/.../20260216-1946)
```
配置: 无Dropout, 无Gradient Clip, 移除torch.no_grad()
结果: Expert2梯度爆炸, loss=9.3871固定, mAP=0.4%
```

---

## 🎯 Open Questions

1. **去掉Dropout后Expert质量能否提升？**（待验证）
2. **新模型的concat是否能超过agg-only？**（待验证）
3. **为什么META论文没报告单Expert性能？**（数据不好看？）
4. **F_final知识蒸馏为何无效？**（metric loss权重? affine网络学习不充分?）

---

## 📝 Lessons Learned

1. **BN同步很关键**: 训练/推理用不同BN会导致灾难性失败
2. **Dropout需谨慎**: 在已经有BN的情况下加dropout可能over-regularize
3. **梯度爆炸必须防**: 超大分类器 (11934类) 必须有gradient clipping
4. **推理速度权衡**: concat虽然"更完整"，但慢3x且未必更好
5. **Oracle实验价值**: 能快速验证上界，避免盲目优化

