DIDN 实现完成。以下是修改和新增文件汇总：

### 新增文件
- didn.py — DIDN 核心模块：`GradientReversal`、`DIDN`、`BottleneckDIDN`
- multi_domain_didn.yml — 训练配置 (ARCHITECTURE=v2_didn, IN_LAYER4_MODE=didn)
- main_v2_didn.py — 训练入口脚本

### 修改文件
- baseline_v2_dch.py — ResNet 新增 `'didn'` 模式 + `_make_layer_didn()`, BaselineV2_DCH 收集 DIDN aux outputs
- __init__.py — `build_model` 支持 `v2_didn` 架构，传递 `gate_hidden`
- defaults.py — 新增 `DIDN_GATE_HIDDEN=128`, `DIDN_ADV_WEIGHT=0.1`
- __init__.py — `make_loss_with_center_v2_dch` 新增 DIDN 对抗域损失
- train.py — 新增 `v2_didn` 架构分发

### 验证结果
| 指标 | 值 |
|------|------|
| 总参数 | **36.3M** (vs DCH 23.9M, vs META 55M) |
| DIDN 模块数 | 10 (layer4: 3 blocks × 3 bn + 1 downsample) |
| DIDN 新增参数 | 8.7M |
| Gate 初始值 | ~0.5 (sigmoid(0), 适度恢复) |
| GRL 梯度反转 | ✅ 验证通过 |
| 向后兼容 | ✅ none/post/replace 模式不受影响 |

### 核心设计
```
x_out = IN(x) * (γ + g_σ · σ) + (β + g_μ · μ)
g = gate_net([μ, σ]) ∈ [0,1]^{2C}      # 输入依赖门控
L_adv = CE(domain_cls(GRL(s·g)), domain_label)  # 对抗域损失
```

运行 `python3 main_v2_didn.py` 即可开始训练。

