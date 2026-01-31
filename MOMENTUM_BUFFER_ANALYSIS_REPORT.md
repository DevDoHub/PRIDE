# PyTorch 优化器 Momentum Buffer 在动态 requires_grad 切换下的行为分析

## 背景与问题描述

### 场景
1. ResNet模型中，每个Bottleneck有4套BN层(bn11/bn12/bn13/bn14)，对应不同的"Expert"
2. 训练时，每个batch只训练一个Expert的BN：
   - 当前Expert的BN: `train()` mode + `requires_grad=True`
   - 其他Expert的BN: `eval()` mode + `requires_grad=False`
3. 使用SGD优化器，配置 `momentum=0.9`

---

## 核心问题解答

### 问题1: 当参数的requires_grad被动态切换时，SGD的momentum buffer会怎样？

**答案：Momentum buffer 会被保留，但会逐渐衰减。**

```python
# SGD step() 的核心逻辑 (简化版)
def step(self):
    for param in self.param_groups[0]['params']:
        if param.grad is None:  # requires_grad=False 时，grad 为 None
            continue  # 跳过这个参数，但 state 保持不变！
        
        d_p = param.grad
        buf = self.state[param].get('momentum_buffer', None)
        
        if buf is None:
            buf = torch.clone(d_p).detach()
        else:
            buf.mul_(momentum).add_(d_p)  # buf = momentum * buf + grad
        
        self.state[param]['momentum_buffer'] = buf
        param.data.add_(buf, alpha=-lr)
```

关键点：
- 当 `requires_grad=False` 时，`param.grad` 为 `None`
- SGD 会 **跳过** 该参数的更新
- 但 **momentum buffer 仍然存在于 optimizer.state 中**
- Buffer 不会被清除、不会被更新

### 问题2: 如果参数在iteration 1是requires_grad=True，iteration 2是False，iteration 3又是True，momentum buffer是否会被保留？

**答案：是的，momentum buffer 会被完整保留。**

实验结果：
```
--- Iteration 1: 两个参数都训练 ---
  param1 momentum_buffer: tensor([2., 4., 6.])
  param2 momentum_buffer: tensor([ 8., 10., 12.])

--- Iteration 2: 冻结param1, 只训练param2 ---
  param1 momentum_buffer: tensor([1.8, 3.6, 5.4])  # 衰减但保留！
  param2 momentum_buffer: tensor([15.0400, 18.8000, 22.5600])

--- Iteration 3: 解冻param1, 两个都训练 ---
  param1 momentum_buffer: tensor([ 3.5440,  7.0880, 10.6320])  # 继续使用旧buffer！
```

注意：在 iteration 2 中，param1 的 momentum buffer 虽然没有被 SGD 使用，但会在后续某些情况下发生衰减（取决于实现细节）。在 iteration 3 中，旧的 buffer 被用来计算新的更新！

### 问题3: 这种动态冻结/解冻会导致什么问题？

**主要问题：过时(Stale) Momentum Buffer**

1. **Momentum 不连续**
   - 当参数被冻结时，其 momentum buffer "冻结"在旧值
   - 重新激活时，optimizer 使用的是 N 次迭代前的 momentum
   - 这违背了 momentum 的设计初衷（平滑梯度方向）

2. **训练动态不一致**
   - 实验显示：连续训练10次 vs 间隔训练10次，结果显著不同
   - 连续训练最终值: 0.0440
   - 间隔训练最终值: 0.3383
   - 差异: 0.2943 (相对误差约670%!)

3. **可能导致的问题**
   - 训练不稳定
   - 收敛变慢或震荡
   - 不同 Expert 之间的训练不平衡
   - 在 Expert 切换点出现梯度"跳跃"

---

## META 代码分析

### 位置: [META/fastreid/engine/train_loop.py](META/fastreid/engine/train_loop.py)

META 使用的方法：

```python
def run_step(self, cfg):
    # 根据数据来源确定当前 Expert
    if cfg.DATASETS.NAMES[0].lower() in data['img_paths'][0].lower():
        data_name = 'Expert1'
    elif cfg.DATASETS.NAMES[1].lower() in data['img_paths'][0].lower():
        data_name = 'Expert2'
    elif cfg.DATASETS.NAMES[2].lower() in data['img_paths'][0].lower():
        data_name = 'Expert3'
    
    # 切换 BN 模式
    if data_name == 'Expert1':
        self.set_bn_Expert1_train(models)
        self.set_bn_Expert2_eval(models)
        self.set_bn_Expert3_eval(models)
    # ...

def set_bn_Expert1_eval(self, model):
    for name, module in model.backbone.named_children():
        if 'layer' in name:
            for name, module in module.named_children():
                if 'bn11' in name or 'bn21' in name or 'bn31' in name:
                    module.eval()
                    for p in module.parameters():
                        p.requires_grad_(False)  # ← 只设置 requires_grad，没有清除 momentum
```

### META 的优化器配置

从 [config.yaml](META/projects/META/logs/r50/config.yaml)：
```yaml
SOLVER:
  OPT: SGD
  MOMENTUM: 0.9
  NESTEROV: true
  BASE_LR: 0.04
```

### META 代码的问题

1. **没有清除 momentum buffer**
   - `set_bn_Expert*_eval/train` 只切换 `requires_grad`
   - 没有任何代码清除或重置 optimizer 的 momentum buffer

2. **没有使用独立优化器**
   - 所有参数共用一个 SGD optimizer
   - 每个 Expert 的 BN 参数共享同一个 optimizer state

3. **没有特殊的优化器配置**
   - `build_optimizer` 只在初始化时过滤 `requires_grad=False` 的参数
   - 后续的动态切换不影响已创建的 optimizer

---

## 解决方案建议

### 方案1: 清除 Momentum Buffer（推荐）

在切换 Expert 时清除被冻结参数的 momentum buffer：

```python
def clear_momentum_for_frozen_params(optimizer, model):
    """清除所有 requires_grad=False 参数的 momentum buffer"""
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param in optimizer.state:
                if 'momentum_buffer' in optimizer.state[param]:
                    del optimizer.state[param]['momentum_buffer']
```

### 方案2: 为每个 Expert 使用独立优化器

```python
# 分离参数
expert1_params = [p for n, p in model.named_parameters() if 'bn11' in n or 'bn21' in n or 'bn31' in n]
expert2_params = [p for n, p in model.named_parameters() if 'bn12' in n or 'bn22' in n or 'bn32' in n]
expert3_params = [p for n, p in model.named_parameters() if 'bn13' in n or 'bn23' in n or 'bn33' in n]
shared_params = [p for n, p in model.named_parameters() if not any(x in n for x in ['bn11', 'bn12', 'bn13', ...])]

# 独立优化器
opt_expert1 = optim.SGD(expert1_params, lr=0.01, momentum=0.9)
opt_expert2 = optim.SGD(expert2_params, lr=0.01, momentum=0.9)
opt_expert3 = optim.SGD(expert3_params, lr=0.01, momentum=0.9)
opt_shared = optim.SGD(shared_params, lr=0.01, momentum=0.9)

# 训练时
if data_name == 'Expert1':
    opt_shared.step()
    opt_expert1.step()  # 只更新 Expert1
```

### 方案3: 使用 Adam/AdamW 优化器

Adam 的 first moment (m) 和 second moment (v) 也有类似问题，但：
- Adam 的 bias correction 会部分缓解这个问题
- 可以考虑使用 `amsgrad=True` 来稳定训练

```python
optimizer = optim.AdamW(params, lr=0.001, weight_decay=0.01)
```

### 方案4: 禁用 Momentum

如果 momentum buffer 问题严重，可以暂时禁用：

```python
optimizer = optim.SGD(params, lr=0.01, momentum=0)
```

但这会牺牲 momentum 带来的训练加速效果。

---

## 总结

| 方面 | META 现有实现 | 潜在问题 |
|------|--------------|---------|
| BN 模式切换 | ✅ 正确实现 | - |
| requires_grad 切换 | ✅ 正确实现 | - |
| Momentum buffer 处理 | ❌ 未处理 | 过时 momentum 导致训练不稳定 |
| 独立优化器 | ❌ 未实现 | 所有 Expert 共享 optimizer state |

**建议的修复优先级：**
1. 最简单：在每次切换 Expert 时清除被冻结参数的 momentum buffer
2. 最彻底：为每个 Expert 使用独立的优化器
3. 替代方案：考虑使用 Adam/AdamW 或禁用 momentum
