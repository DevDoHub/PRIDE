"""
分析 PyTorch SGD 优化器在动态切换 requires_grad 时的 momentum buffer 行为

问题场景：
1. ResNet模型有多套BN层(bn11/bn12/bn13/bn14)，对应不同Expert
2. 每个batch只训练一个Expert的BN
3. 使用SGD优化器，有momentum

关键问题：
1. momentum buffer 会如何保留？
2. 动态冻结/解冻会导致什么问题？
"""

import torch
import torch.nn as nn
import torch.optim as optim


def analyze_momentum_buffer_behavior():
    """分析SGD的momentum buffer在动态切换requires_grad时的行为"""
    
    print("=" * 80)
    print("实验1: 基本的momentum buffer行为")
    print("=" * 80)
    
    # 创建简单的参数
    param1 = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    param2 = nn.Parameter(torch.tensor([4.0, 5.0, 6.0]))
    
    # 创建SGD优化器（带momentum）
    optimizer = optim.SGD([param1, param2], lr=0.01, momentum=0.9)
    
    print(f"\n初始状态:")
    print(f"  param1.requires_grad: {param1.requires_grad}")
    print(f"  param2.requires_grad: {param2.requires_grad}")
    print(f"  optimizer.state: {optimizer.state}")
    
    # 第一次前向+后向传播（两个参数都参与）
    print(f"\n--- Iteration 1: 两个参数都训练 ---")
    optimizer.zero_grad()
    loss = (param1 ** 2).sum() + (param2 ** 2).sum()
    loss.backward()
    optimizer.step()
    
    print(f"  优化器状态键: {list(optimizer.state.keys())}")
    for i, (param, state) in enumerate(optimizer.state.items()):
        print(f"  param{i+1} momentum_buffer: {state.get('momentum_buffer', 'None')}")
    
    # 第二次迭代：冻结param1
    print(f"\n--- Iteration 2: 冻结param1, 只训练param2 ---")
    param1.requires_grad_(False)
    print(f"  param1.requires_grad: {param1.requires_grad}")
    print(f"  param2.requires_grad: {param2.requires_grad}")
    
    optimizer.zero_grad()
    loss = (param2 ** 2).sum()  # 只使用param2
    loss.backward()
    optimizer.step()
    
    # 检查momentum buffer是否被保留
    print(f"\n  检查momentum buffer是否被保留:")
    for i, (param, state) in enumerate(optimizer.state.items()):
        print(f"  param{i+1} momentum_buffer: {state.get('momentum_buffer', 'None')}")
    print(f"  注意: param1的momentum buffer仍然存在!")
    
    # 第三次迭代：解冻param1
    print(f"\n--- Iteration 3: 解冻param1, 两个都训练 ---")
    param1.requires_grad_(True)
    
    optimizer.zero_grad()
    loss = (param1 ** 2).sum() + (param2 ** 2).sum()
    loss.backward()
    optimizer.step()
    
    print(f"  优化器会使用之前保留的momentum buffer!")
    for i, (param, state) in enumerate(optimizer.state.items()):
        print(f"  param{i+1} momentum_buffer: {state.get('momentum_buffer', 'None')}")


def analyze_stale_momentum_problem():
    """分析过时momentum buffer导致的问题"""
    
    print("\n" + "=" * 80)
    print("实验2: 过时(Stale) Momentum Buffer 问题演示")
    print("=" * 80)
    
    # 模拟4个Expert的BN参数
    bn_params = {
        'expert1': nn.Parameter(torch.ones(3)),
        'expert2': nn.Parameter(torch.ones(3)),
        'expert3': nn.Parameter(torch.ones(3)),
        'expert4': nn.Parameter(torch.ones(3)),
    }
    
    optimizer = optim.SGD(bn_params.values(), lr=0.1, momentum=0.9)
    
    print("\n模拟轮流训练Expert的BN...")
    
    for iteration in range(12):
        # 确定当前训练哪个Expert
        current_expert = f'expert{(iteration % 4) + 1}'
        
        # 设置requires_grad
        for name, param in bn_params.items():
            if name == current_expert:
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)
        
        optimizer.zero_grad()
        
        # 只对当前Expert计算loss
        loss = (bn_params[current_expert] ** 2).sum()
        loss.backward()
        optimizer.step()
        
        if iteration < 8 or iteration >= 11:
            print(f"\nIteration {iteration}: 训练 {current_expert}")
            print(f"  参数值: {bn_params[current_expert].data.numpy()}")
            
            # 检查所有参数的momentum buffer
            param_list = list(bn_params.values())
            for i, param in enumerate(param_list):
                if param in optimizer.state:
                    buf = optimizer.state[param].get('momentum_buffer', None)
                    if buf is not None:
                        print(f"  expert{i+1} momentum_buffer: {buf.numpy()}")
    
    print("\n" + "-" * 40)
    print("问题分析:")
    print("-" * 40)
    print("""
1. 每个Expert的参数在被冻结期间，其momentum buffer保持不变
2. 当Expert重新被训练时，优化器会使用"过时"的momentum buffer
3. 这个过时的momentum是基于N次迭代之前的梯度计算的
4. 这会导致参数更新方向可能是错误的!
    """)


def demonstrate_momentum_buffer_corruption():
    """演示momentum buffer corruption的影响"""
    
    print("\n" + "=" * 80)
    print("实验3: Momentum Buffer 过时导致的更新偏差")
    print("=" * 80)
    
    # 创建两个场景对比
    print("\n场景A: 连续训练（正常情况）")
    param_a = nn.Parameter(torch.tensor([10.0]))
    opt_a = optim.SGD([param_a], lr=0.1, momentum=0.9)
    
    values_a = [param_a.item()]
    for i in range(10):
        opt_a.zero_grad()
        loss = (param_a ** 2)
        loss.backward()
        opt_a.step()
        values_a.append(param_a.item())
    
    print(f"  参数变化: {' -> '.join([f'{v:.2f}' for v in values_a])}")
    
    print("\n场景B: 间隔训练（每3次才训练1次）")
    param_b = nn.Parameter(torch.tensor([10.0]))
    dummy_param = nn.Parameter(torch.tensor([1.0]))  # 用于模拟其他Expert
    opt_b = optim.SGD([param_b, dummy_param], lr=0.1, momentum=0.9)
    
    values_b = [param_b.item()]
    for i in range(30):  # 需要30次才能让param_b被训练10次
        if i % 3 == 0:  # 每3次只有1次训练param_b
            param_b.requires_grad_(True)
            opt_b.zero_grad()
            loss = (param_b ** 2)
            loss.backward()
            opt_b.step()
            values_b.append(param_b.item())
            param_b.requires_grad_(False)
        else:
            # 训练dummy_param（模拟训练其他Expert）
            dummy_param.requires_grad_(True)
            opt_b.zero_grad()
            loss = (dummy_param ** 2)
            loss.backward()
            opt_b.step()
            dummy_param.requires_grad_(False)
    
    print(f"  参数变化: {' -> '.join([f'{v:.2f}' for v in values_b])}")
    
    print(f"\n场景A 最终值: {values_a[-1]:.4f}")
    print(f"场景B 最终值: {values_b[-1]:.4f}")
    print(f"差异: {abs(values_a[-1] - values_b[-1]):.4f}")
    
    print("\n" + "-" * 40)
    print("结论:")
    print("-" * 40)
    print("""
即使两个场景中param都被训练了相同的次数(10次)，最终结果也可能不同!
这是因为场景B中，momentum buffer在param被冻结期间保持不变，
当param重新被训练时，优化器使用的是"过时"的momentum。
    """)


def show_meta_approach():
    """展示META代码的处理方式"""
    
    print("\n" + "=" * 80)
    print("META 代码分析")
    print("=" * 80)
    
    print("""
META/fastreid/engine/train_loop.py 中的关键代码:

```python
def set_bn_Expert1_eval(self, model):
    for name, module in model.backbone.named_children():
        if 'layer' in name:
            for name, module in module.named_children():
                if 'bn11' in name or 'bn21' in name or 'bn31' in name:
                    module.eval()  # 设置为eval模式
                    for p in module.parameters():
                        p.requires_grad_(False)  # 冻结梯度
```

分析:
1. META 确实在每个batch动态切换BN的train/eval模式和requires_grad
2. 但是 **没有** 清除优化器的momentum buffer!
3. build.py 中创建优化器时:
   ```python
   for key, value in model.named_parameters():
       if not value.requires_grad: continue  # 跳过不需要梯度的参数
       params += [{"name": key, "params": [value], ...}]
   ```
   注意: 这只是初始化时过滤，后续的动态切换不会影响已创建的优化器

潜在问题:
1. 当Expert被冻结时，其参数的momentum buffer被"冻结"在旧值
2. 当Expert再次被训练时，优化器使用过时的momentum buffer
3. 这可能导致训练不稳定或收敛变慢
    """)


def suggest_solutions():
    """建议的解决方案"""
    
    print("\n" + "=" * 80)
    print("建议的解决方案")
    print("=" * 80)
    
    print("""
方案1: 在切换Expert时清除momentum buffer
--------------------------------------
```python
def clear_momentum_buffer_for_expert(optimizer, model, expert_name):
    '''清除指定Expert的参数的momentum buffer'''
    expert_params = set()
    for name, param in model.named_parameters():
        if expert_name in name:  # 例如 'bn11', 'bn21'
            expert_params.add(param)
    
    for param in expert_params:
        if param in optimizer.state:
            if 'momentum_buffer' in optimizer.state[param]:
                del optimizer.state[param]['momentum_buffer']
```

方案2: 使用独立的优化器为每个Expert
--------------------------------------
```python
expert1_params = [p for n, p in model.named_parameters() if 'bn11' in n or 'bn21' in n]
expert2_params = [p for n, p in model.named_parameters() if 'bn12' in n or 'bn22' in n]
# ...

optimizer_expert1 = optim.SGD(expert1_params, lr=0.01, momentum=0.9)
optimizer_expert2 = optim.SGD(expert2_params, lr=0.01, momentum=0.9)
# 每个batch只调用对应Expert的optimizer.step()
```

方案3: 使用不带momentum的优化器
--------------------------------------
```python
optimizer = optim.SGD(params, lr=0.01, momentum=0)  # 没有momentum就没有buffer问题
# 或使用Adam/AdamW，它们的行为不同
```

方案4: 为每个Expert维护独立的momentum状态
--------------------------------------
在每次切换Expert时保存和恢复momentum buffer状态
    """)


def verify_meta_implementation():
    """验证META实现中的具体问题"""
    
    print("\n" + "=" * 80)
    print("META实现验证 - downsample层的问题")
    print("=" * 80)
    
    print("""
META代码中的另一个潜在问题 (train_loop.py):

```python
def set_bn_Expert1_eval(self, model):
    for name, module in model.backbone.named_children():
        if 'layer' in name:
            for name, module in module.named_children():
                if 'downsample' in name:
                    module[2].eval()  # 假设downsample[2]是Expert1的BN
                    for p in module[2].parameters():
                        p.requires_grad_(False)
```

观察:
1. downsample结构可能是 Sequential([conv, bn1, bn2, bn3, bn4]) 或类似结构
2. module[2], module[3], module[4] 分别对应不同Expert的BN
3. 这种硬编码的索引方式比较脆弱

momentum buffer问题验证:
- 在第一次训练Expert1后，Expert1的BN参数的momentum buffer被创建
- 当切换到Expert2训练时，Expert1的momentum buffer保持不变
- 当再次训练Expert1时，会使用旧的momentum buffer
- 如果训练周期较长（例如，每个Expert每100个batch才训练一次），
  这个问题会更加严重
    """)


if __name__ == '__main__':
    analyze_momentum_buffer_behavior()
    analyze_stale_momentum_problem()
    demonstrate_momentum_buffer_corruption()
    show_meta_approach()
    suggest_solutions()
    verify_meta_implementation()
