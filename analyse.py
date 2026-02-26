import torch
import torch.nn.functional as F

CKPT_PATH = '/root/reid-strong-baseline/logs/meta_multi_expert-20260224-1207/resnet50_model_10.pth'

# ── 加载 checkpoint ──────────────────────────────────────────────────────────
ckpt = torch.load(CKPT_PATH, map_location='cpu')
if isinstance(ckpt, dict) and 'state_dict' in ckpt:
    state = ckpt['state_dict']
elif isinstance(ckpt, dict) and 'model' in ckpt:
    state = ckpt['model']
elif isinstance(ckpt, dict):
    state = ckpt
else:
    # 直接存了模型对象
    state = ckpt.state_dict()

# 去掉 DataParallel 前缀
state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}

print(f"Loaded checkpoint: {CKPT_PATH}")
print(f"Total keys: {len(state)}\n")

# ── 提取各 Expert 的 BN weight / bias ───────────────────────────────────────
params_expert = {1: [], 2: [], 3: []}

for key, val in state.items():
    # 只关心 base.* 的 BN 可学习参数（weight / bias，不含 running_mean/var）
    if not key.startswith('base.'):
        continue
    if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
        continue

    parts = key.split('.')
    param_name = parts[-1]          # 'weight' or 'bias'
    layer_name = parts[-2]          # e.g. 'bn11', 'bn21', '2', '3', '4'

    if param_name not in ('weight', 'bias'):
        continue

    # Bottleneck 内的 BN：bn1{k}, bn2{k}, bn3{k}
    for k in [1, 2, 3]:
        if layer_name in (f'bn1{k}', f'bn2{k}', f'bn3{k}'):
            params_expert[k].append(val)

    # Downsample 内的 BN：子模块索引 k+1
    if 'downsample' in key:
        for k in [1, 2, 3]:
            if layer_name == str(k + 1):
                params_expert[k].append(val)

for k in [1, 2, 3]:
    print(f"Expert{k}: {len(params_expert[k])} param tensors collected")

# ── 拼接成向量并计算余弦相似度 ────────────────────────────────────────────────
vec = {}
for k in [1, 2, 3]:
    if params_expert[k]:
        vec[k] = torch.cat([p.reshape(-1) for p in params_expert[k]])
    else:
        raise RuntimeError(f"Expert{k} 没有找到 BN 参数，请检查 key 命名是否匹配")

print(f"\nVector dims — Expert1: {vec[1].shape}, Expert2: {vec[2].shape}, Expert3: {vec[3].shape}")

def cos_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

sim_12 = cos_sim(vec[1], vec[2])
sim_13 = cos_sim(vec[1], vec[3])
sim_23 = cos_sim(vec[2], vec[3])

print(f"\n── 专家 BN 参数余弦相似度 ──────────────────────────")
print(f"  Expert1 vs Expert2 : {sim_12:.6f}")
print(f"  Expert1 vs Expert3 : {sim_13:.6f}")
print(f"  Expert2 vs Expert3 : {sim_23:.6f}")
print(f"  平均相似度          : {(sim_12 + sim_13 + sim_23) / 3:.6f}")
print(f"  (越接近 0 说明专家越正交，越接近 1 说明专家越雷同)")

# ── 参数 L2 范数 ──────────────────────────────────────────────────────────────
print(f"\n── 参数 L2 范数 ────────────────────────────────────")
for k in [1, 2, 3]:
    print(f"  Expert{k}: {vec[k].norm().item():.4f}")

