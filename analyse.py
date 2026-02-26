import torch
import torch.nn.functional as F

CKPT_PATH = '/root/reid-strong-baseline/logs/meta_multi_expert-20260225-1726/resnet50_model_10.pth'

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

# ── 提取各 Expert 的 BN weight / bias 和 Conv weight ────────────────────────
params_bn_expert = {1: [], 2: [], 3: []}
params_conv_expert = {1: [], 2: [], 3: []}
keys_bn_expert = {1: [], 2: [], 3: []}
keys_conv_expert = {1: [], 2: [], 3: []}

for key, val in state.items():
    # 只关心 base.* 的参数
    if not key.startswith('base.'):
        continue
    if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
        continue

    parts = key.split('.')
    param_name = parts[-1]          # 'weight' or 'bias'
    layer_name = parts[-2]          # e.g. 'bn11', 'bn21', 'conv11', 'conv21', '0', '1', '2', '3', '4'

    if param_name not in ('weight', 'bias'):
        continue

    # --- BN 参数 ---
    # Bottleneck 内的 BN：bn1{k}, bn2{k}, bn3{k}
    for k in [1, 2, 3]:
        if layer_name in (f'bn1{k}', f'bn2{k}', f'bn3{k}'):
            params_bn_expert[k].append(val)
            keys_bn_expert[k].append(key)

    # Downsample 内的 BN：子模块索引 k+4 (5, 6, 7 对应 expert 1, 2, 3)
    if 'downsample' in key:
        for k in [1, 2, 3]:
            if layer_name == str(k + 4):
                params_bn_expert[k].append(val)
                keys_bn_expert[k].append(key)

    # --- Conv 参数 ---
    # Bottleneck 内的 Conv：conv1{k}, conv2{k}, conv3{k}
    for k in [1, 2, 3]:
        if layer_name in (f'conv1{k}', f'conv2{k}', f'conv3{k}'):
            params_conv_expert[k].append(val)
            keys_conv_expert[k].append(key)

    # Downsample 内的 Conv：子模块索引 k-1 (0, 1, 2 对应 expert 1, 2, 3)
    if 'downsample' in key and param_name == 'weight':
        for k in [1, 2, 3]:
            if layer_name == str(k - 1):
                params_conv_expert[k].append(val)
                keys_conv_expert[k].append(key)

print("── BN 参数统计 ──")
for k in [1, 2, 3]:
    print(f"  Expert{k}: {len(params_bn_expert[k])} BN param tensors")

print("\n── Conv 参数统计 ──")
for k in [1, 2, 3]:
    print(f"  Expert{k}: {len(params_conv_expert[k])} Conv param tensors")

# 打印 downsample 相关的 key 来调试
print("\n── Downsample BN keys ──")
for k in [1, 2, 3]:
    ds_keys = [key for key in keys_bn_expert[k] if 'downsample' in key]
    print(f"  Expert{k}: {ds_keys[:5]}..." if len(ds_keys) > 5 else f"  Expert{k}: {ds_keys}")

print("\n── Downsample Conv keys ──")
for k in [1, 2, 3]:
    ds_keys = [key for key in keys_conv_expert[k] if 'downsample' in key]
    print(f"  Expert{k}: {ds_keys[:5]}..." if len(ds_keys) > 5 else f"  Expert{k}: {ds_keys}")

# 检查未匹配的 downsample key
print("\n── 所有 downsample keys ──")
ds_all_keys = [key for key in state.keys() if 'downsample' in key and 'running' not in key and 'num_batches' not in key]
print(f"  Total: {len(ds_all_keys)} keys")
for key in ds_all_keys[:20]:
    print(f"    {key}")

# ── 拼接成向量并计算余弦相似度 ────────────────────────────────────────────────
vec_bn = {}
vec_conv = {}
vec_all = {}

for k in [1, 2, 3]:
    if params_bn_expert[k]:
        vec_bn[k] = torch.cat([p.reshape(-1) for p in params_bn_expert[k]])
    else:
        raise RuntimeError(f"Expert{k} 没有找到 BN 参数，请检查 key 命名是否匹配")
    
    if params_conv_expert[k]:
        vec_conv[k] = torch.cat([p.reshape(-1) for p in params_conv_expert[k]])
    else:
        raise RuntimeError(f"Expert{k} 没有找到 Conv 参数，请检查 key 命名是否匹配")
    
    # 合并 BN + Conv
    vec_all[k] = torch.cat([vec_bn[k], vec_conv[k]])

print(f"\n── 向量维度 ──")
for k in [1, 2, 3]:
    print(f"  Expert{k}: BN={vec_bn[k].shape[0]:,}, Conv={vec_conv[k].shape[0]:,}, Total={vec_all[k].shape[0]:,}")

def cos_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

# BN 相似度
sim_bn_12 = cos_sim(vec_bn[1], vec_bn[2])
sim_bn_13 = cos_sim(vec_bn[1], vec_bn[3])
sim_bn_23 = cos_sim(vec_bn[2], vec_bn[3])

print(f"\n── 专家 BN 参数余弦相似度 ──────────────────────────")
print(f"  Expert1 vs Expert2 : {sim_bn_12:.6f}")
print(f"  Expert1 vs Expert3 : {sim_bn_13:.6f}")
print(f"  Expert2 vs Expert3 : {sim_bn_23:.6f}")
print(f"  平均相似度          : {(sim_bn_12 + sim_bn_13 + sim_bn_23) / 3:.6f}")

# Conv 相似度
sim_conv_12 = cos_sim(vec_conv[1], vec_conv[2])
sim_conv_13 = cos_sim(vec_conv[1], vec_conv[3])
sim_conv_23 = cos_sim(vec_conv[2], vec_conv[3])

print(f"\n── 专家 Conv 参数余弦相似度 ────────────────────────")
print(f"  Expert1 vs Expert2 : {sim_conv_12:.6f}")
print(f"  Expert1 vs Expert3 : {sim_conv_13:.6f}")
print(f"  Expert2 vs Expert3 : {sim_conv_23:.6f}")
print(f"  平均相似度          : {(sim_conv_12 + sim_conv_13 + sim_conv_23) / 3:.6f}")

# 全部参数 (BN + Conv) 相似度
sim_all_12 = cos_sim(vec_all[1], vec_all[2])
sim_all_13 = cos_sim(vec_all[1], vec_all[3])
sim_all_23 = cos_sim(vec_all[2], vec_all[3])

print(f"\n── 专家全部参数 (BN+Conv) 余弦相似度 ───────────────")
print(f"  Expert1 vs Expert2 : {sim_all_12:.6f}")
print(f"  Expert1 vs Expert3 : {sim_all_13:.6f}")
print(f"  Expert2 vs Expert3 : {sim_all_23:.6f}")
print(f"  平均相似度          : {(sim_all_12 + sim_all_13 + sim_all_23) / 3:.6f}")
print(f"  (越接近 0 说明专家越正交，越接近 1 说明专家越雷同)")

# ── 参数 L2 范数 ──────────────────────────────────────────────────────────────
print(f"\n── 参数 L2 范数 (BN) ───────────────────────────────")
for k in [1, 2, 3]:
    print(f"  Expert{k}: {vec_bn[k].norm().item():.4f}")

print(f"\n── 参数 L2 范数 (Conv) ─────────────────────────────")
for k in [1, 2, 3]:
    print(f"  Expert{k}: {vec_conv[k].norm().item():.4f}")

