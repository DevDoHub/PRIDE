"""Debug script to check BN layer names in the model"""
import torch
import sys
sys.path.append('.')

from config import cfg
from modeling import build_model

# Load config
cfg.merge_from_file('configs/meta_multi_expert.yml')
cfg.freeze()

# Build model
model = build_model(cfg, num_classes=7340, num_domains=3, domain_num_classes=[1041, 5532, 767])

# Print all BN layers in backbone
print("=" * 60)
print("BN layers in self.base (backbone):")
print("=" * 60)
for name, module in model.base.named_modules():
    if isinstance(module, torch.nn.BatchNorm2d):
        print(f"  {name}: {module}")

print("\n" + "=" * 60)
print("BN layers matching pattern 'bn1{id}', 'bn2{id}', 'bn3{id}':")
print("=" * 60)
for expert_id in [1, 2, 3]:
    bn_suffixes = [f'bn1{expert_id}', f'bn2{expert_id}', f'bn3{expert_id}']
    print(f"\nExpert {expert_id} - looking for: {bn_suffixes}")
    found = 0
    for name, module in model.base.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            last_name = name.split('.')[-1]
            if last_name in bn_suffixes:
                print(f"  MATCH: {name}")
                found += 1
    print(f"  Found: {found} BN layers")

print("\n" + "=" * 60)
print("Downsample BN layers:")
print("=" * 60)
for name, module in model.base.named_modules():
    if isinstance(module, torch.nn.BatchNorm2d) and 'downsample' in name:
        print(f"  {name}")
