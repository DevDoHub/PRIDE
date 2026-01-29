#!/usr/bin/env python
"""Debug script to check BN naming in the model"""
import torch
from modeling.backbones.resnet import ResNet, Bottleneck

# Create model
model = ResNet(last_stride=1, block=Bottleneck, layers=[3, 4, 6, 3])

# Get state dict
state_dict = model.state_dict()

# Print all BN-related keys
print("=== BN keys in state_dict ===")
bn_keys = sorted([k for k in state_dict.keys() if 'running_mean' in k or 'running_var' in k])
for k in bn_keys[:50]:  # Print first 50
    print(k)
print(f"... total {len(bn_keys)} BN keys")

# Check if META-style matching works
print("\n=== Checking META-style matching ===")
bn1_count = sum(1 for k in bn_keys if '1.running_mean' in k and 'downsample' not in k)
bn2_count = sum(1 for k in bn_keys if '2.running_mean' in k and 'downsample' not in k)
bn3_count = sum(1 for k in bn_keys if '3.running_mean' in k and 'downsample' not in k)
print(f"'1.running_mean' matches (non-downsample): {bn1_count}")
print(f"'2.running_mean' matches (non-downsample): {bn2_count}")
print(f"'3.running_mean' matches (non-downsample): {bn3_count}")

# Check current style matching
print("\n=== Checking current style matching ===")
bn11_count = sum(1 for k in bn_keys if 'bn11.running_mean' in k)
bn12_count = sum(1 for k in bn_keys if 'bn12.running_mean' in k)
bn13_count = sum(1 for k in bn_keys if 'bn13.running_mean' in k)
print(f"'bn11.running_mean' matches: {bn11_count}")
print(f"'bn12.running_mean' matches: {bn12_count}")
print(f"'bn13.running_mean' matches: {bn13_count}")

# Check downsample
print("\n=== Checking downsample BN ===")
ds2_count = sum(1 for k in bn_keys if 'downsample' in k and '.2.running_mean' in k)
ds3_count = sum(1 for k in bn_keys if 'downsample' in k and '.3.running_mean' in k)
ds4_count = sum(1 for k in bn_keys if 'downsample' in k and '.4.running_mean' in k)
print(f"'downsample.*.2.running_mean' matches: {ds2_count}")
print(f"'downsample.*.3.running_mean' matches: {ds3_count}")
print(f"'downsample.*.4.running_mean' matches: {ds4_count}")
