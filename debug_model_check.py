#!/usr/bin/env python3
"""
Debug script to check model classifiers and forward pass
"""
import sys
sys.path.append('/root/reid-strong-baseline')

import torch
from config import cfg
from modeling import build_model

# Load config
cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
cfg.DATASETS.ROOT_DIR = '/root/reid-strong-baseline/data'

# Simulate dataset statistics
num_classes = 7340  # Total global classes
num_domains = 3
domain_num_classes = [1041, 5532, 767]  # [MSMT17, CUHK-SYSU, CUHK03]

print("="*70)
print("Building model...")
model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)

print("\n" + "="*70)
print("Checking classifier dimensions:")
print(f"classifier (aggregation): {model.classifier.out_features} classes")
print(f"classifier_expert1 (MSMT17): {model.classifier_expert1.out_features} classes (should be {domain_num_classes[0]})")
print(f"classifier_expert2 (CUHK-SYSU): {model.classifier_expert2.out_features} classes (should be {domain_num_classes[1]})")
print(f"classifier_expert3 (CUHK03): {model.classifier_expert3.out_features} classes (should be {domain_num_classes[2]})")

print("\n" + "="*70)
print("Testing forward pass...")
model.eval()
batch_size = 64
x = torch.randn(batch_size, 3, 192, 96)  # From config SIZE_TRAIN

# Simulate domain label
domain_label = torch.zeros(batch_size, dtype=torch.int64)  # All domain 0 (MSMT17)

with torch.no_grad():
    try:
        output_dict = model(x, domain_label)
        
        print("\nForward pass successful!")
        if isinstance(output_dict, dict):
            print(f"score_expert shape: {output_dict['score_expert'].shape}")  # Should be (64, 1041)
            print(f"score_final shape: {output_dict['score_final'].shape if output_dict['score_final'] is not None else 'None'}")  # Should be (64, 7340)
            print(f"score_agg shape: {output_dict['score_agg'].shape}")  # Should be (64, 7340)
        else:
            print(f"Output type: {type(output_dict)}")
            print(f"Output shape: {output_dict.shape if hasattr(output_dict, 'shape') else 'N/A'}")
        
        print("\n" + "="*70)
        print("✅ Model structure looks correct!")
        
    except Exception as e:
        print(f"\n❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()

# Simulate loss calculation
print("\n" + "="*70)
print("Simulating loss calculation...")

# Create fake targets (move to same device as model)
device = next(model.parameters()).device
x = x.to(device)
domain_label = domain_label.to(device)
target = torch.randint(0, domain_num_classes[0], (batch_size,)).to(device)  # Domain-specific IDs
target_agg = torch.randint(0, num_classes, (batch_size,)).to(device)  # Global IDs

print(f"target (domain-specific) range: {target.min().item()} - {target.max().item()}")
print(f"target_agg (global) range: {target_agg.min().item()} - {target_agg.max().item()}")

try:
    model.train()
    output_dict = model(x, domain_label)
    
    from layers import make_loss_with_center
    loss_fn, center_criterion = make_loss_with_center(cfg, num_classes)
    
    loss = loss_fn(
        output_dict['score_expert'],
        output_dict['score_final'],
        output_dict['score_agg'],
        output_dict['feat_expert'],
        output_dict['feat_final'],
        output_dict['feat_agg'],
        target,
        target_agg,
        domain_label
    )
    
    print(f"\n✅ Loss calculation successful!")
    print(f"Loss value: {loss.item():.4f}")
    
    # Check if loss is reasonable
    import math
    expected_cls_loss = math.log(domain_num_classes[0])  # Cross-entropy for random prediction
    print(f"Expected classification loss (random): ~{expected_cls_loss:.2f}")
    print(f"Actual total loss: {loss.item():.2f}")
    
    if loss.item() > expected_cls_loss * 10:
        print("\n⚠️  WARNING: Loss is abnormally high! (~10x expected)")
        print("This suggests a potential bug in loss calculation or model initialization.")
    
except Exception as e:
    print(f"\n❌ Loss calculation failed: {e}")
    import traceback
    traceback.print_exc()
