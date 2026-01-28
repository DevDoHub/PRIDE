"""Debug why Acc is always 0.001"""
import sys
sys.path.append('.')

import torch
from config import cfg
from data import make_data_loader
from modeling import build_model

# Load config
cfg.merge_from_file('configs/meta_multi_expert.yml')
cfg.freeze()

# Load data
train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)

print(f"num_classes (global): {num_classes}")
print(f"num_domains: {num_domains}")
print(f"domain_num_classes: {domain_num_classes}")

# Build model
model = build_model(cfg, num_classes, num_domains=num_domains, domain_num_classes=domain_num_classes)
model = model.cuda()
model.train()

# Get one batch
for batch in train_loader:
    img, target, target_agg, domain_label = batch
    img = img.cuda()
    target = target.cuda()
    target_agg = target_agg.cuda()
    domain_label = domain_label.cuda()
    
    print(f"\n=== Batch Info ===")
    print(f"img shape: {img.shape}")
    print(f"target shape: {target.shape}, min: {target.min()}, max: {target.max()}")
    print(f"target_agg shape: {target_agg.shape}, min: {target_agg.min()}, max: {target_agg.max()}")
    print(f"domain_label shape: {domain_label.shape}, unique: {domain_label.unique()}")
    
    # Check samples per domain
    for d in domain_label.unique():
        mask = domain_label == d
        print(f"  Domain {d}: {mask.sum()} samples, target range: [{target[mask].min()}, {target[mask].max()}]")
    
    # Forward
    output_dict = model(img, domain_label)
    score_expert = output_dict['score_expert']
    dominant_domain = output_dict['dominant_domain']
    
    print(f"\n=== Model Output ===")
    print(f"dominant_domain: {dominant_domain}")
    print(f"score_expert shape: {score_expert.shape}")
    
    # Check classifier output classes
    print(f"\n=== Classifier Info ===")
    print(f"classifier_expert1 output: {model.classifier_expert1.out_features}")
    print(f"classifier_expert2 output: {model.classifier_expert2.out_features}")
    print(f"classifier_expert3 output: {model.classifier_expert3.out_features}")
    
    # Calculate acc
    pred = score_expert.max(1)[1]
    print(f"\n=== Prediction ===")
    print(f"pred shape: {pred.shape}, unique predictions: {pred.unique()[:10]}...")
    print(f"target unique: {target.unique()[:10]}...")
    
    # The key question: is target in the right range for the current expert?
    if dominant_domain == 0:
        expected_classes = domain_num_classes[0]  # Expert1 -> domain 0 classes
    elif dominant_domain == 1:
        expected_classes = domain_num_classes[1]  # Expert2 -> domain 1 classes
    else:
        expected_classes = domain_num_classes[2]  # Expert3 -> domain 2 classes
    
    print(f"\n=== Range Check ===")
    print(f"Expected classes for expert {dominant_domain+1}: {expected_classes}")
    print(f"score_expert num classes: {score_expert.shape[1]}")
    print(f"target max: {target.max().item()}")
    
    # Is target > num_classes causing the issue?
    valid_mask = target < score_expert.shape[1]
    print(f"Valid targets (target < {score_expert.shape[1]}): {valid_mask.sum()} / {len(target)}")
    
    if valid_mask.sum() > 0:
        acc_valid = (pred[valid_mask] == target[valid_mask]).float().mean()
        print(f"Acc on valid targets: {acc_valid.item():.4f}")
    
    acc_all = (pred == target).float().mean()
    print(f"Acc on all targets: {acc_all.item():.4f}")
    
    break
