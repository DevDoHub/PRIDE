"""GPU验证: V2_DCH+ forward + backward + loss 测试"""
import sys
sys.path.insert(0, '/root/reid-strong-baseline')

import torch
import torch.nn.functional as F

def test_circle_loss():
    """测试CircleLoss正确性"""
    from layers.triplet_loss import CircleLoss, normalize

    circle = CircleLoss(scale=64, margin=0.25)
    
    # 模拟batch: 8 samples, 2048-d, 4 IDs (每个ID 2 samples)
    feat = torch.randn(8, 2048, device='cuda')
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device='cuda')
    
    loss = circle(feat, labels, normalize_feature=True)
    print(f"[Circle Loss] loss={loss.item():.4f}")
    assert loss.item() > 0, "Circle loss should be > 0"
    assert not torch.isnan(loss), "Circle loss should not be NaN"
    
    # 测试梯度
    feat.requires_grad_(True)
    loss = circle(feat, labels, normalize_feature=True)
    loss.backward()
    assert feat.grad is not None, "Gradient should flow"
    print(f"[Circle Loss] grad norm={feat.grad.norm().item():.4f}")
    
    # 测试neg_mask_override (cross-domain mining)
    neg_mask = torch.ones(8, 8, dtype=torch.bool, device='cuda')
    neg_mask[:4, :4] = False  # 域内不算负样本
    neg_mask[4:, 4:] = False
    # 同ID也不算负样本
    for i in range(8):
        for j in range(8):
            if labels[i] == labels[j]:
                neg_mask[i, j] = False
    
    feat2 = torch.randn(8, 2048, device='cuda', requires_grad=True)
    loss_cross = circle(feat2, labels, normalize_feature=True, neg_mask_override=neg_mask)
    loss_cross.backward()
    print(f"[Cross-domain Circle] loss={loss_cross.item():.4f}, grad_norm={feat2.grad.norm().item():.4f}")


def test_metric_dropout():
    """测试Metric Dropout效果"""
    feat = torch.randn(8, 2048, device='cuda')
    
    # Dropout应改变特征
    dropped = F.dropout(feat, p=0.1, training=True)
    diff = (feat - dropped).abs().sum().item()
    print(f"[Metric Dropout] diff after dropout: {diff:.2f} (should be > 0)")
    assert diff > 0
    
    # 归一化后的cosine similarity应该被扰动
    from layers.triplet_loss import normalize
    feat_n = normalize(feat)
    dropped_n = normalize(dropped)
    cos_sim = (feat_n * dropped_n).sum(dim=1).mean().item()
    print(f"[Metric Dropout] cos(original, dropped) = {cos_sim:.4f} (should be ~0.95)")


def test_full_forward_backward():
    """完整前向+反向传播测试"""
    from config import cfg
    cfg.merge_from_file('configs/multi_domain_dch_plus.yml')
    
    from modeling import build_model
    from layers import make_loss_with_center_v2_dch_plus
    
    num_classes = 100
    domain_num_classes = [40, 30, 30]
    num_domains = 3
    
    model = build_model(cfg, num_classes, num_domains, domain_num_classes).cuda()
    model.train()
    
    loss_func, center_criterion = make_loss_with_center_v2_dch_plus(cfg, num_classes, domain_num_classes)
    
    # 模拟batch
    B = 24  # 8 per domain
    x = torch.randn(B, 3, 256, 128, device='cuda')
    domain_labels = torch.tensor([0]*8 + [1]*8 + [2]*8, device='cuda')
    target_agg = torch.randint(0, num_classes, (B,), device='cuda')
    target_domain = target_agg.clone()
    for d in range(3):
        mask = domain_labels == d
        target_domain[mask] = torch.randint(0, domain_num_classes[d], (mask.sum(),), device='cuda')
    
    # Forward
    output = model(x, domain_labels)
    print(f"\n[Forward] Keys: {list(output.keys())}")
    print(f"  score_agg: {output['score_agg'].shape}")
    print(f"  feat_before_bn: {output['feat_before_bn'].shape}")
    print(f"  expert_outputs: {len(output['expert_outputs'])} domains")
    
    # Loss
    loss = loss_func(output, target_domain, target_agg)
    print(f"\n[Loss] total={loss.item():.4f}")
    
    # Backward
    loss.backward()
    
    # 检查backbone梯度
    grad_norm = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            grad_norm += p.grad.norm().item() ** 2
    grad_norm = grad_norm ** 0.5
    print(f"[Backward] total grad norm: {grad_norm:.4f}")
    assert grad_norm > 0, "Gradients should be non-zero"
    
    # 检查推理模式
    model.eval()
    with torch.no_grad():
        feat_eval = model(x[:4])
    print(f"\n[Inference] feat shape: {feat_eval.shape}")
    assert feat_eval.shape == (4, 2048), f"Expected (4, 2048), got {feat_eval.shape}"
    
    print("\n✅ V2_DCH+ 全部验证通过!")


if __name__ == '__main__':
    print("=" * 60)
    print("V2_DCH+ GPU Verification")
    print("=" * 60)
    
    test_circle_loss()
    print()
    test_metric_dropout()
    print()
    test_full_forward_backward()
