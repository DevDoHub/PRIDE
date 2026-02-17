#!/usr/bin/env python3
"""
方案B验证（修正版）：重新提取Expert特征 + 跳过BN评测

关键修正：oracle_features.npz中的E1/E2/E3完全相同是bug
         实际模型base(x, ids=1/2/3)输出不同（cos≈0.94）
"""
import os, sys, torch, numpy as np
import torch.nn.functional as F
from tqdm import tqdm
sys.path.insert(0, '/root/reid-strong-baseline')
from config import cfg
from data import make_data_loader
from modeling import build_model
from data.datasets.eval_reid import eval_func


def evaluate_one(feats, num_query, pids, camids):
    qf, gf = feats[:num_query], feats[num_query:]
    q_pids, g_pids = pids[:num_query], pids[num_query:]
    q_camids, g_camids = camids[:num_query], camids[num_query:]
    distmat = np.sum(qf**2, axis=1, keepdims=True) + np.sum(gf**2, axis=1, keepdims=True).T - 2 * qf @ gf.T
    cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    return mAP, cmc[0]


def apply_bn(feats, bn_params):
    mean = bn_params['running_mean']
    var = bn_params['running_var']
    gamma = bn_params['weight']
    beta = bn_params['bias']
    eps = bn_params['eps']
    return gamma * (feats - mean) / np.sqrt(var + eps) + beta


def main():
    # ============ 1. 加载模型 ============
    print("=" * 80)
    print("【方案B修正版】重新提取Expert特征 + 验证专家网络能力")
    print("=" * 80)
    
    cfg.merge_from_file('/root/reid-strong-baseline/configs/meta_multi_expert.yml')
    cfg.MODEL.PRETRAIN_CHOICE = 'self'
    cfg.MODEL.PRETRAIN_PATH = ''
    cfg.MODEL.DEVICE = 'cuda'
    cfg.freeze()

    _, val_loader, num_query, nc, nd, dnc = make_data_loader(cfg)
    model = build_model(cfg, nc, num_domains=nd, domain_num_classes=dnc)
    model.load_param('/root/reid-strong-baseline/resnet50_model_110.pth')
    model.cuda().eval()
    print(f"Dataset: query={num_query}, gallery={len(val_loader.dataset)-num_query}, total={len(val_loader.dataset)}")

    # ============ 2. 提取特征 ============
    print("\n[Step 1] 提取3个Expert + Aggregation特征...")
    feats_e1_list, feats_e2_list, feats_e3_list, feats_agg_list = [], [], [], []
    emd_w_list, pids_list, camids_list = [], [], []

    with torch.no_grad():
        for imgs, pids, camids in tqdm(val_loader, desc="Extract"):
            B = imgs.size(0)
            imgs = imgs.cuda()
            x = (imgs - model.pixel_mean) / model.pixel_std

            o1 = model.base(x, ids=1)
            o2 = model.base(x, ids=2)
            o3 = model.base(x, ids=3)
            o_agg = model.base_agg(model.base(x, ids=4))

            g1 = model.gap(o1).view(B, -1).cpu()
            g2 = model.gap(o2).view(B, -1).cpu()
            g3 = model.gap(o3).view(B, -1).cpu()
            g_agg = model.gap(o_agg).view(B, -1).cpu()

            feats_e1_list.append(g1)
            feats_e2_list.append(g2)
            feats_e3_list.append(g3)
            feats_agg_list.append(g_agg)
            pids_list.extend(np.asarray(pids))
            camids_list.extend(np.asarray(camids))

            # EMD weights (使用模型真实推理逻辑)
            model.get_in_expert_list(1)
            # 需要重新forward来收集不同expert的IN统计量
            # 但oracle_quick.py里的实现有问题，这里我们直接用均匀权重
            # 因为我们的目的是验证Expert特征质量，不是EMD准确性

    feats_e1 = torch.cat(feats_e1_list).numpy()
    feats_e2 = torch.cat(feats_e2_list).numpy()
    feats_e3 = torch.cat(feats_e3_list).numpy()
    feats_agg = torch.cat(feats_agg_list).numpy()
    pids = np.asarray(pids_list)
    camids = np.asarray(camids_list)

    # 验证特征不同
    from numpy.linalg import norm
    f1n = feats_e1[:100] / norm(feats_e1[:100], axis=1, keepdims=True)
    f2n = feats_e2[:100] / norm(feats_e2[:100], axis=1, keepdims=True)
    f3n = feats_e3[:100] / norm(feats_e3[:100], axis=1, keepdims=True)
    cos12 = (f1n * f2n).sum(1).mean()
    cos13 = (f1n * f3n).sum(1).mean()
    cos23 = (f2n * f3n).sum(1).mean()
    print(f"\n[Sanity Check] Expert特征余弦相似度：")
    print(f"  cos(E1,E2)={cos12:.4f}, cos(E1,E3)={cos13:.4f}, cos(E2,E3)={cos23:.4f}")
    assert cos12 < 0.999, "BUG: E1==E2, features are identical!"

    # 获取BN参数
    bn_agg_params = {}
    bn = model.bottleneck_agg
    bn_agg_params = {
        'weight': bn.weight.data.cpu().numpy(),
        'bias': bn.bias.data.cpu().numpy() if bn.bias is not None else np.zeros(bn.num_features),
        'running_mean': bn.running_mean.cpu().numpy(),
        'running_var': bn.running_var.cpu().numpy(),
        'eps': bn.eps,
    }
    # 也获取bottleneck_f_final（训练用的，有正确统计量）
    bn_final_train = {}
    bn = model.bottleneck_f_final
    bn_final_train = {
        'weight': bn.weight.data.cpu().numpy(),
        'bias': bn.bias.data.cpu().numpy() if bn.bias is not None else np.zeros(bn.num_features),
        'running_mean': bn.running_mean.cpu().numpy(),
        'running_var': bn.running_var.cpu().numpy(),
        'eps': bn.eps,
    }
    # bottleneck_f_final_test (推理用的，统计量可能有问题)
    bn_final_test = {}
    bn = model.bottleneck_f_final_test
    bn_final_test = {
        'weight': bn.weight.data.cpu().numpy(),
        'bias': bn.bias.data.cpu().numpy() if bn.bias is not None else np.zeros(bn.num_features),
        'running_mean': bn.running_mean.cpu().numpy(),
        'running_var': bn.running_var.cpu().numpy(),
        'eps': bn.eps,
    }
    print(f"\nBN统计量检查:")
    print(f"  bottleneck_f_final (train): mean_avg={bn_final_train['running_mean'].mean():.6f}, var_avg={bn_final_train['running_var'].mean():.6f}")
    print(f"  bottleneck_f_final_test:    mean_avg={bn_final_test['running_mean'].mean():.6f}, var_avg={bn_final_test['running_var'].mean():.6f}")
    print(f"  bottleneck_agg:             mean_avg={bn_agg_params['running_mean'].mean():.6f}, var_avg={bn_agg_params['running_var'].mean():.6f}")

    # ============ 3. 评估 ============
    print("\n" + "=" * 80)
    print("【评估结果】")
    print("=" * 80)

    # 预计算 agg BN后特征
    feats_agg_bn = apply_bn(feats_agg, bn_agg_params)

    # --- (a) feat_agg only ---
    f = feats_agg_bn / (norm(feats_agg_bn, axis=1, keepdims=True) + 1e-12)
    mAP_agg, r1_agg = evaluate_one(f, num_query, pids, camids)
    print(f"\n[A] feat_agg only (正确BN):          mAP={mAP_agg:.1%}, Rank-1={r1_agg:.1%}")

    # --- (b) 单个Expert (noBN) ---
    print("\n[B] 单个Expert (noBN, L2归一化):")
    for name, feats_ex in [('Expert1 (MSMT)', feats_e1),
                           ('Expert2 (CSYSU)', feats_e2),
                           ('Expert3 (CUHK03)', feats_e3)]:
        f = feats_ex / (norm(feats_ex, axis=1, keepdims=True) + 1e-12)
        mAP, r1 = evaluate_one(f, num_query, pids, camids)
        print(f"  {name:20s}: mAP={mAP:.1%}, Rank-1={r1:.1%}")

    # --- (c) 单个Expert (用训练BN bottleneck_f_final) ---
    print("\n[C] 单个Expert (用bottleneck_f_final的正确BN统计量):")
    for name, feats_ex in [('Expert1 (MSMT)', feats_e1),
                           ('Expert2 (CSYSU)', feats_e2),
                           ('Expert3 (CUHK03)', feats_e3)]:
        f_bn = apply_bn(feats_ex, bn_final_train)
        f = f_bn / (norm(f_bn, axis=1, keepdims=True) + 1e-12)
        mAP, r1 = evaluate_one(f, num_query, pids, camids)
        print(f"  {name:20s}: mAP={mAP:.1%}, Rank-1={r1:.1%}")

    # --- (d) 简单平均融合 (noBN) ---
    print("\n[D] 简单平均融合 (noBN):")
    feats_avg = (feats_e1 + feats_e2 + feats_e3) / 3.0
    f = feats_avg / (norm(feats_avg, axis=1, keepdims=True) + 1e-12)
    mAP_avg, r1_avg = evaluate_one(f, num_query, pids, camids)
    print(f"  Average(E1,E2,E3):     mAP={mAP_avg:.1%}, Rank-1={r1_avg:.1%}")

    # --- (e) 简单平均融合 (用训练BN) ---
    feats_avg_bn = apply_bn(feats_avg, bn_final_train)
    f = feats_avg_bn / (norm(feats_avg_bn, axis=1, keepdims=True) + 1e-12)
    mAP_avgbn, r1_avgbn = evaluate_one(f, num_query, pids, camids)
    print(f"  Average(E1,E2,E3)+BN:  mAP={mAP_avgbn:.1%}, Rank-1={r1_avgbn:.1%}")

    # --- (f) Expert + agg concat ---
    print("\n[E] Expert融合 + feat_agg拼接:")
    feats_avg_bn_f = apply_bn(feats_avg, bn_final_train)
    feats_concat = np.concatenate([feats_avg_bn_f, feats_agg_bn], axis=1)
    f = feats_concat / (norm(feats_concat, axis=1, keepdims=True) + 1e-12)
    mAP_concat, r1_concat = evaluate_one(f, num_query, pids, camids)
    print(f"  Avg_Expert(BN) + Agg(BN):  mAP={mAP_concat:.1%}, Rank-1={r1_concat:.1%}")

    # noBN版concat
    feats_concat_nobn = np.concatenate([feats_avg, feats_agg_bn], axis=1)
    f = feats_concat_nobn / (norm(feats_concat_nobn, axis=1, keepdims=True) + 1e-12)
    mAP_cnobn, r1_cnobn = evaluate_one(f, num_query, pids, camids)
    print(f"  Avg_Expert(noBN) + Agg(BN): mAP={mAP_cnobn:.1%}, Rank-1={r1_cnobn:.1%}")

    # --- (g) Convex search (noBN, feat only) ---
    print("\n[F] Convex搜索 (step=0.1, feat_only, noBN):")
    step = 0.1
    w_range = np.arange(0, 1 + step/2, step)
    best_mAP, best_w, best_r1 = 0, None, 0
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if w3 < -1e-6 or w3 > 1+1e-6:
                continue
            w3 = np.clip(w3, 0, 1)
            feats_fused = w1 * feats_e1 + w2 * feats_e2 + w3 * feats_e3
            f = feats_fused / (norm(feats_fused, axis=1, keepdims=True) + 1e-12)
            mAP, r1 = evaluate_one(f, num_query, pids, camids)
            if mAP > best_mAP:
                best_mAP, best_w, best_r1 = mAP, (w1,w2,w3), r1
    print(f"  Best (only): w_E1={best_w[0]:.1f}, w_E2={best_w[1]:.1f}, w_E3={best_w[2]:.1f}")
    print(f"               mAP={best_mAP:.1%}, Rank-1={best_r1:.1%}")

    # Convex search (noBN, +agg)
    print("\n[G] Convex搜索 (step=0.1, +agg, 用训练BN):")
    best_mAP2, best_w2, best_r12 = 0, None, 0
    for w1 in w_range:
        for w2 in w_range:
            w3 = 1.0 - w1 - w2
            if w3 < -1e-6 or w3 > 1+1e-6:
                continue
            w3 = np.clip(w3, 0, 1)
            feats_fused = w1 * feats_e1 + w2 * feats_e2 + w3 * feats_e3
            feats_fused_bn = apply_bn(feats_fused, bn_final_train)
            feats_full = np.concatenate([feats_fused_bn, feats_agg_bn], axis=1)
            f = feats_full / (norm(feats_full, axis=1, keepdims=True) + 1e-12)
            mAP, r1 = evaluate_one(f, num_query, pids, camids)
            if mAP > best_mAP2:
                best_mAP2, best_w2, best_r12 = mAP, (w1,w2,w3), r1
    print(f"  Best (+agg): w_E1={best_w2[0]:.1f}, w_E2={best_w2[1]:.1f}, w_E3={best_w2[2]:.1f}")
    print(f"               mAP={best_mAP2:.1%}, Rank-1={best_r12:.1%}")

    # ============ 4. 总结 ============
    print("\n" + "=" * 80)
    print("【总结】")
    print("=" * 80)
    print(f"feat_agg only:                {mAP_agg:.1%}")
    print(f"Expert融合 only (noBN, best): {best_mAP:.1%}")
    print(f"Expert融合 only (BN, avg):    {mAP_avgbn:.1%}")
    print(f"Expert+Agg concat (best):     {best_mAP2:.1%}")
    print(f"Expert融合互补增益:            {(best_mAP2 - mAP_agg)*100:+.2f}%")
    print("=" * 80)


if __name__ == '__main__':
    main()
