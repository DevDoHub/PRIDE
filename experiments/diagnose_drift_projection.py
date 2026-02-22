"""
诊断实验：域信息到底是不是性能瓶颈？

用 DP 训练好的模型（epoch 110, mAP 67.9%），做 3 组推理测试：
  Test 1: 正常推理（投影 ON）  → 应该 ≈ 67.9%
  Test 2: 关闭投影（投影 OFF） → 看 mAP 变化
  Test 3: 随机域方向做投影      → 控制实验，看投影方向是否真的特殊

如果 Test1 ≈ Test2 → 推理时投影不重要，DP 的价值在训练过程中的"引导"
如果 Test1 >> Test2 → 推理时投影必须在，特征仍含大量域噪声
如果 Test3 ≈ Test2 → 随机投影也没关系 → 域方向不特殊
"""

import os
import sys
import copy
import logging
import torch
import torch.nn as nn
from torch.backends import cudnn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import cfg
from data import make_data_loader
from utils.reid_metric import R1_mAP
from ignite.engine import Engine


def setup_logger_fn():
    """简单 logger"""
    logger = logging.getLogger("reid_baseline")
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)
    for name in ['reid_baseline.inference', 'reid_baseline.train', 'reid_baseline.domain_suppress']:
        sub = logging.getLogger(name)
        sub.setLevel(logging.INFO)
    return logger


def create_evaluator(model, device, nq, feat_norm='yes'):
    """创建评估引擎"""
    if device:
        model.to(device)

    def _inference(engine, batch):
        model.eval()
        with torch.no_grad():
            data, pids, camids = batch
            data = data.to(device)
            B = data.size(0)
            domain = torch.zeros(B, dtype=torch.long, device=data.device)
            feat = model(data, domain, is_train=False)
            return feat, pids, camids

    engine = Engine(_inference)
    R1_mAP(nq, max_rank=50, feat_norm=feat_norm).attach(engine, 'r1_mAP')
    return engine


def run_eval(model, val_loader, device, test_name, nq):
    """运行一次评估"""
    print(f"\n{'='*60}")
    print(f"  {test_name}")
    print(f"{'='*60}")
    
    evaluator = create_evaluator(model, device, nq)
    evaluator.run(val_loader)
    cmc, mAP = evaluator.state.metrics['r1_mAP']
    
    print(f"  mAP:    {mAP:.4f} ({mAP*100:.1f}%)")
    print(f"  Rank-1: {cmc[0]:.4f} ({cmc[0]*100:.1f}%)")
    print(f"  Rank-5: {cmc[4]:.4f} ({cmc[4]*100:.1f}%)")
    print(f"  Rank-10:{cmc[9]:.4f} ({cmc[9]*100:.1f}%)")
    
    return mAP, cmc[0]


if __name__ == '__main__':
    # ========== 配置 ==========
    config_file = 'configs/domain_suppress.yml'
    model_path = 'logs/domain_suppress/resnet50_model_110.pth'
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    # 初始化 cfg
    cfg.merge_from_file(config_file)
    cfg.freeze()
    
    cudnn.benchmark = True
    device = cfg.MODEL.DEVICE
    
    logger = setup_logger_fn()
    
    # ========== 加载数据 ==========
    print("Loading data...")
    train_loader, val_loader, num_query, num_classes, num_domains, domain_num_classes = make_data_loader(cfg)
    print(f"  num_query={num_query}, num_classes={num_classes}")
    
    # ========== 加载模型 ==========
    print("Loading DP model from:", model_path)
    model = torch.load(model_path, map_location='cpu')
    
    # 提取 drift_basis
    drift_basis = model.drift_projection.drift_basis.clone()
    print(f"  drift_basis shape: {drift_basis.shape}")
    print(f"  drift_basis norm: {drift_basis.norm(dim=1)}")
    print(f"  drift_basis initialized: {model.drift_projection.drift_basis_initialized}")
    print(f"  iter_count: {model.drift_projection.iter_count}")
    
    # ========== Test 1: 投影 ON (正常推理) ==========
    model_on = copy.deepcopy(model)
    mAP_on, r1_on = run_eval(model_on, val_loader, device, 
                              "Test 1: Drift Projection ON (正常推理)", num_query)
    del model_on
    torch.cuda.empty_cache()
    
    # ========== Test 2: 投影 OFF ==========
    model_off = copy.deepcopy(model)
    model_off.drift_projection = None  # 完全移除投影
    mAP_off, r1_off = run_eval(model_off, val_loader, device,
                                "Test 2: Drift Projection OFF (不做投影)", num_query)
    del model_off
    torch.cuda.empty_cache()
    
    # ========== Test 3: 随机域方向投影 ==========
    model_rand = copy.deepcopy(model)
    # 用随机方向替换 drift_basis
    random_basis = torch.randn_like(drift_basis)
    random_basis = torch.nn.functional.normalize(random_basis, dim=1)
    model_rand.drift_projection.drift_basis.copy_(random_basis)
    mAP_rand, r1_rand = run_eval(model_rand, val_loader, device,
                                  "Test 3: 随机方向投影 (控制实验)", num_query)
    del model_rand
    torch.cuda.empty_cache()
    
    # ========== Test 4: 投影 OFF + 推理时对 feat_agg 做后处理投影 ==========
    # 这个测试修改 forward，在推理时手动投影 feat_agg
    # 不做了，因为 model forward 中推理路径已经包含了投影

    # ========== 汇总 ==========
    print(f"\n{'='*60}")
    print(f"  诊断结果汇总")
    print(f"{'='*60}")
    print(f"")
    print(f"  | 测试 | mAP | Rank-1 | Δ mAP (vs OFF) |")
    print(f"  |------|-----|--------|----------------|")
    print(f"  | Test 1: 投影 ON   | {mAP_on*100:.1f}% | {r1_on*100:.1f}% | {(mAP_on-mAP_off)*100:+.1f}% |")
    print(f"  | Test 2: 投影 OFF  | {mAP_off*100:.1f}% | {r1_off*100:.1f}% | baseline |")
    print(f"  | Test 3: 随机投影  | {mAP_rand*100:.1f}% | {r1_rand*100:.1f}% | {(mAP_rand-mAP_off)*100:+.1f}% |")
    print(f"")
    
    gap = mAP_on - mAP_off
    if abs(gap) < 0.005:
        print("  📊 结论: 投影 ON/OFF 差异 < 0.5% → 推理时投影不重要")
        print("     DP 的价值在于训练过程中的引导作用，不是推理时的后处理")
        print("     域信息可能不是主要瓶颈")
    elif gap > 0.01:
        print("  📊 结论: 投影 ON 明显好于 OFF → 推理时投影是必要的")
        print("     特征中仍含大量域噪声 → 域信息是性能瓶颈")
        print("     '主动改变编码倾向'(DOCL)很可能有效")
    else:
        print(f"  📊 结论: 中间状态 (差距={gap*100:.1f}%)，需要进一步分析")
    
    if mAP_rand < mAP_off - 0.01:
        print(f"  📊 随机投影比不投影差 {(mAP_off-mAP_rand)*100:.1f}% → 随机切特征确实有害")
        print(f"     说明真正的域方向是特殊的，投影方向很重要")
    elif abs(mAP_rand - mAP_on) < 0.005:
        print(f"  📊 随机投影 ≈ 域方向投影 → 投影方向不重要，可能只是降维的效果")
