"""
V2_META_DIDN: Multi-Expert Domain-Invariant Framework (META + Global-DIDN + Dual-View JS)

核心设计:
  1. 仿照 META 的多专家主干:
     - 3 个源域专属 BN 专家 (共享卷积 + 域独立 BN + 53 层 IN_cal 实例统计)
     - 53 层 Wasserstein/EMD 动态权重预测网络 (affine_experts)，训练时做跨专家 Mimic 距离保持学习 (F_final)，
       推理时动态融合 3 个专家输出 feat_final (2048-d)
  2. 全局聚合分支升级为我们框架的 Global-DIDN:
     - layer4 使用 BottleneckDIDN 选择性恢复身份统计量 + 渐进式 DANN GRL 对抗去域，输出 feat_agg (2048-d)
     - 推理输出 L2 均衡拼接的 [feat_final, feat_agg] (4096-d)
  3. 域均衡混合大批次 + 强弱双视图同进 + JS 一致性:
     - DomainBalancedMixedPKSampler: IMS_PER_BATCH=384 (96 ID x 4 张)，3 个域严格 1:1:1 均分
       (每域每批精确 32 ID = 128 张原图；双视图 [img, img_aug] 拼接后单步实际前向 768 张，每域专家精确 256 张!)
     - 单步同时更新全部 3 个域专家与 Global-DIDN，充分利用 A800 80GB 显存

运行方式:
    /usr/local/miniconda3/envs/rsb/bin/python main_v2_meta_didn.py
"""
import os
import sys
import subprocess
from datetime import datetime, timezone, timedelta

china_tz = timezone(timedelta(hours=8))
current_time = datetime.now(china_tz).strftime("%Y%m%d-%H%M")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

command = [
    sys.executable, "tools/train.py",
    "--config_file", "configs/multi_domain_meta_didn.yml",
    "MODEL.DEVICE_ID", "('0')",
    "MODEL.PRETRAIN_CHOICE", "imagenet",
    "MODEL.PRETRAIN_PATH", "/root/reid-strong-baseline/resnet50-19c8e357.pth",
    "DATASETS.NAMES", "('msmt17_cuhksysu_cuhk03_market1501')",
    "OUTPUT_DIR", f"./logs/v2_meta_didn-{current_time}/",
]
subprocess.run(command, check=True)
