
import os
import subprocess

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

cmd = [
    "python3", "tools/test.py",
    "--config_file", "configs/softmax_triplet_with_center_MMC.yml",
    "MODEL.DEVICE_ID", "('0')",
    # "DATASETS.NAMES", "('msmt17')",
    "DATASETS.NAMES", "('cuhk03')",
    # "DATASETS.NAMES", "('market1501')",
    "DATASETS.ROOT_DIR", "('/root/reid-strong-baseline/data')",
    "MODEL.PRETRAIN_CHOICE", "('self')",
    "TEST.WEIGHT", "('/root/reid-strong-baseline/logs/msmt17_cuhksysu_cuhk03_market1501_resnet50_model_120-20260119-0514/resnet50_model_120.pth')",
]
subprocess.run(cmd)



"""
python ./scripts/analyze_domain_shift.py \
  --feat0 /root/reid-strong-baseline/logs/market_feats_16-0119/gf.txt \
  --feat1 /root/reid-strong-baseline/logs/msmt17_feats_16-0119/gf.txt \
  --name0 market --name1 msmt17 \
  --num-samples 2000 \
  --outdir logs/domain_analysis_163-0119

python ./scripts/analyze_domain_shift.py \
  --feat0 /root/reid-strong-baseline/logs/market_feats_16-0119/gf.txt \
  --feat1 /root/reid-strong-baseline/logs/cuhk03_feats_16-0119/gf.txt \
  --name0 market --name1 cuhk03 \
  --num-samples 2000 \
  --outdir logs/domain_analysis_163-0119-1

python ./scripts/analyze_domain_shift.py \
  --feat0 /root/reid-strong-baseline/logs/cuhk03_feats_16-0119/gf.txt \
  --feat1 /root/reid-strong-baseline/logs/msmt17_feats_16-0119/gf.txt \
  --name0 cuhk03 --name1 msmt17 \
  --num-samples 2000 \
  --outdir logs/domain_analysis_163-0119-2

"""
