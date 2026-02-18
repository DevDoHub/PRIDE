

cd /root/reid-strong-baseline
conda activate rsb

# 1. 先提取特征（只需跑一次，约5分钟）
python META_EXPERIMENTS/step0_extract_features.py

# 2. 然后按顺序跑实验（每个独立，但推荐按顺序）
python META_EXPERIMENTS/exp_A1_noBN.py      # ~10h
python META_EXPERIMENTS/exp_A2_structure.py  # ~10h
python META_EXPERIMENTS/exp_B_bn.py         #~10h
python META_EXPERIMENTS/exp_C_complementarity.py  # ~10h
python META_EXPERIMENTS/exp_D_gating.py     # ~10h

